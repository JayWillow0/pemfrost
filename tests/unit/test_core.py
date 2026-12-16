"""Unit tests for pemfrost.core (ops, tabulated curves, ParameterSet, manifest)."""

from __future__ import annotations

import json

import casadi as ca
import numpy as np
import pytest

from pemfrost.core import (
    BoundsError,
    ParameterError,
    ParameterSet,
    ParameterSpec,
    RunManifest,
    Tabulated1D,
    Tabulated2D,
    ops,
    register_correlation,
)


def test_ops_numpy_casadi_equivalence() -> None:
    """Every core smooth operator must produce identical results on NumPy and CasADi SX."""
    xs = np.linspace(-2.0, 2.0, 41)
    x_sym = ca.SX.sym("x")

    cases = [
        (lambda v: ops.smooth_pos(v, 1e-3), "smooth_pos"),
        (lambda v: ops.smooth_step(v + 0.5, 1.0), "smooth_step"),
        (lambda v: ops.smooth_blend(v, 0.25, 0.3, v * 2.0 - 1.0, v * 0.5 + 3.0), "smooth_blend"),
        (lambda v: ops.hermite_availability(0.5 * (v + 2.0) / 2.0, onset=0.6), "hermite"),
    ]
    for fn, label in cases:
        ca_fn = ca.Function(label, [x_sym], [fn(x_sym)])
        np_vals = fn(xs)
        ca_vals = np.asarray([float(ca_fn(float(v))) for v in xs])
        np.testing.assert_allclose(ca_vals, np_vals, rtol=1e-12, atol=1e-12, err_msg=label)


def test_smooth_donor_properties() -> None:
    """smooth_donor must never drain empty donors and must equal rate when donors are full."""
    # Empty forward donor: positive rate -> strictly 0; negative rate -> full reverse replenishment
    assert float(ops.smooth_donor(5.0, 0.0, 10.0, ref=1.0, rel_eps=1e-3)) == 0.0
    assert float(ops.smooth_donor(5.0, -1e-6, 10.0, ref=1.0, rel_eps=1e-3)) == 0.0
    assert float(ops.smooth_donor(-5.0, 0.0, 10.0, ref=1.0, rel_eps=1e-3)) == pytest.approx(-5.0)

    # Empty reverse donor: negative rate -> strictly 0; positive rate -> full forward transfer
    assert float(ops.smooth_donor(-5.0, 10.0, 0.0, ref=1.0, rel_eps=1e-3)) == 0.0
    assert float(ops.smooth_donor(5.0, 10.0, 0.0, ref=1.0, rel_eps=1e-3)) == pytest.approx(5.0)

    # Both donors above band: identical to rate across zero
    for r in (-3.0, 0.0, 3.0):
        assert float(ops.smooth_donor(r, 1.0, 1.0, ref=1.0, rel_eps=1e-3)) == pytest.approx(r)


def test_tabulated_1d_and_2d_numpy_casadi_parity() -> None:
    """Tabulated1D (PCHIP/cubic/linear) and Tabulated2D match across NumPy and CasADi."""
    x = np.linspace(0.0, 1.0, 9)
    y = x**2 + 0.1 * np.sin(3.0 * x)

    for interp in ("pchip", "cubic", "linear"):
        tab = Tabulated1D(x, y, interp=interp)  # type: ignore[arg-type]
        assert tab.is_monotone("increasing")
        x_sym = ca.SX.sym("x")
        ca_fn = ca.Function("f", [x_sym], [tab(x_sym)])
        xq = np.linspace(-0.1, 1.1, 25)
        np_out = tab(xq)
        ca_out = np.asarray([float(ca_fn(float(v))) for v in xq])
        np.testing.assert_allclose(ca_out, np_out, rtol=1e-11, atol=1e-12)

    gx = np.linspace(0.0, 1.0, 6)
    gy = np.linspace(0.0, 2.0, 7)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    zz = xx**2 + 0.5 * yy
    tab2 = Tabulated2D(gx, gy, zz, interp="bicubic")
    sx, sy = ca.MX.sym("x"), ca.MX.sym("y")
    ca_fn2 = ca.Function("f2", [sx, sy], [tab2(sx, sy)])
    for qx, qy in ((0.2, 0.4), (0.55, 1.25), (0.9, 1.8)):
        assert float(ca_fn2(qx, qy)) == pytest.approx(tab2(qx, qy), rel=1e-6, abs=1e-6)


def test_parameter_set_four_input_forms_and_validation() -> None:
    """ParameterSet supports constant, named model, callable, and tabulated curves."""

    @register_correlation("test.cat", "quad")
    def _quad(x: float, params: object = None) -> float:
        return 2.0 * x * x

    specs = {
        "k": ParameterSpec(
            "k", "1", "test param", default=1.5, bounds=(0.0, 10.0), category="test.cat"
        ),
    }
    p_const = ParameterSet(specs)
    assert p_const.evaluate("k", 3.0) == pytest.approx(1.5)

    p_named = p_const.with_overrides({"k": "quad"})
    assert p_named.evaluate("k", 3.0) == pytest.approx(18.0)

    p_call = p_const.with_overrides({"k": lambda x, params=None: x + 4.0})
    assert p_call.evaluate("k", 3.0) == pytest.approx(7.0)

    tab = Tabulated1D(np.array([0.0, 1.0, 2.0]), np.array([0.0, 5.0, 10.0]), interp="linear")
    p_tab = p_const.with_overrides({"k": tab})
    assert p_tab.evaluate("k", 1.5) == pytest.approx(7.5)

    # Bounds and unknown key enforcement
    with pytest.raises(BoundsError):
        p_const.with_overrides({"k": -1.0})
    with pytest.raises(BoundsError):
        p_const.with_overrides({"k": float("nan")})
    with pytest.raises(ParameterError):
        p_const.with_overrides({"nonexistent": 1.0})

    # Manifest serialization is valid JSON and deterministic hash changes on override
    assert p_const.config_hash() != p_named.config_hash()
    manifest = RunManifest.create(
        model_protocol="macro-v1",
        resolved_parameters=p_tab.to_manifest_dict(),
        closures={"test": True},
        solver_options={},
        config_hash=p_tab.config_hash(),
    )
    parsed = json.loads(manifest.to_json())
    assert parsed["model_protocol"] == "macro-v1"
    assert parsed["resolved_parameters"]["k"]["value"]["type"] == "Tabulated1D"
