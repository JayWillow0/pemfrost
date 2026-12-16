"""Adversarial tests attempting to bypass conservation, smoothness, and bounds invariants."""

from __future__ import annotations

import pytest

from pemfrost.core import BoundsError, ConservationError, ParameterError, ops
from pemfrost.diagnostics import lint_model
from pemfrost.macro import MacroModel, solve_macro
from pemfrost.presets import load_preset


def test_bypass_product_water_weights_not_summing_to_one() -> None:
    """Attempt 1: non-unit-sum product water weights must be rejected before solving."""
    with pytest.raises(ConservationError):
        MacroModel("huo2019", overrides={"electrochem.product_water_weights": (0.6, 0.3, 0.2)})


def test_bypass_negative_product_water_weight_cancelling_to_one() -> None:
    """Attempt 2: negative weight cancelling >1 weight to sum=1 must still be rejected."""
    with pytest.raises(ParameterError):
        MacroModel("huo2019", overrides={"electrochem.product_water_weights": (1.2, -0.2, 0.0)})


def test_bypass_non_monotonic_custom_capillary_curve_caught_by_linter() -> None:
    """Attempt 3: non-monotonic custom capillary curve is caught as an error by lint_model."""

    def bad_pc(
        sl: float, si: float, th: float, eps: float, perm: float, sig: float, p: object = None
    ) -> float:
        return 5000.0 * sl * (1.0 - sl)  # peaks at 0.5 then decreases

    preset = load_preset("huo2019").with_overrides({"capillary.pc_curve": bad_pc})
    report = lint_model(preset)
    assert not report.ok
    assert any(f.key == "capillary.pc_curve" and f.check == "monotonicity" for f in report.errors)


def test_bypass_custom_discontinuous_closure_caught_by_linter() -> None:
    """Attempt 4: user-injected discontinuous lambda in ionomer.diffusivity is caught by lint_model."""

    def jumpy(lam: float, temp: float, p: object = None) -> float:
        return 1e-10 if lam < 5.0 else 5e-9

    preset = load_preset("huo2019").with_overrides({"ionomer.diffusivity": jumpy})
    report = lint_model(preset)
    assert not report.is_smooth
    assert any(f.key == "ionomer.diffusivity" and f.check == "smoothness" for f in report.warnings)


def test_bypass_negative_heat_capacity_rejected_by_schema_and_linter() -> None:
    """Attempt 5: non-positive heat capacity is rejected by ParameterSet bounds and linter."""
    with pytest.raises(BoundsError):
        load_preset("huo2019").with_overrides({"thermal.cp.liquid": -100.0})

    # Even via callable bypass returning negative cp, lint_model catches it as error
    preset = load_preset("huo2019").with_overrides({"thermal.cp.liquid": lambda: -50.0})
    report = lint_model(preset)
    assert not report.ok
    assert any(f.key == "thermal.cp.liquid" and f.check == "positivity" for f in report.errors)


def test_bypass_empty_donor_inventory_never_drains_negative() -> None:
    """Attempt 6: huge phase-change driving force on zero/negative inventory cannot drain further."""
    for rate in (1.0, 1e6, 1e12):
        assert float(ops.smooth_donor(rate, 0.0, 100.0, ref=10.0, rel_eps=1e-6)) == 0.0
        assert float(ops.smooth_donor(rate, -1e-9, 100.0, ref=10.0, rel_eps=1e-6)) == 0.0


def test_bypass_single_run_never_claims_spatial_convergence() -> None:
    """Attempt 7: single macro run always reports convergence='not_established_by_single_run'."""
    res = solve_macro("huo2019", t_end_s=5.0)
    assert res.convergence == "not_established_by_single_run"
