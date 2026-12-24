"""Adversarial edge-case tests for pemfrost.bridge upscaling and closure export."""

from __future__ import annotations

import json
import subprocess
import sys

import casadi as ca
import numpy as np
import pytest

from pemfrost.bridge import EffectivePropertyTable, to_macro_closures
from pemfrost.core.exceptions import ParameterError
from pemfrost.diagnostics import lint_model
from pemfrost.presets import load_preset


def _make_noisy_table() -> EffectivePropertyTable:
    """Construct a synthetic table with non-monotone stochastic jitter in every curve."""
    s_grid = np.linspace(0.0, 0.9, 10)
    # Deliberate non-monotone bumps in diffusivity and ECSA
    d_noisy = np.array([0.20, 0.17, 0.19, 0.13, 0.14, 0.08, 0.06, 0.07, 0.02, 0.005])
    rel_d_noisy = d_noisy / d_noisy[0]
    ecsa_noisy = np.array([1.0, 0.85, 0.90, 0.65, 0.68, 0.45, 0.30, 0.33, 0.10, 0.02])
    pc_sat = np.linspace(0.0, 1.0, 11)
    # Deliberate non-monotone dip in capillary pressure
    pc_noisy = np.array([-5e4, 0.0, 1.0e5, 8.0e4, 2.0e5, 1.9e5, 3.5e5, 5.0e5, 4.8e5, 7.0e5, 1.0e6])
    krl = pc_sat**3
    return EffectivePropertyTable(
        s_grid=s_grid,
        d_eff_factor_mean=d_noisy,
        d_eff_factor_std=np.zeros_like(d_noisy),
        rel_d_eff_mean=rel_d_noisy,
        ecsa_factor_mean=ecsa_noisy,
        ecsa_factor_std=np.zeros_like(ecsa_noisy),
        percolating_gas_mean=np.linspace(1.0, 0.1, 10),
        pc_sat_grid=pc_sat,
        pc_pa_mean=pc_noisy,
        pc_pa_std=np.zeros_like(pc_noisy),
        k_rl_mean=krl,
        reference_porosity=0.40,
        temperature_k=263.15,
        pressure_pa=151987.5,
        surface_tension_n_per_m=0.075,
    )


def test_non_monotone_noisy_table_projected_monotone_for_casadi_and_linter() -> None:
    """Bypass attempt 1: noisy non-monotone micro data must still yield strictly monotone C1 closures."""
    noisy_table = _make_noisy_table()
    bundle = to_macro_closures(noisy_table)

    # Probe finely in both NumPy and CasADi SX
    s_probe = np.linspace(0.0, 1.0, 101)
    d_vals = [
        float(bundle.closures["gas.effective_diffusivity_factor"](0.4, 0.0, s)) for s in s_probe
    ]
    e_vals = [float(bundle.closures["electrochem.ecsa_availability"](s, 0.0)) for s in s_probe]
    pc_vals = [
        float(bundle.closures["capillary.pc_curve"](s, 0.0, 1.9, 0.4, 1e-13, 0.075))
        for s in s_probe
    ]
    assert np.all(np.diff(d_vals) <= 1e-12)
    assert np.all(np.diff(e_vals) <= 1e-12)
    assert np.all(np.diff(pc_vals) >= -1e-6)

    # CasADi symbolic derivative of capillary pressure must be >= 0 everywhere
    s_sym = ca.SX.sym("s")
    pc_expr = bundle.closures["capillary.pc_curve"](s_sym, 0.0, 1.9, 0.4, 1e-13, 0.075)
    dpc_ds = ca.Function("dpc_ds", [s_sym], [ca.jacobian(pc_expr, s_sym)])
    for s in np.linspace(0.01, 0.99, 50):
        assert float(dpc_ds(float(s))) >= -1e-6

    # Linter must pass cleanly
    report = lint_model(bundle.apply_to(load_preset("huo2019").params))
    assert report.ok


def test_out_of_bounds_saturation_inputs_clamped_and_positive() -> None:
    """Bypass attempt 2: negative or >1 saturations must never produce NaN, negative values, or zero floor."""
    bundle = to_macro_closures(
        _make_noisy_table(),
        min_diffusivity_factor=1.0e-5,
        min_ecsa_factor=1.0e-4,
    )
    extreme_pairs = [(-0.5, -0.2), (-0.1, 1.5), (1.2, 0.8), (0.0, 2.0), (1.0, 1.0)]
    for sl, si in extreme_pairs:
        d_val = float(bundle.closures["gas.effective_diffusivity_factor"](0.4, sl, si))
        e_val = float(bundle.closures["electrochem.ecsa_availability"](si, sl))
        pc_val = float(bundle.closures["capillary.pc_curve"](sl, si, 1.9, 0.4, 1e-13, 0.075))
        krl_val = float(bundle.closures["capillary.k_rl"](sl, si))
        assert np.isfinite(d_val) and d_val > 0.0
        assert np.isfinite(e_val) and 1.0e-4 <= e_val <= 1.0
        assert np.isfinite(pc_val)
        assert np.isfinite(krl_val) and 0.0 <= krl_val <= 1.0


def test_tampered_and_malformed_json_rejected() -> None:
    """Bypass attempt 3: tampered hash, bad schema version, NaN, or non-increasing grid must raise."""
    table = _make_noisy_table()
    raw = json.loads(table.to_json())

    # 3a. Tampered data with stale content_hash
    tampered = json.loads(table.to_json())
    tampered["curves"]["ecsa_factor_mean"][0] = 0.5
    with pytest.raises(ParameterError, match="hash mismatch"):
        EffectivePropertyTable.from_dict(tampered)

    # 3b. Wrong schema version
    bad_ver = dict(raw)
    bad_ver["schema_version"] = "99.0"
    with pytest.raises(ParameterError, match="schema_version"):
        EffectivePropertyTable.from_dict(bad_ver)

    # 3c. Non-increasing s_grid
    bad_grid = json.loads(table.to_json())
    bad_grid.pop("content_hash")
    bad_grid["curves"]["s_grid"][3] = bad_grid["curves"]["s_grid"][2]
    with pytest.raises(ParameterError, match="strictly increasing"):
        EffectivePropertyTable.from_dict(bad_grid)

    # 3d. NaN inside curve array
    bad_nan = json.loads(table.to_json())
    bad_nan.pop("content_hash")
    bad_nan["curves"]["pc_pa_mean"][1] = float("nan")
    with pytest.raises(ParameterError, match="non-finite"):
        EffectivePropertyTable.from_dict(bad_nan)


def test_bridge_import_does_not_eagerly_import_optional_deps() -> None:
    """Bypass attempt 4: importing pemfrost.bridge must not eagerly pull casadi, pyvista, or matplotlib."""
    code = (
        "import sys, pemfrost.bridge; "
        "loaded = [m for m in ('casadi', 'pyvista', 'matplotlib') if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pnm_poiseuille_k_rl_and_rev_metadata_bypasses(tmp_path) -> None:
    """PNM-derived k_rl exhibits percolation threshold, differs from Corey s^3, and preserves metadata."""
    from pemfrost.bridge import homogenize_effective_properties
    from pemfrost.micro import build_cl_mpl_composite, build_cl_standard, run_mode_a_sweep

    # Single-layer CL -> rev_scope == "homogeneous_single_layer"
    net_cl = build_cl_standard(n_pores=160, seed=42)
    sweep_cl = run_mode_a_sweep(
        net_cl,
        sat_levels=(0.0, 0.25, 0.5, 0.75),
        compute_in_plane=False,
        save_snapshots=False,
    )
    tbl_pnm = homogenize_effective_properties(
        sweep_cl, n_grid=11, n_pc_grid=21, k_rl_method="pnm_poiseuille"
    )
    tbl_corey = homogenize_effective_properties(
        sweep_cl, n_grid=11, n_pc_grid=21, k_rl_method="corey_analytic"
    )

    assert tbl_pnm.metadata["k_rl_method"] == "pnm_poiseuille"
    assert tbl_pnm.metadata["rev_scope"] == "homogeneous_single_layer"
    assert tbl_corey.metadata["k_rl_method"] == "corey_analytic"
    # PNM k_rl must be monotone in [0, 1], vanish at s=0, reach 1 at s=1, and differ from s^3
    assert np.all(np.diff(tbl_pnm.k_rl_mean) >= -1e-12)
    assert tbl_pnm.k_rl_mean[0] == pytest.approx(0.0)
    assert tbl_pnm.k_rl_mean[-1] == pytest.approx(1.0)
    assert not np.allclose(tbl_pnm.k_rl_mean, tbl_corey.k_rl_mean, atol=1e-2)
    # Percolation threshold: k_rl is strictly zero at low saturation before spanning breakthrough
    assert tbl_pnm.k_rl_mean[1] == pytest.approx(0.0)

    # Bypass 1: multi-layer CL+MPL composite must record rev_scope == "full_slab_effective"
    net_comp = build_cl_mpl_composite(n_pores_cl=140, n_pores_mpl=180, seed=43)
    sweep_comp = run_mode_a_sweep(
        net_comp, sat_levels=(0.0, 0.3, 0.6), compute_in_plane=False, save_snapshots=False
    )
    tbl_comp = homogenize_effective_properties(sweep_comp, n_grid=9, n_pc_grid=15)
    assert tbl_comp.metadata["rev_scope"] == "full_slab_effective"
    assert tbl_comp.metadata["k_rl_method"] == "pnm_poiseuille"

    # Bypass 2: JSON persistence preserves k_rl_method, rev_scope, and exact k_rl_mean array
    out = tbl_pnm.save(tmp_path / "pnm_krl.json")
    reloaded = EffectivePropertyTable.load(out)
    assert reloaded.metadata["k_rl_method"] == "pnm_poiseuille"
    assert reloaded.metadata["rev_scope"] == "homogeneous_single_layer"
    np.testing.assert_array_equal(reloaded.k_rl_mean, tbl_pnm.k_rl_mean)

    # Bypass 3: unknown k_rl_method must raise ParameterError (no silent Corey fallback)
    with pytest.raises(ParameterError, match="k_rl_method"):
        homogenize_effective_properties(sweep_cl, k_rl_method="bogus_method")  # type: ignore[arg-type]

    # Bypass 4: REV-aware include_capillary='auto' omits composite slab capillary closures,
    # emits UserWarning when explicitly forced on full_slab_effective, and exports on single-layer
    b_single = to_macro_closures(tbl_pnm)
    assert "capillary.pc_curve" in b_single.closures
    assert "capillary.k_rl" in b_single.closures

    b_comp_auto = to_macro_closures(tbl_comp)
    assert "gas.effective_diffusivity_factor" in b_comp_auto.closures
    assert "electrochem.ecsa_availability" in b_comp_auto.closures
    assert "capillary.pc_curve" not in b_comp_auto.closures
    assert "capillary.k_rl" not in b_comp_auto.closures

    with pytest.warns(UserWarning, match="full_slab_effective"):
        b_comp_forced = to_macro_closures(tbl_comp, include_capillary=True)
    assert "capillary.pc_curve" in b_comp_forced.closures
    assert "capillary.k_rl" in b_comp_forced.closures

    with pytest.raises(ParameterError, match="include_capillary"):
        to_macro_closures(tbl_comp, include_capillary="invalid")  # type: ignore[arg-type]
