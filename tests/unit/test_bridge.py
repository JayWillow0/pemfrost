"""Unit tests for pemfrost.bridge one-way microscale-to-macroscale upscaling."""

from __future__ import annotations

from pathlib import Path

import casadi as ca
import numpy as np

from pemfrost.bridge import (
    EffectivePropertyTable,
    apply_bridge_to_params,
    homogenize_effective_properties,
    to_macro_closures,
)
from pemfrost.diagnostics import lint_model
from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    build_cl_standard,
    run_dynamic_pnm,
    run_mode_a_sweep,
)
from pemfrost.presets import load_preset


def test_homogenize_mode_a_multi_realization_and_json_roundtrip(tmp_path: Path) -> None:
    """Multi-realization Mode A homogenization preserves statistics and JSON SHA-256 integrity."""
    table = homogenize_effective_properties(
        lambda seed: build_cl_mpl_composite(n_pores_cl=180, n_pores_mpl=240, seed=seed),
        seeds=(11, 12),
        sat_levels=(0.0, 0.15, 0.35, 0.60, 0.85),
        n_grid=15,
        n_pc_grid=21,
        temperature_k=263.15,
    )
    assert table.source_mode == "mode_a"
    assert table.n_realizations == 2
    assert table.seeds == (11, 12)
    assert len(table.geometry_hashes) == 2
    assert table.s_grid.size == 15
    assert table.pc_sat_grid.size == 21
    # Monotonicity guarantees
    assert np.all(np.diff(table.rel_d_eff_mean) <= 1e-12)
    assert np.all(np.diff(table.ecsa_factor_mean) <= 1e-12)
    assert np.all(np.diff(table.pc_pa_mean) >= -1e-9)
    assert np.all(np.diff(table.k_rl_mean) >= -1e-12)

    json_path = table.save(tmp_path / "eff_props.json")
    loaded = EffectivePropertyTable.load(json_path)
    assert loaded.content_hash() == table.content_hash()
    np.testing.assert_allclose(loaded.rel_d_eff_mean, table.rel_d_eff_mean, rtol=0, atol=1e-15)
    np.testing.assert_allclose(loaded.ecsa_factor_mean, table.ecsa_factor_mean, rtol=0, atol=1e-15)
    np.testing.assert_allclose(loaded.pc_pa_mean, table.pc_pa_mean, rtol=0, atol=1e-15)


def test_homogenize_mode_b_dynamic() -> None:
    """Transient dynamic PNM trajectories can be homogenized into an EffectivePropertyTable."""
    net = build_cl_standard(n_pores=200, seed=19)
    dyn = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            orr_rate_const_m_per_s=1.8e-4,
            compute_d_eff_every=1,
            n_snapshots=2,
        ),
    )
    table = homogenize_effective_properties(dyn, n_grid=12, n_pc_grid=16)
    assert table.source_mode == "mode_b"
    assert table.n_realizations == 1
    assert table.s_grid[-1] > 0.05
    assert table.ecsa_factor_mean[0] >= table.ecsa_factor_mean[-1]
    assert table.rel_d_eff_mean[0] >= table.rel_d_eff_mean[-1]


def test_to_macro_closures_numpy_casadi_parity_and_lint() -> None:
    """Exported PCHIP closures match exactly between NumPy and CasADi SX and pass lint_model."""
    # Single-layer homogeneous CL table -> include_capillary='auto' exports all 4 closures
    net = build_cl_standard(n_pores=180, seed=42)
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.15, 0.35, 0.60, 0.85),
        compute_in_plane=False,
        save_snapshots=False,
    )
    table = homogenize_effective_properties(sweep, n_grid=15, n_pc_grid=21)
    assert table.metadata["rev_scope"] == "homogeneous_single_layer"
    bundle = to_macro_closures(table, diffusivity_mode="relative_to_dry")

    # Verify exact NumPy vs CasADi SX value parity across interior saturation points
    s_i_sym = ca.SX.sym("s_i")
    s_l_sym = ca.SX.sym("s_l")
    eps_val = 0.42
    sigma_val = 0.075

    f_d_ca = ca.Function(
        "f_d",
        [s_l_sym, s_i_sym],
        [bundle.closures["gas.effective_diffusivity_factor"](eps_val, s_l_sym, s_i_sym)],
    )
    f_ecsa_ca = ca.Function(
        "f_ecsa",
        [s_i_sym, s_l_sym],
        [bundle.closures["electrochem.ecsa_availability"](s_i_sym, s_l_sym)],
    )
    f_pc_ca = ca.Function(
        "f_pc",
        [s_l_sym, s_i_sym],
        [bundle.closures["capillary.pc_curve"](s_l_sym, s_i_sym, 1.8, eps_val, 1.0e-13, sigma_val)],
    )
    f_krl_ca = ca.Function(
        "f_krl",
        [s_l_sym, s_i_sym],
        [bundle.closures["capillary.k_rl"](s_l_sym, s_i_sym)],
    )
    # Also confirm CasADi Jacobian is finite everywhere
    jac_ecsa = ca.Function(
        "jac_ecsa",
        [s_i_sym],
        [ca.jacobian(bundle.closures["electrochem.ecsa_availability"](s_i_sym, 0.0), s_i_sym)],
    )

    for s_val in (0.02, 0.15, 0.33, 0.55, 0.80):
        np_d = float(bundle.closures["gas.effective_diffusivity_factor"](eps_val, 0.05, s_val))
        ca_d = float(f_d_ca(0.05, s_val))
        np.testing.assert_allclose(ca_d, np_d, rtol=1e-12, atol=1e-15)

        np_e = float(bundle.closures["electrochem.ecsa_availability"](s_val, 0.0))
        ca_e = float(f_ecsa_ca(s_val, 0.0))
        np.testing.assert_allclose(ca_e, np_e, rtol=1e-12, atol=1e-15)
        assert np.isfinite(float(jac_ecsa(s_val)))
        assert float(jac_ecsa(s_val)) <= 1e-12

        np_pc = float(
            bundle.closures["capillary.pc_curve"](s_val, 0.1, 1.8, eps_val, 1.0e-13, sigma_val)
        )
        ca_pc = float(f_pc_ca(s_val, 0.1))
        np.testing.assert_allclose(ca_pc, np_pc, rtol=1e-12, atol=1e-12)

        np_krl = float(bundle.closures["capillary.k_rl"](s_val, 0.1))
        ca_krl = float(f_krl_ca(s_val, 0.1))
        np.testing.assert_allclose(ca_krl, np_krl, rtol=1e-12, atol=1e-15)

    # Full preset lint must pass with zero errors and zero warnings
    base_preset = load_preset("huo2019")
    bridged_params = apply_bridge_to_params(base_preset.params, table)
    report = lint_model(bridged_params)
    assert report.ok, f"Lint errors: {report.errors}"
    assert len(report.warnings) == 0, f"Lint warnings: {report.warnings}"


def test_diffusivity_modes_relative_vs_absolute() -> None:
    """relative_to_dry scales with eps^1.5; absolute returns D_eff/D_mol directly."""
    net = build_cl_standard(n_pores=160, seed=7)
    sweep = run_mode_a_sweep(
        net, sat_levels=(0.0, 0.3, 0.6), compute_in_plane=False, save_snapshots=False
    )
    table = homogenize_effective_properties(sweep, n_grid=8, n_pc_grid=10)
    b_rel = to_macro_closures(table, diffusivity_mode="relative_to_dry")
    b_abs = to_macro_closures(table, diffusivity_mode="absolute")

    f_rel_dry = float(b_rel.closures["gas.effective_diffusivity_factor"](0.5, 0.0, 0.0))
    np.testing.assert_allclose(f_rel_dry, 0.5**1.5, rtol=1e-10)

    f_abs_dry = float(b_abs.closures["gas.effective_diffusivity_factor"](0.5, 0.0, 0.0))
    np.testing.assert_allclose(f_abs_dry, float(table.d_eff_factor_mean[0]), rtol=1e-12)
