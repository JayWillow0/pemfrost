"""Unit tests for the transient dynamic pore-network model (pemfrost.micro.dynamic)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    build_cl_standard,
    run_dynamic_pnm,
)


def test_kinetics_and_galvanostatic_modes() -> None:
    net = build_cl_mpl_composite(n_pores_cl=250, n_pores_mpl=350, seed=11)

    res_kin = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=263.15,
            lambda_init=5.0,
            reaction_mode="kinetics",
            orr_rate_const_m_per_s=1.2e-4,
            snapshot_times_s=(0.0, 2.5, 5.0),
        ),
    )
    assert res_kin.times_s.size >= 2
    assert res_kin.scalars["apparent_current_a_per_m2"][0] > 0.0
    assert res_kin.scalars["ice_saturation_cl"][-1] > 0.0
    assert np.all(res_kin.scalars["ice_saturation_cl"] >= 0.0)
    assert np.all(res_kin.scalars["liquid_saturation_cl"] >= 0.0)
    assert len(res_kin.snapshots) >= 2

    target_i = 800.0
    res_galv = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=4.0,
            dt_s=0.5,
            temperature_k=263.15,
            lambda_init=5.0,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=target_i,
        ),
    )
    # While active Pt remains above cutoff, galvanostatic mode holds apparent current at target
    active_steps = res_galv.scalars["active_pt_ratio"] > 0.05
    assert np.any(active_steps)
    np.testing.assert_allclose(
        res_galv.scalars["apparent_current_a_per_m2"][active_steps],
        target_i,
        rtol=1e-6,
    )


@pytest.mark.parametrize("psat_mode", ["murphy_koop", "huo2019"])
@pytest.mark.parametrize(
    "nucleation_mode", ["smooth_gate", "supercooling_trigger", "cnt_heterogeneous"]
)
def test_psat_and_nucleation_modes(psat_mode: str, nucleation_mode: str) -> None:
    net = build_cl_standard(n_pores=240, seed=17)
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=3.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=6.0,
            psat_mode=psat_mode,  # type: ignore[arg-type]
            nucleation_mode=nucleation_mode,  # type: ignore[arg-type]
            supercooling_threshold_k=5.0,
        ),
    )
    assert np.all(np.isfinite(res.scalars["ice_saturation_cl"]))
    assert np.all(np.isfinite(res.scalars["liquid_saturation_cl"]))
    assert res.budget.water_rel_residual < 1e-12


def test_supercooling_trigger_delays_freezing_above_threshold() -> None:
    net = build_cl_standard(n_pores=300, seed=21)
    # At -2 degC (271.15 K) with 6 K supercooling threshold, trigger stays near zero
    res_trig = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=271.15,
            lambda_init=7.0,
            use_gibbs_thomson=False,
            nucleation_mode="supercooling_trigger",
            supercooling_threshold_k=6.0,
            k_li_freeze_per_s=3.0,
        ),
    )
    res_smooth = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=271.15,
            lambda_init=7.0,
            use_gibbs_thomson=False,
            nucleation_mode="smooth_gate",
            k_li_freeze_per_s=3.0,
        ),
    )
    assert (
        res_trig.scalars["ice_saturation_cl"][-1]
        < 0.25 * res_smooth.scalars["ice_saturation_cl"][-1]
    )
    assert (
        res_trig.scalars["liquid_saturation_cl"][-1]
        > res_smooth.scalars["liquid_saturation_cl"][-1]
    )


def test_gibbs_thomson_suppresses_nanopore_freezing_near_273k() -> None:
    # Hydrophilic nanopore CL: |cos(50 deg)| = 0.643 gives Delta_Tf ~ 1-6 K across pore radii
    net = build_cl_standard(n_pores=300, contact_angle_deg=50.0, contact_angle_std_deg=5.0, seed=29)
    # At -0.6 degC (272.55 K), Gibbs-Thomson depresses freezing point of nanopores below 272.55 K
    res_gt = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=272.55,
            lambda_init=7.0,
            use_gibbs_thomson=True,
            nucleation_mode="smooth_gate",
            k_li_freeze_per_s=3.0,
            n_snapshots=2,
        ),
    )
    res_no_gt = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=272.55,
            lambda_init=7.0,
            use_gibbs_thomson=False,
            nucleation_mode="smooth_gate",
            k_li_freeze_per_s=3.0,
            n_snapshots=2,
        ),
    )
    assert (
        res_gt.scalars["ice_saturation_cl"][-1] < 0.85 * res_no_gt.scalars["ice_saturation_cl"][-1]
    )
    assert (
        res_gt.scalars["liquid_saturation_cl"][-1] > res_no_gt.scalars["liquid_saturation_cl"][-1]
    )
    # Small primary nanopores (r < 12 nm) remain significantly less frozen than large pores
    snap_gt = res_gt.snapshots[sorted(res_gt.snapshots.keys())[-1]]
    small_mask = net.pore_radius < 12.0e-9
    large_mask = net.pore_radius > 40.0e-9
    assert float(np.mean(snap_gt.s_i_pore[small_mask])) < float(
        np.mean(snap_gt.s_i_pore[large_mask])
    )


def test_thermal_ramp_melts_accumulated_ice() -> None:
    net = build_cl_standard(n_pores=300, seed=31)

    def temp_schedule(t_s: float) -> float:
        return 258.15 if t_s < 5.0 else 288.15

    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=12.0,
            dt_s=0.5,
            temperature_k=temp_schedule,
            lambda_init=6.5,
            orr_rate_const_m_per_s=8.0e-5,
            k_li_freeze_per_s=2.5,
            k_li_melt_per_s=3.0,
            min_active_pt_ratio=0.0,
        ),
    )
    s_i = res.scalars["ice_saturation_cl"]
    pt = res.scalars["active_pt_ratio"]
    t_mid_idx = int(np.argmin(np.abs(res.times_s - 5.0)))
    assert s_i[t_mid_idx] > 0.03
    assert s_i[-1] < 0.25 * s_i[t_mid_idx]
    assert pt[-1] > pt[t_mid_idx]
    assert res.budget.water_rel_residual < 1e-12


def test_manifest_and_reproducibility() -> None:
    net1 = build_cl_mpl_composite(n_pores_cl=200, n_pores_mpl=300, seed=99)
    net2 = build_cl_mpl_composite(n_pores_cl=200, n_pores_mpl=300, seed=99)
    cfg = DynamicPNMConfig(t_end_s=3.0, dt_s=0.5, temperature_k=260.15, lambda_init=5.0)
    r1 = run_dynamic_pnm(net1, cfg)
    r2 = run_dynamic_pnm(net2, cfg)

    assert r1.manifest.model_protocol == "micro-dynamic-v1"
    assert r1.manifest.output_hashes == r2.manifest.output_hashes
    np.testing.assert_array_equal(r1.scalars["ice_saturation_cl"], r2.scalars["ice_saturation_cl"])
    payload = json.loads(r1.manifest.to_json())
    assert payload["model_protocol"] == "micro-dynamic-v1"
    assert payload["seed"] == 99


def test_power_law_tpb_exponent_and_areal_loading_comparison() -> None:
    """Default volume_saturation (beta_ice=1.5) is configurable and sustains higher CL ice than areal_loading."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    cfg_default = DynamicPNMConfig()
    assert cfg_default.tpb_model == "volume_saturation"
    assert cfg_default.tpb_beta_ice == 1.5

    # Monotonic sensitivity to beta_ice at matched snapshot time
    res_low_beta = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            tpb_model="volume_saturation",
            tpb_beta_ice=0.5,
        ),
    )
    res_def_beta = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            tpb_model="volume_saturation",
            tpb_beta_ice=1.5,
        ),
    )
    res_high_beta = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            tpb_model="volume_saturation",
            tpb_beta_ice=3.0,
        ),
    )
    assert res_low_beta.scalars["active_pt_ratio"][-1] > res_def_beta.scalars["active_pt_ratio"][-1]
    assert (
        res_def_beta.scalars["active_pt_ratio"][-1] > res_high_beta.scalars["active_pt_ratio"][-1]
    )
    assert res_def_beta.manifest.resolved_parameters["tpb_beta_ice"] == 1.5

    # Old-vs-new comparison: areal_loading kills Pt early via thin-film coverage,
    # whereas default volume_saturation (beta_ice=1.5) continues to much higher CL ice saturation.
    res_areal = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=45.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            orr_rate_const_m_per_s=1.8e-4,
            tpb_model="areal_loading",
        ),
    )
    res_vol = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=45.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            orr_rate_const_m_per_s=1.8e-4,
            tpb_model="volume_saturation",
            tpb_beta_ice=1.5,
            compute_d_eff_every=1,
        ),
    )
    assert (
        res_vol.scalars["ice_saturation_cl"][-1] > 1.8 * res_areal.scalars["ice_saturation_cl"][-1]
    )
    assert res_vol.budget.water_rel_residual < 1e-12
    assert res_vol.budget.max_o2_flux_rel_residual < 1e-11
