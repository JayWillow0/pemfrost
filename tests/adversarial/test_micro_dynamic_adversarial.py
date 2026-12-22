"""Adversarial edge-case tests for transient dynamic pore-network simulations."""

from __future__ import annotations

import numpy as np
import pytest

from pemfrost.core.exceptions import ConservationError, ParameterError
from pemfrost.micro import (
    DynamicPNMConfig,
    PorousNetwork,
    build_cl_mpl_composite,
    build_cl_standard,
    compute_effective_o2_diffusivity,
    pt_activity_volume_saturation,
    run_dynamic_pnm,
)


def test_sealed_domain_high_production_never_overflows_or_loses_mass() -> None:
    """Bypass attempt: sealed domain with heavy water production and 8.7% freezing expansion."""
    net = build_cl_standard(n_pores=250, seed=13)
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=15.0,
            dt_s=0.25,
            temperature_k=253.15,
            lambda_init=10.0,
            orr_rate_const_m_per_s=4.0e-4,
            k_li_freeze_per_s=4.0,
            allow_gdl_liquid_venting=False,
            allow_gdl_vapor_exchange=False,
        ),
    )
    assert res.budget.water_rel_residual < 1e-12
    assert res.budget.vented_liquid_gdl_mol == 0.0
    assert res.budget.net_vapor_in_gdl_mol == 0.0
    for snap in res.snapshots.values():
        assert np.all(np.isfinite(snap.s_i_pore))
        assert np.all(np.isfinite(snap.s_l_pore))
        assert float(np.max(snap.s_i_pore + snap.s_l_pore)) <= 1.0 + 1e-8


def test_deep_subzero_vft_viscosity_stability() -> None:
    """Bypass attempt: extreme -35 degC subzero start with high VFT supercooled viscosity."""
    net = build_cl_mpl_composite(n_pores_cl=200, n_pores_mpl=300, seed=19)
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=238.15,
            lambda_init=5.0,
            orr_rate_const_m_per_s=1.2e-4,
        ),
    )
    assert res.budget.water_rel_residual < 1e-12
    assert np.all(np.isfinite(res.scalars["ice_saturation_cl"]))
    assert np.all(np.isfinite(res.scalars["liquid_saturation_cl"]))


def test_temperature_domain_guard_not_reported_as_physical() -> None:
    """Bypass attempt: temperature excursion below domain guard must report domain_guard, never physical."""
    net = build_cl_standard(n_pores=150, seed=23)

    def crashing_temp(t_s: float) -> float:
        return 260.0 - 20.0 * t_s  # crosses 210 K guard at t = 2.5 s

    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=crashing_temp,
            t_min_guard_k=210.0,
        ),
    )
    assert res.termination.classification == "domain_guard"
    assert res.termination.status == "domain_guard_temperature"
    assert res.termination.time_s < 5.0
    assert res.budget.water_rel_residual < 1e-12


def test_invalid_product_water_weights_rejected() -> None:
    """Bypass attempt: non-unit-sum Faradaic product-water weights must raise, never silently normalize."""
    with pytest.raises((ConservationError, ParameterError)):
        DynamicPNMConfig(product_water_weights=(0.6, 0.6, 0.0))


def test_zero_pt_network_no_singular_matrix() -> None:
    """Bypass attempt: network with zero Pt active area must solve cleanly with zero current."""
    base = build_cl_standard(n_pores=160, seed=37)
    props = {k: v.copy() for k, v in base.pore_props.items()}
    props["pt_area_m2"] = np.zeros(base.n_pores, dtype=float)
    zero_pt_net = PorousNetwork(
        pore_coords=base.pore_coords,
        pore_radius=base.pore_radius,
        pore_volume=base.pore_volume,
        throat_conns=base.throat_conns,
        throat_radius=base.throat_radius,
        throat_length=base.throat_length,
        region_id=base.region_id,
        region_names=base.region_names,
        boundary_labels=base.boundary_labels,
        domain_size_m=base.domain_size_m,
        pore_props=props,
        throat_props=base.throat_props,
        seed=base.seed,
        metadata=base.metadata,
    )
    res = run_dynamic_pnm(
        zero_pt_net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            min_active_pt_ratio=-1.0,  # disable early Pt cutoff to verify full time stepping
        ),
    )
    assert np.all(res.scalars["apparent_current_a_per_m2"] == 0.0)
    assert res.budget.produced_water_mol == 0.0
    assert res.budget.water_rel_residual < 1e-12


def test_extreme_conductance_contrast_near_percolation_conserves_flux() -> None:
    """Bypass attempt 1: 10^10 throat conductance contrast near percolation must not lose precision."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    # Narrow all CL pores except one bottleneck pore near membrane face to create extreme contrast
    cl_mask = net.region_mask("CL")
    s_i = np.zeros(net.n_pores, dtype=float)
    # Narrow CL pores to r_eff ~ 0.6 nm (above r_mol = 0.173 nm) against 120+ nm open MPL pores
    # creating >10^8 conductance contrast across the spanning cluster.
    r_target = 6.0e-10
    s_i_cl_high = np.clip(1.0 - (r_target / net.pore_radius) ** 2, 0.0, 0.9999)
    s_i[cl_mask] = s_i_cl_high[cl_mask]
    s_l = np.zeros(net.n_pores, dtype=float)

    tr = compute_effective_o2_diffusivity(net, s_i, s_l, direction="z")
    assert tr.percolation.spans_domain
    open_g = tr.throat_conductance[tr.throat_conductance > 0.0]
    assert float(np.max(open_g) / np.min(open_g)) > 1.0e7
    assert tr.inlet_flux_mol_per_s > 0.0
    assert tr.flux_conservation_rel_residual < 1e-11
    valid_c = tr.c_o2_pore[tr.percolation.spanning_mask]
    assert np.all(np.isfinite(valid_c))
    assert float(np.min(valid_c)) >= -1e-12
    assert float(np.max(valid_c)) <= 1.0 + 1e-12


def test_direct_inlet_to_outlet_shortcut_throat_exact_kirchhoff() -> None:
    """Bypass attempt 2: direct inlet-outlet throat bypassing interior nodes must match exact Kirchhoff flux."""
    # 3-pore network: pore 0 (gdl) -- pore 1 (interior) -- pore 2 (membrane), PLUS direct 0 -- 2 shortcut
    coords = np.array(
        [
            [5e-6, 5e-6, 9e-6],
            [5e-6, 5e-6, 5e-6],
            [5e-6, 5e-6, 1e-6],
        ],
        dtype=float,
    )
    r_p = np.array([50e-9, 50e-9, 50e-9], dtype=float)
    vol = (4.0 / 3.0) * np.pi * (r_p**3)
    conns = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64)
    r_t = np.array([40e-9, 40e-9, 30e-9], dtype=float)
    l_t = np.array([4e-6, 4e-6, 8e-6], dtype=float)
    net = PorousNetwork(
        pore_coords=coords,
        pore_radius=r_p,
        pore_volume=vol,
        throat_conns=conns,
        throat_radius=r_t,
        throat_length=l_t,
        region_id=np.zeros(3, dtype=np.int8),
        region_names=("CL",),
        boundary_labels={
            "gdl": np.array([True, False, False]),
            "membrane": np.array([False, False, True]),
            "x_min": np.array([True, True, True]),
            "x_max": np.array([True, True, True]),
            "y_min": np.array([True, True, True]),
            "y_max": np.array([True, True, True]),
        },
        domain_size_m=(1e-5, 1e-5, 1e-5),
        pore_props={
            "contact_angle_rad": np.full(3, np.deg2rad(100.0)),
            "pt_area_m2": np.full(3, 1e-13),
            "ionomer_thickness_m": np.full(3, 5e-9),
        },
        throat_props={},
        seed=0,
    )
    tr = compute_effective_o2_diffusivity(net, direction="z")
    g01, g12, g02 = tr.throat_conductance
    expected_j = (g01 * g12) / (g01 + g12) + g02
    assert tr.flux_conservation_rel_residual < 1e-13
    np.testing.assert_allclose(tr.inlet_flux_mol_per_s, expected_j, rtol=1e-12)
    np.testing.assert_allclose(tr.outlet_flux_mol_per_s, expected_j, rtol=1e-12)


def test_power_law_tpb_negative_and_zero_exponents() -> None:
    """Bypass attempt 3: negative beta_ice must raise; beta_ice=0 isolates pure plugging/percolation loss."""
    net = build_cl_standard(n_pores=160, seed=41)
    s_i = np.full(net.n_pores, 0.4)
    s_l = np.zeros(net.n_pores)
    with pytest.raises(ParameterError):
        pt_activity_volume_saturation(net, s_i, s_l, beta_ice=-0.5)
    with pytest.raises(ParameterError):
        pt_activity_volume_saturation(net, s_i, s_l, beta_liquid=-1.0)
    with pytest.raises(ParameterError):
        DynamicPNMConfig(tpb_beta_ice=-0.1)

    res_zero = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=4.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            tpb_model="volume_saturation",
            tpb_beta_ice=0.0,
        ),
    )
    np.testing.assert_allclose(res_zero.scalars["pt_loss_site_coverage"], 0.0, atol=1e-15)
    total = (
        res_zero.scalars["active_pt_ratio"]
        + res_zero.scalars["pt_loss_plugged"]
        + res_zero.scalars["pt_loss_inaccessible"]
    )
    np.testing.assert_allclose(total, 1.0, atol=1e-12)


def test_galvanostatic_impossible_current_conserves_o2_and_triggers_physical_limit() -> None:
    """Galvanostatic root-find never rescales r_o2 beyond diffusive supply and enforces exact O2 conservation."""
    net = build_cl_mpl_composite(n_pores_cl=180, n_pores_mpl=240, seed=51)

    # Trigger case: physically impossible current (2e5 A/m^2) exceeds GDL+MPL O2 mass-transfer limit
    res_lim = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=2.0e5,
            stop_on_o2_limit=True,
        ),
    )
    assert res_lim.termination.status == "event:o2_mass_transfer_limit"
    assert res_lim.termination.classification == "physical"
    assert res_lim.budget.max_o2_flux_rel_residual < 1e-10
    assert res_lim.budget.water_rel_residual < 1e-12
    assert float(np.max(res_lim.scalars["apparent_current_a_per_m2"])) < 2.0e5

    # Non-trigger case: achievable 800 A/m^2 tracks target precisely with exact O2 conservation
    res_ok = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=800.0,
        ),
    )
    assert res_ok.termination.status == "completed"
    assert res_ok.budget.max_o2_flux_rel_residual < 1e-10
    assert res_ok.budget.water_rel_residual < 1e-12
    np.testing.assert_allclose(res_ok.scalars["apparent_current_a_per_m2"], 800.0, rtol=1e-5)

    # Bypass 1: stop_on_o2_limit=False caps at true supply ceiling without breaking O2 balance
    res_cont = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=2.0e5,
            min_active_pt_ratio=-1.0,
            stop_on_o2_limit=False,
        ),
    )
    assert res_cont.termination.status == "completed"
    assert res_cont.budget.max_o2_flux_rel_residual < 1e-10
    assert res_cont.budget.water_rel_residual < 1e-12
    assert np.all(res_cont.scalars["apparent_current_a_per_m2"] < 2.0e5)

    # Bypass 2: zero-Pt network in galvanostatic mode triggers physical limit cleanly (zero NaN)
    props = {k: v.copy() for k, v in net.pore_props.items()}
    props["pt_area_m2"] = np.zeros(net.n_pores, dtype=float)
    zero_net = PorousNetwork(
        pore_coords=net.pore_coords,
        pore_radius=net.pore_radius,
        pore_volume=net.pore_volume,
        throat_conns=net.throat_conns,
        throat_radius=net.throat_radius,
        throat_length=net.throat_length,
        region_id=net.region_id,
        region_names=net.region_names,
        boundary_labels=net.boundary_labels,
        domain_size_m=net.domain_size_m,
        pore_props=props,
        throat_props=net.throat_props,
        seed=net.seed,
        metadata=net.metadata,
    )
    res_zero = run_dynamic_pnm(
        zero_net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=500.0,
            min_active_pt_ratio=-1.0,
            stop_on_o2_limit=True,
        ),
    )
    assert res_zero.termination.status == "event:o2_mass_transfer_limit"
    assert res_zero.budget.max_o2_flux_rel_residual < 1e-12
    assert np.all(res_zero.scalars["apparent_current_a_per_m2"] == 0.0)

    # Bypass 3: mid-run ice blockage drives transition from target tracking to O2 mass-transfer limit
    res_block = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=30.0,
            dt_s=0.5,
            temperature_k=253.15,
            lambda_init=10.0,
            reaction_mode="galvanostatic",
            target_current_a_per_m2=6000.0,
            k_li_freeze_per_s=4.0,
            min_active_pt_ratio=0.0,
            stop_on_o2_limit=True,
        ),
    )
    assert res_block.budget.max_o2_flux_rel_residual < 1e-10
    assert res_block.budget.water_rel_residual < 1e-12
    assert res_block.termination.classification == "physical"


def test_dynamic_pnm_decoupled_melting_gate_preserves_subzero_ice() -> None:
    """Supercooling trigger in dynamic PNM never melts existing ice below T_f, then melts above T_f."""
    net = build_cl_standard(n_pores=160, seed=53)

    def temp_profile(t_s: float) -> float:
        if t_s < 4.0:
            return 258.15  # deep freeze below supercooling threshold
        if t_s < 8.0:
            return 270.65  # subzero (-2.5 C), above supercooling trigger (-5 C), below T_f
        return 283.15  # warm (+10 C), above T_f -> melt

    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=12.0,
            dt_s=0.5,
            temperature_k=temp_profile,
            lambda_init=8.0,
            orr_rate_const_m_per_s=6.0e-6,
            nucleation_mode="supercooling_trigger",
            supercooling_threshold_k=5.0,
            use_gibbs_thomson=False,
            k_li_freeze_per_s=3.0,
            k_li_melt_per_s=3.0,
            min_active_pt_ratio=0.0,
        ),
    )
    t = res.times_s
    s_i = res.scalars["ice_saturation_cl"]
    idx_4 = int(np.argmin(np.abs(t - 4.0)))
    idx_8 = int(np.argmin(np.abs(t - 8.0)))
    assert s_i[idx_4] > 0.05
    # Ice must NOT melt during [4 s, 8 s] at 270.65 K (< 273.15 K)
    assert s_i[idx_8] >= s_i[idx_4] - 1e-6
    # Ice MUST melt after warming to 283.15 K
    assert s_i[-1] < 0.25 * s_i[idx_8]
    assert res.budget.water_rel_residual < 1e-12


def test_cnt_stochastic_poisson_nucleation_and_bypasses() -> None:
    """Discrete Poisson CNT nucleation shows stochastic onset, seed reproducibility, and melt reset."""
    net = build_cl_standard(n_pores=180, seed=61)

    # Trigger case: moderate supercooling (-8 C, dT=8 K) triggers stochastic pore nucleation
    cfg_a = DynamicPNMConfig(
        t_end_s=8.0,
        dt_s=0.5,
        temperature_k=265.15,
        lambda_init=9.5,
        orr_rate_const_m_per_s=5.0e-6,
        nucleation_mode="cnt_stochastic",
        nucleation_seed=101,
        use_gibbs_thomson=False,
        k_li_freeze_per_s=3.0,
    )
    res_a1 = run_dynamic_pnm(net, cfg_a)
    res_a2 = run_dynamic_pnm(net, cfg_a)
    assert res_a1.budget.water_rel_residual < 1e-12
    assert float(res_a1.scalars["nucleated_pore_fraction"][-1]) > 0.05
    assert float(res_a1.scalars["ice_saturation_cl"][-1]) > 0.01

    # Bypass 1: identical seed is bit-for-bit reproducible; different seed yields valid distinct trajectory
    np.testing.assert_array_equal(
        res_a1.scalars["ice_saturation_cl"], res_a2.scalars["ice_saturation_cl"]
    )
    np.testing.assert_array_equal(
        res_a1.scalars["nucleated_pore_fraction"], res_a2.scalars["nucleated_pore_fraction"]
    )
    cfg_b = DynamicPNMConfig(
        t_end_s=8.0,
        dt_s=0.5,
        temperature_k=265.15,
        lambda_init=9.5,
        orr_rate_const_m_per_s=5.0e-6,
        nucleation_mode="cnt_stochastic",
        nucleation_seed=202,
        use_gibbs_thomson=False,
        k_li_freeze_per_s=3.0,
    )
    res_b = run_dynamic_pnm(net, cfg_b)
    assert res_b.budget.water_rel_residual < 1e-12
    # At moderate supercooling, independent seeds differ in stochastic pore-by-pore onset
    assert not np.allclose(
        res_a1.scalars["nucleated_pore_fraction"],
        res_b.scalars["nucleated_pore_fraction"],
        atol=1e-12,
    )

    # Non-trigger case: mild supercooling (-2 C) has negligible J_s -> liquid remains supercooled
    res_mild = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=5.0,
            dt_s=0.5,
            temperature_k=271.15,
            lambda_init=9.5,
            orr_rate_const_m_per_s=5.0e-6,
            nucleation_mode="cnt_stochastic",
            nucleation_seed=101,
            use_gibbs_thomson=False,
            k_li_freeze_per_s=3.0,
        ),
    )
    assert float(res_mild.scalars["nucleated_pore_fraction"][-1]) == 0.0
    assert float(res_mild.scalars["ice_saturation_cl"][-1]) == 0.0
    assert float(res_mild.scalars["liquid_saturation_cl"][-1]) > 0.01

    # Bypass 2: warming above T_f melts ice AND resets the nucleation latch
    def freeze_melt_schedule(t_s: float) -> float:
        return 263.15 if t_s < 4.0 else 285.15

    res_reset = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=freeze_melt_schedule,
            lambda_init=9.5,
            orr_rate_const_m_per_s=5.0e-6,
            nucleation_mode="cnt_stochastic",
            nucleation_seed=101,
            use_gibbs_thomson=False,
            k_li_freeze_per_s=3.0,
            k_li_melt_per_s=4.0,
            min_active_pt_ratio=0.0,
        ),
    )
    assert float(np.max(res_reset.scalars["nucleated_pore_fraction"])) > 0.1
    assert float(res_reset.scalars["nucleated_pore_fraction"][-1]) < 0.05
    assert res_reset.budget.water_rel_residual < 1e-12

    # Bypass 3: invalid CNT parameters rejected immediately
    with pytest.raises(ParameterError):
        DynamicPNMConfig(cnt_contact_factor=0.0)
    with pytest.raises(ParameterError):
        DynamicPNMConfig(cnt_contact_factor=1.5)
    with pytest.raises(ParameterError):
        DynamicPNMConfig(cnt_j0_m2_s=-1.0)


def test_micro_butler_volmer_kinetics_and_local_o2_series_resistance_bypasses() -> None:
    """Shared BV kinetics and optional Henry+ionomer+ice local O2 resistance conserve O2 and resist bypasses."""
    from pemfrost.physics.electrochem import (
        effective_surface_reaction_velocity,
        local_o2_series_resistance,
    )

    # Pointwise local_o2_series_resistance & effective_surface_reaction_velocity sanity
    r_dry = float(local_o2_series_resistance(5.0e-9, 0.0, 263.15))
    r_icy = float(local_o2_series_resistance(5.0e-9, 10.0e-9, 263.15))
    r_warm = float(local_o2_series_resistance(5.0e-9, 0.0, 333.15))
    assert r_dry > 0.0
    assert r_icy > 100.0 * r_dry  # 10 nm solid ice film dominates gas-basis local resistance
    assert r_dry > r_warm  # colder ionomer has lower O2 diffusivity -> higher resistance
    k_eff = float(effective_surface_reaction_velocity(1.0e2, r_icy))
    assert 0.0 < k_eff <= 1.0 / r_icy + 1e-12
    # At cold-start ~0.1 A/cm^2 (k_surf ~ 3e-6 m/s), 10 nm solid ice strongly suppresses local ORR
    k_eff_cs = float(effective_surface_reaction_velocity(3.0e-6, r_icy))
    assert k_eff_cs < 0.4 * 3.0e-6

    net = build_cl_mpl_composite(n_pores_cl=160, n_pores_mpl=200, seed=71)

    # 1. Kinetics mode: BV current scales sharply with |eta_c|; local O2 resistance reduces current
    res_bv_lo = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="kinetics",
            kinetics_mode="butler_volmer",
            cathode_overpotential_v=-0.60,
            use_local_o2_resistance=False,
        ),
    )
    res_bv_hi = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="kinetics",
            kinetics_mode="butler_volmer",
            cathode_overpotential_v=-0.72,
            use_local_o2_resistance=False,
        ),
    )
    res_bv_res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=2.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="kinetics",
            kinetics_mode="butler_volmer",
            cathode_overpotential_v=-0.72,
            use_local_o2_resistance=True,
        ),
    )
    assert (
        res_bv_hi.scalars["apparent_current_a_per_m2"][0]
        > 3.0 * res_bv_lo.scalars["apparent_current_a_per_m2"][0]
    )
    assert (
        res_bv_res.scalars["apparent_current_a_per_m2"][0]
        < res_bv_hi.scalars["apparent_current_a_per_m2"][0]
    )
    assert res_bv_res.budget.max_o2_flux_rel_residual < 1e-10
    assert res_bv_res.budget.water_rel_residual < 1e-12

    # 2. Galvanostatic BV mode: tracks 800 A/m^2, solves unified eta_c, and voltage drops with ice growth
    res_galv_bv = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=8.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=7.0,
            reaction_mode="galvanostatic",
            kinetics_mode="butler_volmer",
            target_current_a_per_m2=800.0,
            use_local_o2_resistance=True,
            k_li_freeze_per_s=3.0,
        ),
    )
    assert res_galv_bv.termination.status == "completed"
    np.testing.assert_allclose(res_galv_bv.scalars["apparent_current_a_per_m2"], 800.0, rtol=1e-5)
    assert np.all(res_galv_bv.scalars["cathode_overpotential_v"] < 0.0)
    assert np.all(np.isfinite(res_galv_bv.scalars["cell_voltage_est_v"]))
    assert (
        res_galv_bv.scalars["cell_voltage_est_v"][-1] < res_galv_bv.scalars["cell_voltage_est_v"][0]
    )
    assert res_galv_bv.budget.max_o2_flux_rel_residual < 1e-10
    assert res_galv_bv.budget.water_rel_residual < 1e-12

    # Bypass 1: high voltage_cutoff_v triggers physical event:voltage_cutoff cleanly
    res_vcut = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=4.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            kinetics_mode="butler_volmer",
            target_current_a_per_m2=1000.0,
            voltage_cutoff_v=0.95,
        ),
    )
    assert res_vcut.termination.status == "event:voltage_cutoff"
    assert res_vcut.termination.classification == "physical"

    # Bypass 2: impossible current in BV + local O2 resistance triggers physical O2 limit with exact conservation
    res_lim_bv = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=4.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            kinetics_mode="butler_volmer",
            target_current_a_per_m2=2.0e5,
            use_local_o2_resistance=True,
            stop_on_o2_limit=True,
        ),
    )
    assert res_lim_bv.termination.status == "event:o2_mass_transfer_limit"
    assert res_lim_bv.termination.classification == "physical"
    assert res_lim_bv.budget.max_o2_flux_rel_residual < 1e-10
    assert res_lim_bv.budget.water_rel_residual < 1e-12

    # Bypass 3: non-positive local O2 ice permeability or unsupported kinetics_mode raises ParameterError
    with pytest.raises(ParameterError):
        DynamicPNMConfig(local_o2_ice_permeability_m2_per_s=0.0)
    with pytest.raises(ParameterError):
        DynamicPNMConfig(kinetics_mode="unknown")  # type: ignore[arg-type]

    # Bypass 4: early-termination terminal snapshot must reuse actual BV/galvanostatic c_o2,
    # never falling back to a decoy linear orr_rate_const_m_per_s.
    res_snap = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=263.15,
            reaction_mode="galvanostatic",
            kinetics_mode="butler_volmer",
            target_current_a_per_m2=1000.0,
            orr_rate_const_m_per_s=1.0e-1,  # extreme decoy linear rate (must be ignored!)
            voltage_cutoff_v=0.95,
            snapshot_times_s=(0.0, 10.0),  # force early-termination terminal snapshot path
        ),
    )
    assert res_snap.termination.status == "event:voltage_cutoff"
    t_last = res_snap.times_s[-1]
    assert t_last in res_snap.snapshots
    snap_end = res_snap.snapshots[t_last]
    # Under 1000 A/m^2 BV galvanostatic, CL O2 remains near GDL (>80% of c_o2_gdl),
    # whereas the decoy k=0.1 m/s linear solve would deplete CL O2 to nearly 0.
    cl_acc = net.region_mask("CL") & (snap_end.c_o2_pore > 0.0)
    assert np.any(cl_acc)
    assert float(np.mean(snap_end.c_o2_pore[cl_acc])) > 0.80 * snap_end.c_o2_gdl_mol_per_m3
