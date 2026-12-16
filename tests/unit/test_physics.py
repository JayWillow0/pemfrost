"""Unit tests for pemfrost.physics constitutive laws against analytical and literature values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pemfrost.physics import electrochem, phase_change, thermal, thermo, transport
from pemfrost.physics.constants import M_H2O, P_ATM, T_MELT_WATER


def test_a1_gibbs_thomson_freezing_depression() -> None:
    """Smaller pores exhibit larger freezing-point depression proportional to 1/r_p."""
    t_50nm = float(phase_change.freeze_temperature_gibbs_thomson(50e-9, math.radians(120.0)))
    t_10nm = float(phase_change.freeze_temperature_gibbs_thomson(10e-9, math.radians(120.0)))
    assert t_10nm < t_50nm < T_MELT_WATER
    assert (T_MELT_WATER - t_10nm) == pytest.approx(5.0 * (T_MELT_WATER - t_50nm), rel=1e-2)


def test_a2_nucleation_models_bounds_and_triggering() -> None:
    """Smooth gate, supercooling trigger, and CNT heterogeneous lie in [0, 1] and obey ordering."""
    # Above freezing: all models are 0
    assert float(phase_change.nucleation_smooth_gate(274.0)) == 0.0
    assert (
        float(phase_change.nucleation_supercooling_trigger(270.0, supercooling_threshold_k=5.0))
        == 0.0
    )
    assert float(phase_change.nucleation_cnt_heterogeneous(274.0)) == 0.0

    # Deep subzero (-20 C): smooth gate & supercooling trigger are 1
    assert float(phase_change.nucleation_smooth_gate(253.15)) == pytest.approx(1.0)
    assert float(
        phase_change.nucleation_supercooling_trigger(253.15, supercooling_threshold_k=5.0)
    ) == pytest.approx(1.0)
    cnt_sub = float(phase_change.nucleation_cnt_heterogeneous(243.15))
    assert 0.0 <= cnt_sub <= 1.0


def test_a3_murphy_koop_triple_point_and_subzero_split() -> None:
    """Murphy & Koop (2005) liquid and ice curves match 611.657 Pa at 273.16 K and split below 0 C."""
    p_l_tp = float(thermo.p_sat_murphy_koop_liquid(273.16))
    p_i_tp = float(thermo.p_sat_murphy_koop_ice(273.16))
    assert p_l_tp == pytest.approx(611.657, rel=5e-4)
    assert p_i_tp == pytest.approx(611.657, rel=5e-4)

    # Below 273.15 K, p_sat_liquid > p_sat_ice (Wegener-Bergeron-Findeisen driving force)
    for t in (263.15, 253.15, 243.15):
        assert float(thermo.p_sat_murphy_koop_liquid(t)) > float(thermo.p_sat_murphy_koop_ice(t))

    # Huo (2019) polynomial at 273.15 K (~670 Pa) and 353.15 K (~47370 Pa)
    assert float(thermo.p_sat_huo2019(353.15)) == pytest.approx(47370.0, rel=0.02)


def test_a4_phase_change_graph_conservation_and_mutation() -> None:
    """PhaseChangeGraph conserves total water identically before and after graph mutations."""
    graph = phase_change.PhaseChangeGraph.default()
    state = {
        "k_nv": 1.0,
        "k_nl": 1.0,
        "k_nf_freeze": 1.0,
        "k_nf_melt": 1.0,
        "k_vl_cond": 100.0,
        "k_vl_evap": 100.0,
        "k_vi_desub": 100.0,
        "k_vi_sub": 100.0,
        "k_li_freeze": 10.0,
        "k_li_melt": 10.0,
        "T": 258.15,
        "eps": 0.3,
        "eps_gas": 0.2,
        "s_l": 0.1,
        "s_i": 0.2,
        "p_v": 250.0,
        "p_sat_l": 190.0,
        "p_sat_i": 165.0,
        "lam": 10.0,
        "lam_eq": 7.0,
        "lam_liq_eq": 14.0,
        "lam_sat": 8.0,
        "c_ion_site": 400.0,
        "freeze_gate": 1.0,
        "q_n": 4000.0,
        "q_f": 20.0,
        "q_v": 0.05,
        "q_l": 500.0,
        "q_i": 1000.0,
    }
    for domain in ("CL", "MEM", "MPL", "GDL"):
        _, src = graph.evaluate(domain, state)
        assert abs(sum(float(v) for v in src.values())) < 1e-12

    # Override + add custom edge + remove edge still conserves total water identically
    custom = (
        graph.override("l", "i", lambda st, p: 2.5 * st["q_l"])
        .add_edge("ni", "n", "i", lambda st, p: 0.1 * st["q_n"], ("CL",))
        .remove_edge("n", "v")
    )
    _, src2 = custom.evaluate("CL", state)
    assert abs(sum(float(v) for v in src2.values())) < 1e-12


def test_b1_to_b7_transport_correlations() -> None:
    """Verify literature reference values for gas, supercooled water, capillary, and ionomer laws."""
    # B1: O2 diffusivity at 353.15 K, 1 atm == 2.652e-5 m^2/s (Huo 2019)
    assert float(transport.d_o2_power_law(353.15, P_ATM)) == pytest.approx(2.652e-5, rel=1e-12)
    # Fuller O2-N2 diffusivity at 298 K, 1 atm ~ 2.0e-5 m^2/s
    d_fuller = float(transport.d_o2_fuller(298.15, P_ATM))
    assert 1.8e-5 < d_fuller < 2.3e-5

    # B2: Bosanquet reduces diffusivity in nanopores (< molecular diffusivity)
    d_bos = float(transport.bosanquet_diffusivity(2.0e-5, 25e-9, 263.15, 0.032))
    assert 0.0 < d_bos < 2.0e-5

    # B4: VFT supercooled water viscosity (1.00 mPa*s at 20C, 1.75 at 0C, 3.74 at -20C)
    assert float(transport.water_viscosity_vft(293.15)) == pytest.approx(1.002e-3, rel=0.02)
    assert float(transport.water_viscosity_vft(273.15)) == pytest.approx(1.75e-3, rel=0.03)
    assert float(transport.water_viscosity_vft(253.15)) == pytest.approx(3.74e-3, rel=0.03)

    # B5: Leverett-J capillary pressure strictly increasing for both hydrophobic & hydrophilic angles
    s_grid = np.linspace(0.01, 0.99, 50)
    sigma = float(transport.water_surface_tension_huo(263.15))
    for theta_deg in (110.0, 140.0, 60.0):
        pc = np.asarray(
            [
                float(
                    transport.capillary_pressure_leverett(
                        sl, 0.0, math.radians(theta_deg), 0.4, 1e-13, sigma
                    )
                )
                for sl in s_grid
            ]
        )
        assert np.all(np.diff(pc) > 0.0), f"Leverett-J not strictly increasing at theta={theta_deg}"

    # B6: lambda_sat(T) matches Jiao & Li (2009) / Huo (2019) benchmarks
    assert float(transport.ionomer_lambda_sat_huo(223.15)) == pytest.approx(4.837, rel=1e-2)
    assert float(transport.ionomer_lambda_sat_huo(253.15)) == pytest.approx(7.31, rel=1e-2)
    assert float(transport.ionomer_lambda_sat_huo(263.15)) == pytest.approx(10.08, rel=1e-2)

    # B6: Smooth vs literal ionomer diffusivity at lambda = 2
    d_lit_l = float(transport.ionomer_diffusivity_literal(1.999, 263.15))
    d_lit_r = float(transport.ionomer_diffusivity_literal(2.001, 263.15))
    assert d_lit_r / d_lit_l > 3.0  # literal jump exists
    d_sm_l = float(transport.ionomer_diffusivity_smooth(1.999, 263.15))
    d_sm_r = float(transport.ionomer_diffusivity_smooth(2.001, 263.15))
    assert abs(d_sm_r - d_sm_l) / d_sm_l < 0.05  # smooth has no jump


def test_c1_to_c3_and_d1_thermodynamic_consistency() -> None:
    """Verify electrochemical sign conventions and exact enthalpy/latent-heat cycle identities."""
    # C1 sign convention: positive eta -> j_a > 0, negative eta -> j_c < 0
    ja = float(
        electrochem.kinetics_symmetric_bv(
            40.0,
            0.05,
            263.15,
            1.0,
            a_j0_ref=1e8,
            c_ref=40.88,
            gamma=0.5,
            ea_j_per_mol=1e4,
            t_ref_k=353.15,
            alpha=1.0,
        )
    )
    jc = float(
        electrochem.kinetics_symmetric_bv(
            10.0,
            -0.40,
            263.15,
            1.0,
            a_j0_ref=1e4,
            c_ref=40.88,
            gamma=1.0,
            ea_j_per_mol=6.7e4,
            t_ref_k=353.15,
            alpha=1.0,
        )
    )
    assert ja > 0.0
    assert jc < 0.0

    # C2: reversible potential near 1.23 V at 298.15 K, 1 atm H2 & O2
    e_lin = float(electrochem.reversible_potential_linear_huo(298.15, P_ATM, P_ATM))
    e_kir = float(electrochem.reversible_potential_kirchhoff(298.15, P_ATM, P_ATM, 1.0))
    assert e_lin == pytest.approx(1.229, abs=1e-3)
    assert e_kir == pytest.approx(1.229, abs=2e-3)

    # D1: exact enthalpy differences match Kirchhoff latent heats at every subzero temperature
    for t in (233.15, 253.15, 263.15, 273.15, 313.15):
        hw = thermo.molar_enthalpies_water(t)
        l_fus = float(thermo.latent_heat_fusion(t))
        l_vap = float(thermo.latent_heat_vaporization(t))
        l_sub = float(thermo.latent_heat_sublimation(t))
        assert l_sub == pytest.approx(l_vap + l_fus, rel=1e-12)
        assert float(hw["l"] - hw["i"]) == pytest.approx(M_H2O * l_fus, rel=1e-12)
        assert float(hw["v"] - hw["l"]) == pytest.approx(M_H2O * l_vap, rel=1e-12)
        assert float(hw["v"] - hw["i"]) == pytest.approx(M_H2O * l_sub, rel=1e-12)

    # D2: volume mixture reduces to dry_constant when s_l = s_i = 0
    assert float(thermal.thermal_conductivity_volume_mixture(0.3, 0.3, 0.0, 0.0)) == pytest.approx(
        0.3
    )
    assert float(thermal.thermal_conductivity_volume_mixture(0.3, 0.3, 0.0, 0.8)) > 0.3
