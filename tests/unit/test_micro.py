"""Unit tests for pemfrost.micro: generator, invasion, freezing, O2 transport, Pt deactivation, VTP."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from pemfrost.diagnostics import audit_network
from pemfrost.micro import (
    MicroLayerSpec,
    PoreSizeDistribution,
    WettabilitySpec,
    build_cl_mpl_composite,
    build_cl_standard,
    capillary_entry_purcell,
    capillary_entry_washburn,
    evaluate_ice_growth_rule,
    export_vtp,
    freeze_with_expansion,
    generate_network,
    pt_activity_areal_loading,
    pt_activity_film_thickness,
    pt_activity_volume_saturation,
    run_invasion_percolation,
    run_mode_a_sweep,
    throat_conductance_bosanquet,
    throat_conductance_bosanquet_restricted,
)


def test_f1_f2_generator_distributions_periodicity_and_reproducibility() -> None:
    """Generator supports bimodal/lognormal/gaussian/empirical, mixed wettability, cracks, and seeds."""
    net1 = build_cl_standard(n_pores=300, seed=123, periodic_xy=True)
    net2 = build_cl_standard(n_pores=300, seed=123, periodic_xy=True)
    assert net1.geometry_hash() == net2.geometry_hash()
    assert net1.porosity == pytest.approx(0.35, rel=1e-6)
    assert audit_network(net1).ok

    # Empirical pore distribution + mixed bimodal wettability + MPL cracks
    layers = [
        MicroLayerSpec(
            name="CL",
            thickness_m=1.0e-5,
            target_porosity=0.32,
            n_pores=150,
            pore_dist=PoreSizeDistribution(
                kind="empirical",
                empirical_samples_m=(8e-9, 25e-9, 60e-9),
            ),
            wettability=WettabilitySpec(
                kind="mixed_bimodal",
                hydrophilic_fraction=0.3,
                hydrophilic_deg=65.0,
                hydrophobic_deg=120.0,
            ),
            is_catalyst_layer=True,
        ),
        MicroLayerSpec(
            name="MPL",
            thickness_m=2.0e-5,
            target_porosity=0.45,
            n_pores=250,
            pore_dist=PoreSizeDistribution(kind="truncated_gaussian", mean_m=1.0e-7, std_m=3e-8),
            wettability=WettabilitySpec(kind="uniform", mean_deg=150.0),
            is_catalyst_layer=False,
            crack_fraction=0.05,
            crack_radius_m=3.5e-7,
        ),
    ]
    comp = generate_network(layers, lx_m=2e-5, ly_m=2e-5, seed=9)
    rep = audit_network(comp)
    assert rep.ok
    assert np.any(comp.throat_props["is_interfacial"])
    assert np.any(comp.pore_props["is_crack"])
    assert np.all(comp.pore_props["pt_area_m2"][comp.region_mask("MPL")] == 0.0)
    assert np.all(comp.pore_props["pt_area_m2"][comp.region_mask("CL")] > 0.0)


def test_f3_washburn_purcell_and_invasion_percolation_breakthrough() -> None:
    """Washburn & Purcell entry pressures obey physics and invasion detects MPL/GDL breakthrough."""
    net = build_cl_mpl_composite(n_pores_cl=200, n_pores_mpl=300, seed=11)
    pc_w = capillary_entry_washburn(net, temperature_k=263.15)
    pc_p = capillary_entry_purcell(net, temperature_k=263.15)
    assert np.all(np.isfinite(pc_w)) and np.all(np.isfinite(pc_p))

    # Hydrophobic MPL throats must have strictly positive entry pressures
    p0, p1 = net.throat_conns[:, 0], net.throat_conns[:, 1]
    mpl_both = net.region_mask("MPL")[p0] & net.region_mask("MPL")[p1]
    assert np.all(pc_w[mpl_both] > 0.0)

    inv = run_invasion_percolation(net, temperature_k=263.15, inlet_label="membrane")
    # Capillary pressure envelope is non-decreasing
    assert np.all(np.diff(inv.pc_curve_pa) >= -1e-9)
    assert inv.mpl_breakthrough_pc_pa is not None
    assert inv.gdl_breakthrough_pc_pa is not None
    assert inv.gdl_breakthrough_pc_pa >= inv.mpl_breakthrough_pc_pa

    # Exact target saturation extraction
    s_l = inv.saturation_field_at(0.35)
    actual_s = float(np.sum(net.pore_volume * s_l) / net.total_pore_volume_m3)
    assert actual_s == pytest.approx(0.35, abs=1e-12)


def test_f4_ice_growth_rules_and_gibbs_thomson_selective_freezing() -> None:
    """All built-in F4 ice growth rules and Gibbs-Thomson pore-radius selective freezing work."""
    net = build_cl_standard(n_pores=250, seed=5)
    s_i = np.full(net.n_pores, 0.4)
    s_l = np.zeros(net.n_pores)
    for rule in ("wall_film", "pore_filling", "throat_plugging"):
        r_eff, is_open = evaluate_ice_growth_rule(net, s_i, s_l, rule=rule)
        assert r_eff.shape == (net.n_throats,)
        assert np.all(r_eff <= net.throat_radius + 1e-15)
        assert np.all(r_eff[~is_open] == 0.0)

    # At -2 C (271.15 K), Gibbs-Thomson keeps tiny ~6 nm pores unfrozen while ~45 nm pores freeze
    s_l_init = np.full(net.n_pores, 0.5)
    frz_gt = freeze_with_expansion(net, s_l_init, temperature_k=271.15, use_gibbs_thomson=True)
    small = net.pore_radius < 8.0e-9
    large = net.pore_radius > 4.0e-8
    assert np.any(small) and np.any(large)
    assert float(np.mean(frz_gt.s_i_pore[large])) > float(np.mean(frz_gt.s_i_pore[small]))


def test_f5_restricted_bosanquet_pt_deactivation_and_vtp_export(tmp_path: Path) -> None:
    """Restricted Bosanquet <= Bosanquet; Pt models behave monotonically; VTP is valid XML."""
    net = build_cl_standard(n_pores=200, seed=17)
    r_eff = net.throat_radius * 0.5
    open_mask = np.ones(net.n_throats, dtype=bool)
    g_std = throat_conductance_bosanquet(net, r_eff, open_mask)
    g_res = throat_conductance_bosanquet_restricted(net, r_eff, open_mask)
    assert np.all(g_res <= g_std)
    assert np.all(g_res > 0.0)

    # Pt deactivation models all decrease with ice saturation
    s0 = np.zeros(net.n_pores)
    s5 = np.full(net.n_pores, 0.5)
    for fn in (
        pt_activity_areal_loading,
        pt_activity_film_thickness,
        pt_activity_volume_saturation,
    ):
        a0 = fn(net, s0, s0)
        a5 = fn(net, s5, s0)
        assert np.allclose(a0, 1.0)
        assert float(np.mean(a5)) < 1.0

    sweep = run_mode_a_sweep(net, sat_levels=(0.0, 0.4), compute_in_plane=False)
    frz, tr = sweep.snapshots[0.4]
    vtp_path = export_vtp(net, tmp_path / "cl_test.vtp", freezing=frz, transport=tr)
    assert vtp_path.is_file()
    tree = ET.parse(vtp_path)
    root = tree.getroot()
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "PolyData"
    # Verify Ye et al. (2019) pore_access_state and pt_activity arrays exist in PointData
    point_names = {el.attrib["Name"] for el in root.findall(".//PointData/DataArray")}
    assert {"pore_access_state", "pt_activity", "s_i", "c_o2"} <= point_names
    assert math.isfinite(sweep.wall_time_s)
