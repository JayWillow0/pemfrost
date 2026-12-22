"""Adversarial tests attacking T2 hierarchy, dead-cluster pruning, molecular cutoff, and Pt isolation."""

from __future__ import annotations

import numpy as np
import pytest

from pemfrost.diagnostics import audit_network
from pemfrost.micro import (
    PORE_ACCESSIBLE,
    PORE_INACCESSIBLE,
    PORE_PLUGGED,
    R_MOL_O2_M,
    PorousNetwork,
    build_cl_standard,
    compute_effective_o2_diffusivity,
    evaluate_ice_growth_rule,
    prune_dead_clusters,
    throat_conductance_bosanquet_restricted,
)


def test_bypass_t2_violation_caught_by_network_audit() -> None:
    """Attempt 1: throat wider than endpoint pore must be caught as an error by audit_network."""
    net = build_cl_standard(n_pores=100, seed=1)
    # Inject T2 violation on throat 0
    net.throat_radius[0] = 2.0 * max(
        net.pore_radius[net.throat_conns[0, 0]], net.pore_radius[net.throat_conns[0, 1]]
    )
    report = audit_network(net)
    assert not report.ok
    assert any(f.check == "t2_constraint" for f in report.findings)


def test_bypass_100_percent_blocked_network_never_singular() -> None:
    """Attempt 2: fully frozen network must never hit singular matrix; returns 0 diffusivity & 0 Pt."""
    net = build_cl_standard(n_pores=120, seed=2)
    s_i_full = np.ones(net.n_pores, dtype=float)
    res = compute_effective_o2_diffusivity(net, s_i_pore=s_i_full)
    assert res.d_eff_m2_per_s == 0.0
    assert res.relative_diffusivity == 0.0
    assert not res.percolation.spans_domain
    assert res.percolation.active_pt_ratio == 0.0
    assert res.percolation.pt_loss_plugged == pytest.approx(1.0)
    assert np.all(res.percolation.pore_state == PORE_PLUGGED)


def test_bypass_isolated_open_pore_pocket_excluded_from_gas_and_pt() -> None:
    """Attempt 3: an open CL pore surrounded by plugged throats is strictly INACCESSIBLE (Ye 2019 Fig. 2c)."""
    # Build minimal 4-pore chain: pore 0 (gdl) -- pore 1 (plugged) -- pore 2 (open, isolated!) -- pore 3 (mem)
    coords = np.array(
        [[5e-7, 5e-7, 9e-6], [5e-7, 5e-7, 6e-6], [5e-7, 5e-7, 3e-6], [5e-7, 5e-7, 1e-6]],
        dtype=float,
    )
    r_p = np.full(4, 3e-8, dtype=float)
    v_p = np.full(4, 1e-22, dtype=float)
    conns = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    r_t = np.full(3, 1.5e-8, dtype=float)
    l_t = np.full(3, 3e-6, dtype=float)
    net = PorousNetwork(
        pore_coords=coords,
        pore_radius=r_p,
        pore_volume=v_p,
        throat_conns=conns,
        throat_radius=r_t,
        throat_length=l_t,
        region_id=np.zeros(4, dtype=np.int64),
        region_names=("CL",),
        boundary_labels={
            "gdl": np.array([True, False, False, False]),
            "membrane": np.array([False, False, False, True]),
            "x_min": np.array([True, False, False, False]),
            "x_max": np.array([False, False, False, True]),
            "y_min": np.array([True, False, False, False]),
            "y_max": np.array([False, False, False, True]),
        },
        pore_props={
            "contact_angle_rad": np.full(4, np.radians(100.0)),
            "ionomer_thickness_m": np.full(4, 5e-9),
            "pt_area_m2": np.array([1.0, 1.0, 1.0, 1.0], dtype=float),
            "is_crack": np.zeros(4, dtype=bool),
        },
        throat_props={
            "contact_angle_rad": np.full(3, np.radians(100.0)),
            "is_interfacial": np.zeros(3, dtype=bool),
            "is_crack": np.zeros(3, dtype=bool),
        },
        domain_size_m=(1e-6, 1e-6, 1e-5),
        seed=0,
    )
    # Plug ONLY pore 1 -> pore 0 is ACCESSIBLE, pore 1 is PLUGGED, pores 2 & 3 are OPEN yet INACCESSIBLE!
    s_i = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    s_l = np.zeros(4, dtype=float)
    r_eff, t_open = evaluate_ice_growth_rule(net, s_i, s_l, rule="wall_film")
    g_t = throat_conductance_bosanquet_restricted(net, r_eff, t_open)
    perc = prune_dead_clusters(net, g_t, s_i, s_l, supply_label="gdl", target_label="membrane")

    assert perc.pore_state[0] == PORE_ACCESSIBLE
    assert perc.pore_state[1] == PORE_PLUGGED
    assert perc.pore_state[2] == PORE_INACCESSIBLE
    assert perc.pore_state[3] == PORE_INACCESSIBLE
    assert not perc.spans_domain
    assert perc.active_pt_ratio == pytest.approx(0.25)
    assert perc.pt_loss_plugged == pytest.approx(0.25)
    assert perc.pt_loss_inaccessible == pytest.approx(0.50)
    assert perc.pt_loss_site_coverage == pytest.approx(0.0)


def test_bypass_throat_narrowed_below_o2_molecular_radius_is_strictly_plugged() -> None:
    """Attempt 4: sub-molecular open gap (r_eff < r_mol_O2) must have strictly zero O2 conductance."""
    net = build_cl_standard(n_pores=60, seed=3)
    # Set ice saturation so every throat's geometric r_eff is just below R_MOL_O2_M (0.173 nm)
    tiny_ratio = (0.5 * R_MOL_O2_M / net.pore_radius) ** 2
    s_i = np.clip(1.0 - tiny_ratio, 0.0, 0.999999)
    s_l = np.zeros_like(s_i)
    r_eff, t_open = evaluate_ice_growth_rule(net, s_i, s_l, rule="wall_film", r_mol_m=R_MOL_O2_M)
    g_t = throat_conductance_bosanquet_restricted(net, r_eff, t_open, r_mol_m=R_MOL_O2_M)
    assert not np.any(t_open)
    assert np.all(r_eff == 0.0)
    assert np.all(g_t == 0.0)


def test_bypass_partially_filled_sealed_domain_freezing_exact_mass_and_volume() -> None:
    """Attempt 5: 96% liquid-filled sealed domain (partial free volume < 8.7% expansion) stays exact."""
    from pemfrost.micro import freeze_with_expansion

    net = build_cl_standard(n_pores=100, seed=4)
    s_l = np.full(net.n_pores, 0.96, dtype=float)
    frz = freeze_with_expansion(net, s_l, temperature_k=253.15, allow_gdl_venting=False)
    assert frz.mass_rel_residual < 1e-13
    assert frz.vented_mass_kg == 0.0
    assert np.all(frz.s_i_pore >= -1e-15)
    assert np.all(frz.s_l_pore >= -1e-15)
    assert np.all(frz.s_i_pore + frz.s_l_pore <= 1.0 + 1e-12)
    # Some ice DID form using the 4% free volume, and the rest stayed liquid
    assert float(np.mean(frz.s_i_pore)) > 0.3
    assert float(np.mean(frz.s_l_pore)) > 0.3


def test_mesh_invariant_pt_area_and_ionomer_volume_scaling_and_bypasses() -> None:
    """Physical Pt area and CL ionomer volume remain invariant across pore-count refinement."""
    from pemfrost.core.exceptions import ParameterError
    from pemfrost.micro import (
        DynamicPNMConfig,
        MicroLayerSpec,
        generate_network,
        run_dynamic_pnm,
    )

    pt_per_geo: list[float] = []
    ion_fracs: list[float] = []
    for n_p in (250, 600, 1400):
        net = build_cl_standard(n_pores=n_p, seed=17)
        a_geo = net.domain_size_m[0] * net.domain_size_m[1]
        v_bulk = a_geo * net.domain_size_m[2]
        pt_per_geo.append(float(np.sum(net.pore_props["pt_area_m2"])) / a_geo)
        ion_fracs.append(float(np.sum(net.pore_props["ionomer_volume_m3"])) / v_bulk)

    # Pt/A_geo must be realistic (~60-130) and strictly mesh-invariant (no N^(1/3) drift)
    assert all(50.0 <= r <= 150.0 for r in pt_per_geo)
    assert max(pt_per_geo) / min(pt_per_geo) < 1.15
    # Target CL ionomer volume fraction (0.23) must be matched identically across all N
    np.testing.assert_allclose(ion_fracs, 0.23, rtol=1e-12)

    # Bypass 1: ionomer_volume_fraction=None still uses multiplicity-scaled 3*V/r (mesh-invariant)
    v_frac_film: list[float] = []
    for n_p in (250, 1000):
        spec = MicroLayerSpec(
            name="CL",
            thickness_m=10.0e-6,
            n_pores=n_p,
            target_porosity=0.40,
            ionomer_volume_fraction=None,
        )
        net_f = generate_network([spec], seed=21)
        v_bulk = net_f.domain_size_m[0] * net_f.domain_size_m[1] * net_f.domain_size_m[2]
        v_frac_film.append(float(np.sum(net_f.pore_props["ionomer_volume_m3"])) / v_bulk)
    assert max(v_frac_film) / min(v_frac_film) < 1.15

    # Bypass 2: hand-built network omitting ionomer_volume_m3 falls back cleanly in dynamic PNM
    net_full = build_cl_standard(n_pores=120, seed=29)
    stripped_props = {
        k: v.copy()
        for k, v in net_full.pore_props.items()
        if k not in ("ionomer_volume_m3", "pore_wall_area_m2")
    }
    net_stripped = PorousNetwork(
        pore_coords=net_full.pore_coords,
        pore_radius=net_full.pore_radius,
        pore_volume=net_full.pore_volume,
        throat_conns=net_full.throat_conns,
        throat_radius=net_full.throat_radius,
        throat_length=net_full.throat_length,
        region_id=net_full.region_id,
        region_names=net_full.region_names,
        boundary_labels=net_full.boundary_labels,
        domain_size_m=net_full.domain_size_m,
        pore_props=stripped_props,
        throat_props=net_full.throat_props,
        seed=net_full.seed,
        metadata=net_full.metadata,
    )
    res_strip = run_dynamic_pnm(
        net_stripped,
        DynamicPNMConfig(t_end_s=2.0, dt_s=0.5, temperature_k=263.15),
    )
    assert res_strip.budget.water_rel_residual < 1e-12

    # Bypass 3: unphysical ionomer_volume_fraction (> 1 - porosity or negative) raises ParameterError
    for bad_frac in (-0.05, 0.65):
        with pytest.raises(ParameterError):
            MicroLayerSpec(
                name="CL",
                thickness_m=10.0e-6,
                n_pores=100,
                target_porosity=0.40,
                ionomer_volume_fraction=bad_frac,
            )


def test_agglomerate_backbone_bimodal_topology_diffusivity_and_bypasses() -> None:
    """Default agglomerate_backbone topology preserves bimodal PSD and yields realistic CL D_eff/D_mol."""
    from pemfrost.core.exceptions import ParameterError
    from pemfrost.micro import MicroLayerSpec, build_cl_mpl_composite

    # Trigger / old-vs-new: default agglomerate_backbone vs legacy random_knn
    net_bb = build_cl_standard(n_pores=600, seed=42)
    net_knn = build_cl_standard(n_pores=600, bimodal_topology="random_knn", seed=42)
    assert audit_network(net_bb).ok
    assert audit_network(net_knn).ok

    # Bimodal pore-size distribution preserved identically (both primary <12 nm and secondary >25 nm)
    assert np.sum(net_bb.pore_radius < 12.0e-9) > 100
    assert np.sum(net_bb.pore_radius > 25.0e-9) > 100
    np.testing.assert_allclose(net_bb.pore_radius, net_knn.pore_radius, rtol=1e-12)

    tr_bb = compute_effective_o2_diffusivity(net_bb, temperature_k=253.15, pressure_pa=101325.0)
    tr_knn = compute_effective_o2_diffusivity(net_knn, temperature_k=253.15, pressure_pa=101325.0)
    assert 0.01 <= tr_bb.relative_diffusivity <= 0.06
    assert tr_bb.relative_diffusivity > 5.0 * tr_knn.relative_diffusivity

    # Mesh invariance across N = 250, 500, 1000
    d_vals = [
        compute_effective_o2_diffusivity(
            build_cl_standard(n_pores=n_p, seed=42), temperature_k=253.15, pressure_pa=101325.0
        ).relative_diffusivity
        for n_p in (250, 500, 1000)
    ]
    assert max(d_vals) / min(d_vals) < 1.35

    # Bypass 1: periodic_xy=True passes audit and spans domain
    net_per = build_cl_standard(n_pores=300, periodic_xy=True, seed=43)
    assert audit_network(net_per).ok
    tr_per = compute_effective_o2_diffusivity(net_per, temperature_k=253.15, pressure_pa=101325.0)
    assert tr_per.percolation.spans_domain and tr_per.relative_diffusivity >= 0.01

    # Bypass 2: multi-layer CL+MPL composite preserves interfacial connectivity & T2 hierarchy
    net_comp = build_cl_mpl_composite(n_pores_cl=250, n_pores_mpl=350, seed=44)
    assert audit_network(net_comp).ok
    tr_comp = compute_effective_o2_diffusivity(net_comp, temperature_k=263.15, pressure_pa=151987.5)
    assert tr_comp.percolation.spans_domain and tr_comp.relative_diffusivity > 0.008

    # Bypass 3: unknown bimodal_topology rejected immediately
    with pytest.raises(ParameterError, match="bimodal_topology"):
        MicroLayerSpec(
            name="CL",
            thickness_m=10.0e-6,
            n_pores=100,
            target_porosity=0.35,
            bimodal_topology="invalid_topology",  # type: ignore[arg-type]
        )
