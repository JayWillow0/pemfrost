"""Verification tests for pemfrost.micro: sensitivity studies and 10^4-pore CL+MPL benchmark."""

from __future__ import annotations

import json

import pytest

from pemfrost.diagnostics import audit_network
from pemfrost.micro import (
    MicroLayerSpec,
    PoreSizeDistribution,
    WettabilitySpec,
    build_cl_mpl_composite,
    build_cl_standard,
    compute_effective_o2_diffusivity,
    generate_network,
    run_invasion_percolation,
    run_mode_a_sweep,
)


def test_pore_size_and_contact_angle_mechanistic_sensitivities() -> None:
    """Verify physical pore-size (Knudsen + capillary) and wettability trends."""
    # 1. Pore-size sensitivity: larger pores -> higher dry D_eff/D_mol & lower breakthrough p_c
    small_cl = generate_network(
        [
            MicroLayerSpec(
                name="CL",
                thickness_m=1e-5,
                target_porosity=0.35,
                n_pores=350,
                pore_dist=PoreSizeDistribution(
                    kind="truncated_gaussian", mean_m=1.5e-8, std_m=3e-9, r_min_m=5e-9, r_max_m=4e-8
                ),
                wettability=WettabilitySpec(kind="uniform", mean_deg=110.0),
            )
        ],
        seed=42,
    )
    large_cl = generate_network(
        [
            MicroLayerSpec(
                name="CL",
                thickness_m=1e-5,
                target_porosity=0.35,
                n_pores=350,
                pore_dist=PoreSizeDistribution(
                    kind="truncated_gaussian",
                    mean_m=8.0e-8,
                    std_m=1.5e-8,
                    r_min_m=2e-8,
                    r_max_m=2e-7,
                ),
                wettability=WettabilitySpec(kind="uniform", mean_deg=110.0),
            )
        ],
        seed=42,
    )
    d_small = compute_effective_o2_diffusivity(small_cl).relative_diffusivity
    d_large = compute_effective_o2_diffusivity(large_cl).relative_diffusivity
    assert d_large > d_small

    bt_small = run_invasion_percolation(small_cl).gdl_breakthrough_pc_pa
    bt_large = run_invasion_percolation(large_cl).gdl_breakthrough_pc_pa
    assert bt_small is not None and bt_large is not None
    assert bt_small > bt_large > 0.0

    # 2. Contact-angle sensitivity: hydrophilic (<90) < moderately hydrophobic (105) < superhydrophobic (140)
    bt_by_theta: list[float] = []
    for theta in (70.0, 105.0, 140.0):
        net = build_cl_standard(
            n_pores=300, contact_angle_deg=theta, contact_angle_std_deg=0.0, seed=19
        )
        bt = run_invasion_percolation(net).gdl_breakthrough_pc_pa
        assert bt is not None
        bt_by_theta.append(bt)
    assert bt_by_theta[0] < 0.0 < bt_by_theta[1] < bt_by_theta[2]


def test_coordination_number_delays_percolation_deactivation() -> None:
    """Higher pore connectivity Z increases percolating gas & active Pt retention (Ye et al. 2019 Fig. 10)."""
    low_z = build_cl_standard(n_pores=400, mean_coordination=4.0, seed=77)
    high_z = build_cl_standard(n_pores=400, mean_coordination=8.0, seed=77)
    sw_low = run_mode_a_sweep(low_z, sat_levels=(0.0, 0.5), compute_in_plane=False)
    sw_high = run_mode_a_sweep(high_z, sat_levels=(0.0, 0.5), compute_in_plane=False)

    assert sw_high.points[0].relative_diffusivity_z > sw_low.points[0].relative_diffusivity_z
    assert sw_high.points[-1].percolating_gas_fraction >= sw_low.points[-1].percolating_gas_fraction


@pytest.mark.slow
def test_10k_pore_cl_mpl_composite_benchmark_exit_gate() -> None:
    """10^4-pore CL+MPL composite run completes in seconds with exact mass and flux conservation."""
    net = build_cl_mpl_composite(n_pores_cl=3500, n_pores_mpl=6500, seed=42)
    assert net.n_pores == 10000
    audit = audit_network(net)
    assert audit.ok
    assert audit.dry_spans_through_plane

    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.25, 0.50),
        temperature_k=263.15,
        compute_in_plane=False,
        save_snapshots=False,
    )
    assert sweep.wall_time_s < 30.0
    assert sweep.points[0].relative_diffusivity_z > sweep.points[-1].relative_diffusivity_z
    assert sweep.points[0].active_pt_ratio > sweep.points[-1].active_pt_ratio
    for pt in sweep.points:
        assert pt.freeze_mass_rel_residual < 1e-13
        assert pt.flux_conservation_rel_residual_z < 1e-10

    # Manifest & JSON export valid for downstream homogenization consumers
    payload = json.loads(sweep.to_json())
    assert payload["model_protocol"] == "micro-mode-a-v1"
    assert payload["manifest"]["seed"] == 42
