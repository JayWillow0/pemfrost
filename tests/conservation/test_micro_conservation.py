"""Conservation identity tests for pemfrost.micro (8.7% freezing mass, O2 flux, Pt sum)."""

from __future__ import annotations

import numpy as np
import pytest

from pemfrost.micro import (
    build_cl_mpl_composite,
    build_cl_standard,
    compute_effective_o2_diffusivity,
    freeze_with_expansion,
    run_invasion_percolation,
    run_mode_a_sweep,
)


def test_freezing_volume_expansion_exact_mass_conservation() -> None:
    """Freezing 8.7% volume expansion conserves total water mass to <1e-13 across all regimes."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=400, seed=21)
    inv = run_invasion_percolation(net, temperature_k=263.15)

    for target_s in (0.15, 0.50, 0.85, 0.99):
        s_l = inv.saturation_field_at(target_s)
        frz = freeze_with_expansion(
            net,
            s_l,
            temperature_k=263.15,
            throat_entry_pc_pa=inv.throat_entry_pc_pa,
            allow_gdl_venting=True,
        )
        assert frz.mass_rel_residual < 1e-13
        assert np.all(frz.s_i_pore >= -1e-15)
        assert np.all(frz.s_l_pore >= -1e-15)
        assert np.all(frz.s_i_pore + frz.s_l_pore <= 1.0 + 1e-12)
        if target_s >= 0.50:
            assert frz.n_pores_expanded > 0
            assert frz.displaced_liquid_volume_m3 > 0.0


def test_o2_network_flux_conservation_and_pt_deactivation_sum_identity() -> None:
    """Discrete O2 flux J_in == J_out (<1e-10) and 4-term Pt deactivation sums identically to 1.0."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=400, seed=31)
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.2, 0.4, 0.6, 0.8),
        temperature_k=263.15,
        compute_in_plane=True,
    )
    for pt in sweep.points:
        assert pt.freeze_mass_rel_residual < 1e-13
        assert pt.flux_conservation_rel_residual_z < 1e-10
        # Exact Ye et al. (2019) 4-term Pt catalyst deactivation conservation identity
        pt_sum = (
            pt.active_pt_ratio
            + pt.pt_loss_site_coverage
            + pt.pt_loss_plugged
            + pt.pt_loss_inaccessible
        )
        assert pt_sum == pytest.approx(1.0, abs=1e-12)

    # Verify in-plane x and y flux conservation directly too
    for direction in ("z", "x", "y"):
        res = compute_effective_o2_diffusivity(net, direction=direction)  # type: ignore[arg-type]
        assert res.flux_conservation_rel_residual < 1e-10
        assert res.d_eff_m2_per_s > 0.0


def test_sealed_domain_full_saturation_freezing_conserves_mass_and_bounds() -> None:
    """Without GDL venting at 100% saturation, freezing backs off cleanly without mass loss or overflow."""
    net = build_cl_standard(n_pores=150, seed=13)
    s_l_full = np.ones(net.n_pores, dtype=float)
    frz = freeze_with_expansion(
        net,
        s_l_full,
        temperature_k=253.15,
        allow_gdl_venting=False,
    )
    assert frz.vented_mass_kg == 0.0
    assert frz.mass_rel_residual < 1e-13
    assert np.all(frz.s_i_pore + frz.s_l_pore <= 1.0 + 1e-12)
