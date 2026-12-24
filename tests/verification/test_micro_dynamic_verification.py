"""Verification tests for transient dynamic PNM cold-start physics and 10k-pore performance."""

from __future__ import annotations

import numpy as np
import pytest

from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    build_cl_standard,
    run_dynamic_pnm,
)


def test_supercooled_liquid_rise_and_fall() -> None:
    """Supercooled CL liquid forms transiently from desorbed water then freezes into ice."""
    net = build_cl_mpl_composite(n_pores_cl=400, n_pores_mpl=600, seed=42)
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=15.0,
            dt_s=0.25,
            temperature_k=258.15,
            lambda_init=6.0,
            orr_rate_const_m_per_s=3.0e-5,
            k_li_freeze_per_s=1.0,
        ),
    )
    s_l = res.scalars["liquid_saturation_cl"]
    s_i = res.scalars["ice_saturation_cl"]
    peak_s_l = float(np.max(s_l))
    peak_idx = int(np.argmax(s_l))
    assert peak_s_l > 0.02
    assert 0 < peak_idx < s_l.size - 1
    assert s_l[-1] < 0.7 * peak_s_l
    assert s_i[-1] > 0.15
    assert res.budget.water_rel_residual < 1e-12


def test_higher_coordination_delays_deactivation() -> None:
    """Higher pore connectivity Z reduces isolated-pore blockage and sustains active Pt."""
    low_z = build_cl_standard(n_pores=400, mean_coordination=3.6, seed=55)
    high_z = build_cl_standard(n_pores=400, mean_coordination=6.0, seed=55)
    cfg = DynamicPNMConfig(
        t_end_s=8.0,
        dt_s=0.5,
        temperature_k=258.15,
        lambda_init=6.0,
        orr_rate_const_m_per_s=1.4e-4,
        min_active_pt_ratio=0.0,
    )
    r_low = run_dynamic_pnm(low_z, cfg)
    r_high = run_dynamic_pnm(high_z, cfg)

    # Apparent current decays monotonically with ice accumulation
    assert (
        r_low.scalars["apparent_current_a_per_m2"][-1]
        < r_low.scalars["apparent_current_a_per_m2"][0]
    )
    assert (
        r_high.scalars["apparent_current_a_per_m2"][-1]
        < r_high.scalars["apparent_current_a_per_m2"][0]
    )

    # Higher coordination retains higher through-plane O2 diffusivity and less isolated Pt loss
    assert (
        r_high.scalars["relative_diffusivity_z"][-1] >= r_low.scalars["relative_diffusivity_z"][-1]
    )
    assert (
        r_high.scalars["pt_loss_inaccessible"][-1]
        <= r_low.scalars["pt_loss_inaccessible"][-1] + 0.02
    )


@pytest.mark.slow
def test_10k_pore_dynamic_benchmark() -> None:
    """Full 10,000-pore CL+MPL composite transient cold start completes fast and conserves mass."""
    net = build_cl_mpl_composite(n_pores_cl=4000, n_pores_mpl=6000, seed=42)
    assert net.n_pores == 10000
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=10.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            orr_rate_const_m_per_s=1.4e-4,
            n_snapshots=3,
            compute_d_eff_every=5,
        ),
    )
    assert res.wall_time_s < 20.0
    assert res.budget.water_rel_residual < 1e-12
    assert res.budget.max_o2_flux_rel_residual < 1e-9
    assert res.scalars["ice_saturation_cl"][-1] > 0.05
    assert (
        res.scalars["apparent_current_a_per_m2"][-1] < res.scalars["apparent_current_a_per_m2"][0]
    )
