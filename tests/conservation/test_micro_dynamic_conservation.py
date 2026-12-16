"""Conservation identity tests for transient dynamic pore-network simulations."""

from __future__ import annotations

import numpy as np
import pytest

from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    run_dynamic_pnm,
)


@pytest.mark.parametrize(
    ("reaction_mode", "allow_vap", "allow_liq", "weights"),
    [
        ("kinetics", True, True, (1.0, 0.0, 0.0)),
        ("galvanostatic", True, True, (1.0, 0.0, 0.0)),
        ("kinetics", False, False, (1.0, 0.0, 0.0)),
        ("kinetics", True, False, (0.5, 0.3, 0.2)),
        ("galvanostatic", False, True, (0.2, 0.5, 0.3)),
    ],
)
def test_global_water_conservation_across_modes(
    reaction_mode: str,
    allow_vap: bool,
    allow_liq: bool,
    weights: tuple[float, float, float],
) -> None:
    net = build_cl_mpl_composite(n_pores_cl=250, n_pores_mpl=350, seed=42)
    cfg = DynamicPNMConfig(
        t_end_s=6.0,
        dt_s=0.5,
        temperature_k=258.15,
        lambda_init=5.5,
        reaction_mode=reaction_mode,  # type: ignore[arg-type]
        target_current_a_per_m2=1200.0,
        orr_rate_const_m_per_s=1.4e-4,
        product_water_weights=weights,
        allow_gdl_vapor_exchange=allow_vap,
        allow_gdl_liquid_venting=allow_liq,
    )
    res = run_dynamic_pnm(net, cfg)
    assert res.budget.water_rel_residual < 1e-12
    assert res.budget.produced_water_mol > 0.0
    if not allow_vap:
        assert abs(res.budget.net_vapor_in_gdl_mol) == 0.0
    if not allow_liq:
        assert abs(res.budget.vented_liquid_gdl_mol) == 0.0
    assert res.budget.max_expansion_mass_rel_residual < 1e-12


def test_o2_flux_and_pt_deactivation_identities() -> None:
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=7)
    res = run_dynamic_pnm(
        net,
        DynamicPNMConfig(
            t_end_s=8.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=6.0,
            orr_rate_const_m_per_s=1.5e-4,
        ),
    )
    assert res.budget.max_o2_flux_rel_residual < 1e-9

    # Exact 4-part Pt deactivation sum == 1.0 at every single time step (Ye et al. 2019)
    total_pt_partition = (
        res.scalars["active_pt_ratio"]
        + res.scalars["pt_loss_site_coverage"]
        + res.scalars["pt_loss_plugged"]
        + res.scalars["pt_loss_inaccessible"]
    )
    np.testing.assert_allclose(total_pt_partition, 1.0, atol=1e-12)

    # Non-negativity of all phase fractions and saturations
    for key in (
        "ice_saturation_global",
        "ice_saturation_cl",
        "liquid_saturation_global",
        "liquid_saturation_cl",
        "active_pt_ratio",
        "pt_loss_site_coverage",
        "pt_loss_plugged",
        "pt_loss_inaccessible",
    ):
        assert np.all(res.scalars[key] >= -1e-15), f"Negative value in {key}"
