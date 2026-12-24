"""End-to-end conservation tests for microscale-bridged macroscale DAE cold-start runs."""

from __future__ import annotations

import numpy as np

from pemfrost.bridge import homogenize_effective_properties, to_macro_closures
from pemfrost.diagnostics import audit_conservation, lint_model
from pemfrost.macro import ConstantCurrent, MacroModel, SolverOptions, solve_macro
from pemfrost.micro import build_cl_mpl_composite, build_cl_standard, run_mode_a_sweep
from pemfrost.presets import load_preset


def test_end_to_end_bridged_macro_cold_start_conservation() -> None:
    """Bridged micro -> macro 1D MEA DAE integrates smoothly and conserves water/species/energy/charge."""
    # Single-layer homogeneous CL table exercises all 4 closures (including capillary pc/k_rl)
    net_cl = build_cl_standard(n_pores=200, seed=42)
    sweep_cl = run_mode_a_sweep(
        net_cl,
        sat_levels=(0.0, 0.15, 0.35, 0.55, 0.75, 0.90),
        temperature_k=263.15,
        compute_in_plane=False,
        save_snapshots=False,
    )
    table_cl = homogenize_effective_properties(sweep_cl, n_grid=15, n_pc_grid=21)

    # Composite CL+MPL table exercises REV-aware auto-omission of slab capillary curves
    net_comp = build_cl_mpl_composite(n_pores_cl=180, n_pores_mpl=240, seed=42)
    sweep_comp = run_mode_a_sweep(
        net_comp,
        sat_levels=(0.0, 0.20, 0.45, 0.75),
        temperature_k=263.15,
        compute_in_plane=False,
        save_snapshots=False,
    )
    table_comp = homogenize_effective_properties(sweep_comp, n_grid=15, n_pc_grid=21)

    for preset_name, lam_init, table, expect_cap in (
        ("standard", 6.5, table_cl, True),
        ("huo2019", 4.0, table_comp, False),
    ):
        base_preset = load_preset(preset_name)
        bundle = to_macro_closures(
            table,
            diffusivity_mode="relative_to_dry",
            include_capillary="auto",
        )
        assert ("capillary.k_rl" in bundle.closures) is expect_cap
        model = MacroModel(
            base_preset,
            overrides=bundle.closures,
            protocol=ConstantCurrent(current_density_a_per_m2=1000.0),
        )
        report = lint_model(model)
        assert report.ok
        res = solve_macro(
            preset_name,
            t_end_s=20.0,
            overrides={"macro.lambda_init": lam_init, **bundle.closures},
            protocol=ConstantCurrent(current_density_a_per_m2=1000.0),
            solver_options=SolverOptions(reltol=1e-9, abstol=1e-11),
        )

        assert res.termination.classification == "physical"
        assert res.times_s[-1] > 1.0
        assert np.all(np.isfinite(res.scalars["voltage_v"]))
        assert np.all(np.isfinite(res.scalars["max_ccl_ice"]))
        assert float(np.max(res.scalars["max_ccl_ice"])) > 0.05

        audit_conservation(res, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)
