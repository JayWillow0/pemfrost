"""Verification tests: smoothness linter, event classification, and grid convergence."""

from __future__ import annotations

from pemfrost.benchmarks import run_grid_convergence_study
from pemfrost.diagnostics import lint_model
from pemfrost.macro import MacroModel, default_events, solve_macro
from pemfrost.presets import load_preset


def test_smoothness_linter_flags_literal_discontinuity_and_passes_smooth_presets() -> None:
    """lint_model must warn on huo2019_literal (lambda=2 jump) and pass smooth presets."""
    rep_smooth = lint_model(MacroModel("huo2019"))
    assert rep_smooth.ok
    assert rep_smooth.is_smooth

    rep_sc = lint_model(MacroModel("tajiri2007_supercooled"))
    assert rep_sc.ok
    assert rep_sc.is_smooth

    rep_lit = lint_model(load_preset("huo2019_literal"))
    assert rep_lit.ok  # warning, not fatal error
    assert not rep_lit.is_smooth
    assert any(f.key == "ionomer.diffusivity" and f.check == "smoothness" for f in rep_lit.warnings)


def test_event_classifications_physical_vs_domain_guard() -> None:
    """Physical shutdown events and domain guards are classified distinctly."""
    # Physical voltage_cutoff on tajiri2007_supercooled at -20C, lam0=6
    r_phys = solve_macro(
        "tajiri2007_supercooled",
        t_end_s=60.0,
        overrides={"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 6.0},
    )
    assert r_phys.termination.classification == "physical"
    assert r_phys.termination.event_name == "voltage_cutoff"
    assert abs(r_phys.scalars["voltage_v"][-1] - 0.30) < 0.01

    # Tight temperature domain guard triggers domain_guard (never misclassified as physical)
    events = default_events(t_max_k=263.5)
    r_guard = solve_macro(
        "huo2019",
        t_end_s=100.0,
        overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15},
        events=events,
    )
    assert r_guard.termination.classification == "domain_guard"
    assert r_guard.termination.event_name == "domain_guard_temp_high"


def test_spatial_grid_convergence_bounded_error() -> None:
    """Interface-graded CL/MPL mesh converges to <1% of fine uniform mesh."""
    levels = run_grid_convergence_study(t_end_s=20.0)
    by_label = {lv.label: lv for lv in levels}
    coarse = by_label["coarse_uniform"]
    med = by_label["medium_uniform"]
    fine = by_label["fine_uniform"]
    graded = by_label["medium_graded"]

    err_coarse = abs(coarse.v_final_v - fine.v_final_v) / fine.v_final_v
    err_med = abs(med.v_final_v - fine.v_final_v) / fine.v_final_v
    err_graded = abs(graded.v_final_v - fine.v_final_v) / fine.v_final_v
    err_ice_graded = abs(graded.max_ccl_ice - fine.max_ccl_ice) / fine.max_ccl_ice
    err_liq_graded = abs(graded.peak_ccl_liquid - fine.peak_ccl_liquid) / fine.peak_ccl_liquid

    # Monotonic convergence with mesh refinement and interface grading
    assert err_graded < err_med < err_coarse
    # Convergence gate: <1% difference in voltage, max ice, and liquid saturation
    assert err_graded < 0.01
    assert err_ice_graded < 0.01
    assert err_liq_graded < 0.01
    assert fine.water_rel_residual < 1e-10
    assert fine.energy_rel_residual < 1e-10
