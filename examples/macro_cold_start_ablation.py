"""Runnable example: Huo (2019) / Tajiri (2007) macro ablation and grid convergence study."""

from __future__ import annotations

from pemfrost.benchmarks import run_grid_convergence_study, run_macro_ablation_suite
from pemfrost.diagnostics import format_budget_table, lint_model
from pemfrost.macro import MacroModel, solve_macro


def main() -> None:
    print("1. Pre-integration smoothness & conservation lint:")
    for preset_name in (
        "standard",
        "standard_literal",
        "huo2019",
        "huo2019_literal",
        "tajiri2007_supercooled",
    ):
        rep = lint_model(MacroModel(preset_name))
        print(
            f"   {preset_name:24s} -> ok={rep.ok}, is_smooth={rep.is_smooth}, "
            f"warnings={len(rep.warnings)}, errors={len(rep.errors)}"
        )

    print("\n2. Single cold-start run (tajiri2007_supercooled, -20 C, lam0=6, I=1000 A/m^2):")
    res = solve_macro(
        "tajiri2007_supercooled",
        t_end_s=120.0,
        overrides={"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 6.0},
    )
    print(
        f"   Termination : {res.termination.status} ({res.termination.classification}) at t={res.termination.time_s:.2f} s"
    )
    print(
        f"   Voltage     : {res.scalars['voltage_v'][0]:.4f} -> {res.scalars['voltage_v'][-1]:.4f} V"
    )
    print(f"   Wall time   : {res.wall_time_s:.3f} s ({len(res.times_s)} saved steps)")
    print(format_budget_table(res.budget))

    print("\n3. Controlled 7-case mechanism ablation suite:")
    for case in run_macro_ablation_suite():
        print(
            f"   {case.case_name:26s} | {case.termination_status:20s} | "
            f"t={case.stop_time_s:6.2f}s | V:{case.v_initial_v:.3f}->{case.v_final_v:.3f} | "
            f"ice={case.max_ccl_ice:.3f} | w={case.water_rel_residual:.1e} e={case.energy_rel_residual:.1e}"
        )

    print("\n4. Spatial grid convergence study (t=20 s):")
    for lv in run_grid_convergence_study():
        print(
            f"   {lv.label:16s} | N={lv.n_cells:2d} (n_cl={lv.n_cl}, r={lv.cl_grading_ratio}) | "
            f"V={lv.v_final_v:.5f} | ice={lv.max_ccl_ice:.5f} | {lv.wall_time_s:.2f}s"
        )


if __name__ == "__main__":
    main()
