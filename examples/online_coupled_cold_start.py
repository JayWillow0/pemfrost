"""Run and plot online two-way micro-macro cold-start coupling vs. uncoupled and offline bridge.

Compares four multiscale coupling levels on the -20 degC, 0.1 A cm^-2, lambda_0 = 2.9
cold-start benchmark (Tajiri et al. 2007 Fig. 9 / Huo et al. 2019 Fig. 5a):

1. Uncoupled 1D macroscale model (Bruggeman diffusivity + Eq. 6 ECSA).
2. Offline one-way bridge (Mode A homogenization -> smooth C1 PCHIP closures).
3. Online event-triggered explicit operator splitting with under-relaxation.
4. Online in-time-step Picard tight coupling (fixed-point convergence per step).

Usage
-----
    .venv/bin/python examples/online_coupled_cold_start.py
    .venv/bin/python examples/online_coupled_cold_start.py --n-cl 600 --n-mpl 900 --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pemfrost.bridge import (
    OnlineCouplingConfig,
    homogenize_effective_properties,
    run_online_coupled_cold_start,
    to_macro_closures,
)
from pemfrost.diagnostics import audit_conservation
from pemfrost.macro import ConstantCurrent, SolverOptions, solve_macro
from pemfrost.micro import build_cl_mpl_composite, export_vtp, run_mode_a_sweep
from pemfrost.viz import plot_online_coupling_comparison, render_dynamic_evolution_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run online two-way micro-macro cold-start coupling and render a Nature-style "
            "comparison figure against uncoupled and offline-bridged macro models."
        )
    )
    parser.add_argument("--n-cl", type=int, default=800, help="CL pores (default: 800).")
    parser.add_argument("--n-mpl", type=int, default=1200, help="MPL pores (default: 1200).")
    parser.add_argument("--seed", type=int, default=42, help="Micro network RNG seed.")
    parser.add_argument("--lambda-init", type=float, default=2.9, help="Initial membrane lambda.")
    parser.add_argument("--t-end", type=float, default=100.0, help="Max integration time [s].")
    parser.add_argument("--dt", type=float, default=1.0, help="Coupling macro step [s].")
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "07_online_coupled_comparison.png"

    preset = "tajiri2007_minus20c_calibrated"
    overrides = {"macro.lambda_init": args.lambda_init}
    protocol = ConstantCurrent(1000.0)
    opts = SolverOptions(dt_max_s=1.0)

    print(f"1. Building CL ({args.n_cl} pores) + MPL ({args.n_mpl} pores) composite network...")
    net = build_cl_mpl_composite(n_pores_cl=args.n_cl, n_pores_mpl=args.n_mpl, seed=args.seed)

    print("2. Running uncoupled 1D macroscale baseline...")
    res_unc = solve_macro(
        preset, t_end_s=args.t_end, overrides=overrides, protocol=protocol, solver_options=opts
    )
    audit_conservation(res_unc, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    print("3. Building offline one-way bridge table and running bridged macroscale model...")
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8),
        temperature_k=253.15,
        compute_in_plane=False,
        save_snapshots=False,
    )
    table = homogenize_effective_properties(sweep, saturation_basis="cl")
    # Match closure parity with online coupling (O2 diffusivity + ECSA only;
    # avoid applying full-slab CL+MPL capillary breakthrough curves per-cell).
    bundle = to_macro_closures(table, diffusivity_mode="relative_to_dry", include_capillary=False)
    res_off = solve_macro(
        preset,
        t_end_s=args.t_end,
        overrides={**overrides, **bundle.closures},
        protocol=protocol,
        solver_options=opts,
    )
    audit_conservation(res_off, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    print("4. Running online two-way explicit event-triggered coupling...")
    res_exp = run_online_coupled_cold_start(
        preset,
        net,
        t_end_s=args.t_end,
        overrides=overrides,
        protocol=protocol,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            dt_step_s=args.dt,
            relax_alpha=0.5,
            ice_trigger_tol=0.005,
            zero_ice_calibration_mode="relative_to_dry",
        ),
        solver_options=opts,
    )
    audit_conservation(
        res_exp.macro_result, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    print("5. Running online two-way in-time-step Picard tight coupling...")
    res_pic = run_online_coupled_cold_start(
        preset,
        net,
        t_end_s=args.t_end,
        overrides=overrides,
        protocol=protocol,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=args.dt,
            relax_alpha=0.5,
            picard_max_iter=8,
            picard_tol=1e-3,
            zero_ice_calibration_mode="relative_to_dry",
            snapshot_times_s=(0.0, 60.0, 75.0, args.t_end),
        ),
        solver_options=opts,
    )
    audit_conservation(
        res_pic.macro_result, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    rows = [
        (
            "Uncoupled macro (Bruggeman)",
            res_unc,
            0,
            0,
            res_unc.wall_time_s,
        ),
        (
            "Offline 1-way bridge (PCHIP)",
            res_off,
            0,
            0,
            res_off.wall_time_s,
        ),
        (
            "Online explicit event-triggered",
            res_exp.macro_result,
            res_exp.n_micro_updates,
            res_exp.n_picard_iters_total,
            res_exp.wall_time_s,
        ),
        (
            "Online in-step Picard tight",
            res_pic.macro_result,
            res_pic.n_micro_updates,
            res_pic.n_picard_iters_total,
            res_pic.wall_time_s,
        ),
    ]

    print(
        f"\n{'Strategy':<32s} | {'t_stop':>6s} | {'Status':<20s} | {'V_pk':>5s} | "
        f"{'V_end':>5s} | {'PNM':>4s} | {'Wall':>5s} | {'w_res':>7s} | {'e_res':>7s}"
    )
    print("-" * 112)
    csv_rows: list[dict[str, object]] = []
    for name, m, n_pnm, n_pic, wt in rows:
        b = m.budget
        v_pk = float(m.scalars["voltage_v"].max())
        v_end = float(m.scalars["voltage_v"][-1])
        print(
            f"{name:<32s} | {m.termination.time_s:6.1f} | {m.termination.status:<20s} | "
            f"{v_pk:5.3f} | {v_end:5.3f} | {n_pnm:4d} | {wt:4.1f}s | "
            f"{b.water_rel_residual:7.1e} | {b.energy_rel_residual:7.1e}"
        )
        csv_rows.append(
            {
                "strategy": name,
                "stop_time_s": round(float(m.termination.time_s), 3),
                "status": m.termination.status,
                "v_peak_v": round(v_pk, 4),
                "v_end_v": round(v_end, 4),
                "max_ccl_ice_end": round(float(m.scalars["max_ccl_ice"][-1]), 4),
                "n_micro_updates": n_pnm,
                "n_picard_iters": n_pic,
                "wall_time_s": round(float(wt), 3),
                "water_rel_residual": float(b.water_rel_residual),
                "energy_rel_residual": float(b.energy_rel_residual),
            }
        )

    csv_path = out_png.with_name(f"{out_png.stem}_metrics.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    saved = plot_online_coupling_comparison(
        out_png,
        uncoupled_result=res_unc,
        offline_bridge_result=res_off,
        explicit_coupled=res_exp,
        picard_coupled=res_pic,
        lambda_init=args.lambda_init,
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"\nSaved figure: {saved}")
    print(f"Saved metrics: {csv_path}")

    out_micro_png = out_dir / "08_online_coupled_micro_evolution.png"
    print("6. Rendering 3D cylindrical-tube microscale cloud-map evolution (08)...")
    saved_micro = render_dynamic_evolution_png(
        res_pic,  # type: ignore[arg-type]
        out_micro_png,
        y_slice_frac=(0.35, 0.65),
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved micro cloud-map figure: {saved_micro}")

    t_last = sorted(res_pic.snapshots.keys())[-1]
    snap_last = res_pic.snapshots[t_last]
    vtp_path = export_vtp(
        res_pic.network,
        out_dir / "cl_mpl_online_coupled_final.vtp",
        freezing=snap_last.freezing,
        transport=snap_last.transport,
    )
    print(f"Saved final coupled 3D VTP: {vtp_path}")


if __name__ == "__main__":
    main()
