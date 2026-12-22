"""Plot Nature-style macroscale comparison against Tajiri (2007) Fig. 9 & Huo (2019) Figs. 4a/5a.

Combines both initial membrane hydration states (lambda_0 = 3.4 and 2.9 at -20 degC,
0.1 A cm^-2) into a single double-column 2x2 publication figure comparing calibrated
and direct-prediction presets, percolation ECSA cutoff, and cathode vapor boundary
conditions (dead-end, Robin mass transfer, and Dirichlet RH = 0%).

Usage
-----
    .venv/bin/python examples/plot_macro_tajiri_comparison.py
    .venv/bin/python examples/plot_macro_tajiri_comparison.py --out runs/viz --pdf --svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pemfrost.viz import (
    default_huo_tajiri_cases,
    plot_macro_huo_tajiri_comparison,
    run_macro_huo_tajiri_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run macroscale cold-start parameter variants at -20 degC (lambda_0 = 3.4 & 2.9) "
            "and plot a combined Nature-style comparison against Tajiri (2007) & Huo (2019)."
        )
    )
    parser.add_argument(
        "--t-end", type=float, default=120.0, help="Maximum integration time in seconds."
    )
    parser.add_argument(
        "--out", type=str, default="runs/viz", help="Output directory for figure and metrics CSV."
    )
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "06_macro_huo_tajiri_comparison.png"

    cases = default_huo_tajiri_cases()
    print("Running 1D macroscale cold-start comparison cases (-20 degC, 1000 A/m^2)...")
    runs, metrics = run_macro_huo_tajiri_cases(cases, t_end_s=args.t_end)

    print(
        f"{'lam0':>5s} | {'Case':<34s} | {'t_stop':>6s} | {'V_pk':>5s} | {'V_end':>5s} | "
        f"{'s_i':>5s} | {'RMSE_Huo':>8s} | {'w_res':>7s} | {'e_res':>7s}"
    )
    print("-" * 104)
    for row in metrics:
        print(
            f"{row['lambda_init']:5.1f} | {row['label']:<34s} | {row['stop_time_s']:6.1f} | "
            f"{row['v_peak_v']:5.3f} | {row['v_end_v']:5.3f} | {row['max_ccl_ice_end']:5.3f} | "
            f"{row['rmse_vs_huo_mv']:6.1f}mV | {row['water_rel_residual']:7.1e} | "
            f"{row['energy_rel_residual']:7.1e}"
        )

    saved = plot_macro_huo_tajiri_comparison(
        out_png,
        cases=cases,
        runs=runs,
        metrics_rows=metrics,
        t_end_s=args.t_end,
        save_csv=True,
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"\nSaved figure: {saved}")
    print(f"Saved metrics: {saved.with_name(f'{saved.stem}_metrics.csv')}")


if __name__ == "__main__":
    main()
