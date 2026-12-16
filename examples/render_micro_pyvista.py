"""Render Nature-style pure-tube PyVista PNG plates and mechanistic curves for CL+MPL cold start.

Usage
-----
    .venv/bin/python examples/render_micro_pyvista.py
    .venv/bin/python examples/render_micro_pyvista.py --n-cl 1200 --n-mpl 1800 --out runs/viz
    .venv/bin/python examples/render_micro_pyvista.py --pdf --svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pemfrost.micro import build_cl_mpl_composite, export_vtp, run_mode_a_sweep
from pemfrost.viz import (
    plot_mode_a_summary_png,
    render_3d_tube_network_png,
    render_ye2019_figure_png,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Nature-style pure-tube PyVista PNG figures for pemfrost.micro."
    )
    parser.add_argument(
        "--n-cl", type=int, default=1200, help="Number of CL pores (default: 1200)."
    )
    parser.add_argument(
        "--n-mpl", type=int, default=1800, help="Number of MPL pores (default: 1800)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--out", type=str, default="runs/viz", help="Output directory for PNG/VTP files."
    )
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building CL ({args.n_cl} pores) + MPL ({args.n_mpl} pores) composite network...")
    net = build_cl_mpl_composite(n_pores_cl=args.n_cl, n_pores_mpl=args.n_mpl, seed=args.seed)

    print("Running quasi-static invasion + 8.7% freezing expansion + O2/Pt sweep...")
    sat_levels = (0.0, 0.08, 0.16, 0.24, 0.35, 0.50, 0.65)
    sweep = run_mode_a_sweep(
        net,
        sat_levels=sat_levels,
        temperature_k=263.15,
        compute_in_plane=True,
        save_snapshots=True,
    )
    print(f"Sweep complete in {sweep.wall_time_s:.2f}s.")

    p1 = render_ye2019_figure_png(
        sweep,
        out_dir / "01_cl_mpl_cross_section_evolution.png",
        sat_levels=(0.0, 0.08, 0.24, 0.50),
        y_slice_frac=(0.35, 0.65),
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved: {p1}")

    p2 = render_3d_tube_network_png(
        sweep,
        out_dir / "02_cl_mpl_3d_tubes.png",
        sat_target=0.16,
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved: {p2}")

    p3 = plot_mode_a_summary_png(
        sweep,
        out_dir / "03_mode_a_mechanistic_curves.png",
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved: {p3}")

    frz, tr = sweep.snapshots[0.16]
    vtp = export_vtp(net, out_dir / "cl_mpl_s016.vtp", freezing=frz, transport=tr)
    print(f"Saved: {vtp}")


if __name__ == "__main__":
    main()
