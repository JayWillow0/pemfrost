"""Render Nature-style transient dynamic PNM figures for sub-zero CL+MPL cold start.

Usage
-----
    .venv/bin/python examples/render_micro_dynamic.py
    .venv/bin/python examples/render_micro_dynamic.py --temp-c -15 --n-cl 1200 --n-mpl 1800
    .venv/bin/python examples/render_micro_dynamic.py --pdf --svg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    export_vtp,
    run_dynamic_pnm,
)
from pemfrost.viz import plot_dynamic_summary_png, render_dynamic_evolution_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run transient dynamic CL+MPL pore-network cold start and render Nature-style PNG figures."
    )
    parser.add_argument(
        "--n-cl", type=int, default=1200, help="Number of CL pores (default: 1200)."
    )
    parser.add_argument(
        "--n-mpl", type=int, default=1800, help="Number of MPL pores (default: 1800)."
    )
    parser.add_argument(
        "--temp-c", type=float, default=-15.0, help="Isothermal start temperature in degC."
    )
    parser.add_argument(
        "--beta-ice",
        type=float,
        default=1.5,
        help="Power-law ice coverage exponent beta_ice in (1 - s_i)^beta_ice (default: 1.5).",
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

    cfg = DynamicPNMConfig(
        t_end_s=60.0,
        dt_s=0.5,
        temperature_k=273.15 + args.temp_c,
        lambda_init=5.5,
        reaction_mode="kinetics",
        orr_rate_const_m_per_s=1.2e-5,
        k_li_freeze_per_s=1.2,
        tpb_model="volume_saturation",
        tpb_beta_ice=args.beta_ice,
        snapshot_times_s=(0.0, 3.5, 14.0, 35.0),
        compute_d_eff_every=1,
    )
    print(f"Running transient dynamic PNM at T = {args.temp_c:.1f} degC...")
    res = run_dynamic_pnm(net, cfg)
    print(
        f"Done in {res.wall_time_s:.2f} s | status={res.termination.status} "
        f"({res.termination.classification}) at t={res.termination.time_s:.2f} s"
    )
    print(
        f"Budgets: water_rel_res={res.budget.water_rel_residual:.2e}, "
        f"max_o2_res={res.budget.max_o2_flux_rel_residual:.2e}, "
        f"max_exp_res={res.budget.max_expansion_mass_rel_residual:.2e}"
    )

    p1 = render_dynamic_evolution_png(
        res,
        out_dir / "04_dynamic_cl_mpl_evolution.png",
        y_slice_frac=(0.35, 0.65),
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved: {p1}")

    p2 = plot_dynamic_summary_png(
        res,
        out_dir / "05_dynamic_mechanistic_curves.png",
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved: {p2}")

    # Export final snapshot to ParaView VTP
    t_last = sorted(res.snapshots.keys())[-1]
    snap_last = res.snapshots[t_last]
    vtp = export_vtp(
        net,
        out_dir / "cl_mpl_dynamic_final.vtp",
        freezing=snap_last.freezing,
        transport=snap_last.transport,
    )
    print(f"Saved: {vtp}")


if __name__ == "__main__":
    main()
