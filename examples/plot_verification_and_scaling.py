"""Generate Nature-style framework verification, REV scaling, and conservation summary (Fig. 09).

Panels (183 mm double-column 2x2):
- a: Macroscale spatial grid convergence (coarse, medium, graded, fine meshes).
- b: Microscale REV pore-count invariance and topology comparison
  (``agglomerate_backbone`` vs. ``random_knn``, 5 random seeds, mean +/- SD).
- c: Framework-wide conservation residuals (water, O2/species, charge, energy)
  across all single-scale and multiscale coupling modes.
- d: Computational wall-time scaling across PNM pore counts and online coupling modes.

Usage
-----
    .venv/bin/python examples/plot_verification_and_scaling.py
    .venv/bin/python examples/plot_verification_and_scaling.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from pemfrost.bridge import (
    OnlineCouplingConfig,
    homogenize_effective_properties,
    run_online_coupled_cold_start,
    to_macro_closures,
)
from pemfrost.macro import ConstantCurrent, LayerStack, SolverOptions, solve_macro
from pemfrost.micro import (
    DynamicPNMConfig,
    build_cl_mpl_composite,
    build_cl_standard,
    run_dynamic_pnm,
    run_mode_a_sweep,
)
from pemfrost.physics.constants import P_ATM
from pemfrost.physics.transport import d_o2_power_law_huo2019
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run numerical verification, REV scaling, and conservation audit (Fig. 09)."
    )
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "09_verification_and_scaling.png"
    out_csv = out_dir / "09_verification_and_scaling_metrics.csv"

    plt = _import_plt()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    # ------------------------------------------------------------------
    # Panel a: Macroscale spatial grid convergence study
    # ------------------------------------------------------------------
    print("1. Running macroscale spatial grid convergence study...")
    grid_configs = [
        ("Coarse uniform (2 CL)", 2, 2, 2, 1.0, NATURE_PALETTE["amber"], ":"),
        ("Medium uniform (3 CL)", 3, 2, 3, 1.0, NATURE_PALETTE["teal_open"], "--"),
        ("Medium graded (4 CL, r=2.5)", 4, 3, 4, 2.5, "#7C6CCF", "-."),
        ("Fine uniform (6 CL)", 6, 4, 6, 1.0, NATURE_PALETTE["blue_main"], "-"),
    ]
    grid_runs = []
    opts_grid = SolverOptions(dt_max_s=1.0)
    for lbl, n_cl, n_mpl, n_mem, ratio, col, ls in grid_configs:
        stack = LayerStack.default_mea(n_cl=n_cl, n_mpl=n_mpl, n_mem=n_mem, cl_grading_ratio=ratio)
        res = solve_macro(
            "tajiri2007_supercooled",
            t_end_s=20.0,
            overrides={"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 6.0},
            stack=stack,
            protocol=ConstantCurrent(1000.0),
            solver_options=opts_grid,
        )
        grid_runs.append((lbl, stack.n_cells, res, col, ls))

    # ------------------------------------------------------------------
    # Panel b: Microscale REV invariance & topology comparison (5 seeds)
    # ------------------------------------------------------------------
    print("2. Running microscale REV pore-count invariance (5 seeds x 4 sizes x 2 topologies)...")
    n_pores_list = [250, 500, 1000, 2000]
    seeds = [11, 22, 33, 44, 55]
    rev_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for topo in ("agglomerate_backbone", "random_knn"):
        means = []
        stds = []
        for n_p in n_pores_list:
            vals = []
            for sd in seeds:
                net = build_cl_standard(n_pores=n_p, seed=sd, bimodal_topology=topo)
                d0 = (
                    run_mode_a_sweep(
                        net, sat_levels=(0.0,), compute_in_plane=False, save_snapshots=False
                    )
                    .points[0]
                    .relative_diffusivity_z
                )
                vals.append(d0)
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals, ddof=1)))
        rev_stats[topo] = (np.asarray(means), np.asarray(stds))

    # ------------------------------------------------------------------
    # Panel c: Framework-wide conservation residuals across all 5 modes
    # ------------------------------------------------------------------
    print("3. Auditing conservation residuals across all 5 simulation modes...")
    net_c = build_cl_mpl_composite(
        n_pores_cl=400, n_pores_mpl=600, mpl_thickness_m=30.0e-6, seed=42
    )
    r_macro = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=30.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        solver_options=opts_grid,
    )
    sw_off = run_mode_a_sweep(
        net_c,
        sat_levels=(0.0, 0.15, 0.35, 0.55, 0.75),
        temperature_k=253.15,
        pressure_pa=P_ATM,
        ice_growth_rule="throat_plugging",
        conductance_model="bosanquet_restricted",
        tpb_model="volume_saturation",
        tpb_kwargs={"beta_ice": 1.0, "beta_liquid": 0.0},
        use_gibbs_thomson=True,
        compute_in_plane=False,
        save_snapshots=False,
        d_mol_o2_fn=lambda t_k, p_pa: float(d_o2_power_law_huo2019(t_k, p_pa)),
    )
    bundle_off = to_macro_closures(
        homogenize_effective_properties(sw_off, saturation_basis="cl"),
        diffusivity_mode="relative_to_dry",
    )
    r_offline = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=30.0,
        overrides={"macro.lambda_init": 2.9},
        cathode_cl_mpl_closures=bundle_off.closures,
        protocol=ConstantCurrent(1000.0),
        solver_options=opts_grid,
    )
    r_exp = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net_c,
        t_end_s=30.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event", dt_step_s=1.0, relax_alpha=0.5, ice_trigger_tol=0.005
        ),
        solver_options=opts_grid,
    )
    r_pic = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net_c,
        t_end_s=30.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight", dt_step_s=1.0, relax_alpha=0.5, picard_max_iter=8
        ),
        solver_options=opts_grid,
    )
    r_dyn = run_dynamic_pnm(
        net_c,
        DynamicPNMConfig(
            t_end_s=15.0,
            dt_s=0.5,
            temperature_k=258.15,
            lambda_init=5.5,
            orr_rate_const_m_per_s=1.5e-5,
            k_li_freeze_per_s=1.2,
        ),
    )

    floor_log = 1e-16
    cons_modes = [
        "Uncoupled\nmacro",
        "Offline\nbridge",
        "Online\nexplicit",
        "Online\nPicard",
        "Dynamic\nPNM",
    ]
    cons_water = [
        max(r_macro.budget.water_rel_residual, floor_log),
        max(r_offline.budget.water_rel_residual, floor_log),
        max(r_exp.macro_result.budget.water_rel_residual, floor_log),
        max(r_pic.macro_result.budget.water_rel_residual, floor_log),
        max(r_dyn.budget.water_rel_residual, floor_log),
    ]
    cons_o2 = [
        max(r_macro.budget.species_rel_residuals["o2"], floor_log),
        max(r_offline.budget.species_rel_residuals["o2"], floor_log),
        max(r_exp.macro_result.budget.species_rel_residuals["o2"], floor_log),
        max(r_pic.macro_result.budget.species_rel_residuals["o2"], floor_log),
        max(r_dyn.budget.max_o2_flux_rel_residual, floor_log),
    ]
    cons_energy = [
        max(r_macro.budget.energy_rel_residual, floor_log),
        max(r_offline.budget.energy_rel_residual, floor_log),
        max(r_exp.macro_result.budget.energy_rel_residual, floor_log),
        max(r_pic.macro_result.budget.energy_rel_residual, floor_log),
        np.nan,  # isothermal dynamic PNM
    ]
    cons_charge = [
        max(r_macro.budget.charge_rel_residual, floor_log),
        max(r_offline.budget.charge_rel_residual, floor_log),
        max(r_exp.macro_result.budget.charge_rel_residual, floor_log),
        max(r_pic.macro_result.budget.charge_rel_residual, floor_log),
        np.nan,
    ]

    # ------------------------------------------------------------------
    # Panel d: Computational wall-time scaling vs. pore count
    # ------------------------------------------------------------------
    print("4. Benchmarking PNM computational scaling (N = 500 to 6000 pores)...")
    scale_counts = [500, 1000, 2000, 4000, 6000]
    mode_a_times = []
    dyn_times = []
    for n_tot in scale_counts:
        n_cl = int(round(0.4 * n_tot))
        n_mpl = n_tot - n_cl
        net_s = build_cl_mpl_composite(n_pores_cl=n_cl, n_pores_mpl=n_mpl, seed=42)
        t0 = time.perf_counter()
        run_mode_a_sweep(
            net_s,
            sat_levels=(0.0, 0.25, 0.5),
            temperature_k=263.15,
            compute_in_plane=False,
            save_snapshots=False,
        )
        mode_a_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        run_dynamic_pnm(
            net_s,
            DynamicPNMConfig(
                t_end_s=5.0,
                dt_s=0.5,
                temperature_k=258.15,
                lambda_init=5.5,
                orr_rate_const_m_per_s=1.5e-5,
                compute_d_eff_every=5,
            ),
        )
        dyn_times.append(time.perf_counter() - t1)

    # Save CSV source data
    csv_rows: list[dict[str, object]] = []
    for lbl, n_cells, res, _, _ in grid_runs:
        csv_rows.append(
            {
                "section": "grid_convergence",
                "name": lbl,
                "param": n_cells,
                "val1": round(float(res.scalars["voltage_v"][-1]), 6),
                "val2": round(float(res.scalars["max_ccl_ice"][-1]), 5),
                "val3": res.budget.water_rel_residual,
            }
        )
    for topo in ("agglomerate_backbone", "random_knn"):
        m_arr, s_arr = rev_stats[topo]
        for n_p, mv, sv in zip(n_pores_list, m_arr, s_arr, strict=True):
            csv_rows.append(
                {
                    "section": f"rev_{topo}",
                    "name": f"N={n_p}",
                    "param": n_p,
                    "val1": round(float(mv), 6),
                    "val2": round(float(sv), 6),
                    "val3": len(seeds),
                }
            )
    for n_tot, ta, td in zip(scale_counts, mode_a_times, dyn_times, strict=True):
        csv_rows.append(
            {
                "section": "scaling",
                "name": f"N={n_tot}",
                "param": n_tot,
                "val1": round(float(ta), 4),
                "val2": round(float(td), 4),
                "val3": 0.0,
            }
        )
    # Panel c conservation residuals and the panel d cost of the two 30 s coupled runs
    for mode_name, result in (
        ("uncoupled_macro", r_macro),
        ("offline_bridge", r_offline),
        ("online_explicit", r_exp.macro_result),
        ("online_picard", r_pic.macro_result),
    ):
        budgets = [
            ("water", result.budget.water_rel_residual),
            ("energy", result.budget.energy_rel_residual),
            ("charge", result.budget.charge_rel_residual),
        ]
        budgets += [
            (f"{species}_species", residual)
            for species, residual in sorted(result.budget.species_rel_residuals.items())
        ]
        for budget_name, residual in budgets:
            csv_rows.append(
                {
                    "section": "conservation",
                    "name": f"{mode_name}:{budget_name}",
                    "param": 0,
                    "val1": float(residual),
                    "val2": 0.0,
                    "val3": 0.0,
                }
            )
    for budget_name, residual in (
        ("water", r_dyn.budget.water_rel_residual),
        ("o2_species", r_dyn.budget.max_o2_flux_rel_residual),
    ):
        csv_rows.append(
            {
                "section": "conservation",
                "name": f"dynamic_pnm:{budget_name}",
                "param": 0,
                "val1": float(residual),
                "val2": 0.0,
                "val3": 0.0,
            }
        )
    for mode_name, coupled in (("online_explicit", r_exp), ("online_picard", r_pic)):
        csv_rows.append(
            {
                "section": "coupled_30s",
                "name": mode_name,
                "param": coupled.n_micro_updates,
                "val1": coupled.wall_time_s,
                "val2": 0.0,
                "val3": 0.0,
            }
        )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["section", "name", "param", "val1", "val2", "val3"])
        writer.writeheader()
        writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # Assemble Nature double-column 2x2 figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(NATURE_DOUBLE_COL_IN, 126.0 / 25.4),
        gridspec_kw={"hspace": 0.36, "wspace": 0.25},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel a: Grid convergence
    v_fine_end = float(grid_runs[-1][2].scalars["voltage_v"][-1])
    for lbl, n_cells, res, col, ls in grid_runs:
        dv_mv = abs(float(res.scalars["voltage_v"][-1]) - v_fine_end) * 1e3
        tag = f"{lbl} ({n_cells} cells)" if dv_mv == 0.0 else f"{lbl} (ΔV={dv_mv:.2f} mV)"
        ax_a.plot(res.times_s, res.scalars["voltage_v"], color=col, linestyle=ls, lw=1.4, label=tag)
    ax_a.set_xlim(0.0, 20.0)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Cell voltage (V)")
    ax_a.set_title("Macroscale spatial mesh convergence", fontsize=7.3, loc="left", pad=4.0)
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_a.legend(loc="lower left", fontsize=5.4, frameon=False, handlelength=1.8, labelspacing=0.26)

    # Panel b: REV scaling & topology comparison
    ax_b.axhspan(
        0.01, 0.05, color="#E4EFF8", alpha=0.7, zorder=0, label="Assumed CL range (0.01–0.05)"
    )
    x_pos = np.asarray(n_pores_list, dtype=float)
    m_agg, s_agg = rev_stats["agglomerate_backbone"]
    m_rnd, s_rnd = rev_stats["random_knn"]
    ax_b.errorbar(
        x_pos,
        m_agg,
        yerr=s_agg,
        fmt="-o",
        color=NATURE_PALETTE["blue_main"],
        lw=1.5,
        ms=4.0,
        capsize=2.2,
        elinewidth=0.9,
        label="Agglomerate backbone (default, n = 5)",
    )
    ax_b.errorbar(
        x_pos,
        m_rnd,
        yerr=s_rnd,
        fmt="--s",
        color=NATURE_PALETTE["vermilion"],
        lw=1.3,
        ms=3.6,
        capsize=2.2,
        elinewidth=0.9,
        label="Random k-NN bimodal (n = 5)",
    )
    from matplotlib.ticker import NullFormatter

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xticks(n_pores_list)
    ax_b.set_xticklabels([str(n) for n in n_pores_list])
    ax_b.xaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylim(5e-4, 0.25)
    ax_b.set_xlabel("Number of CL pores (N)")
    ax_b.set_ylabel(r"Dry $D_{\mathrm{eff},z} / D_{\mathrm{mol}}$")
    ax_b.set_title("Microscale REV invariance (mean ± SD)", fontsize=7.3, loc="left", pad=4.0)
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="upper right", fontsize=5.3, frameon=False, handlelength=1.8, labelspacing=0.22)

    # Panel c: Conservation residuals grouped bar chart
    x_c = np.arange(len(cons_modes))
    bw = 0.19
    bar_specs = [
        (-1.5 * bw, cons_water, "Water", NATURE_PALETTE["blue_main"]),
        (-0.5 * bw, cons_o2, r"$\mathrm{O_2}$ species", NATURE_PALETTE["teal_open"]),
        (0.5 * bw, cons_energy, "Energy", NATURE_PALETTE["amber"]),
        (1.5 * bw, cons_charge, "Charge", "#7C6CCF"),
    ]
    for offset, vals, lbl, col in bar_specs:
        arr = np.asarray(vals, dtype=float)
        ok = np.isfinite(arr)
        ax_c.bar(
            x_c[ok] + offset, arr[ok], width=bw, color=col, edgecolor="none", label=lbl, zorder=3
        )
    ax_c.axhline(1e-8, color=NATURE_PALETTE["vermilion"], linestyle="--", lw=0.9, zorder=4)
    ax_c.text(
        -0.40,
        2.2e-8,
        r"Audit limit ($10^{-8}$)",
        fontsize=5.6,
        color=NATURE_PALETTE["vermilion"],
        ha="left",
        va="bottom",
    )
    ax_c.set_yscale("log")
    ax_c.set_ylim(1e-16, 1e-6)
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cons_modes, fontsize=5.8)
    ax_c.set_ylabel("Relative conservation residual")
    ax_c.set_title(
        "Global conservation budgets across all modes", fontsize=7.3, loc="left", pad=4.0
    )
    ax_c.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)
    ax_c.legend(
        loc="upper right",
        ncol=2,
        fontsize=5.5,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.2,
    )

    # Panel d: Computational scaling
    ax_d.plot(
        scale_counts,
        mode_a_times,
        "-o",
        color=NATURE_PALETTE["blue_main"],
        lw=1.5,
        ms=4.0,
        label="Mode A sweep (3 sat. levels)",
    )
    ax_d.plot(
        scale_counts,
        dyn_times,
        "--s",
        color=NATURE_PALETTE["teal_open"],
        lw=1.4,
        ms=3.6,
        label="Dynamic PNM (10 steps, 5 s)",
    )
    ax_d.axhline(
        r_exp.wall_time_s,
        color=NATURE_PALETTE["amber"],
        linestyle="-.",
        lw=1.0,
        label=f"Online explicit 30 s ({r_exp.wall_time_s:.1f} s, 1k pores)",
    )
    ax_d.axhline(
        r_pic.wall_time_s,
        color="#7C6CCF",
        linestyle=":",
        lw=1.2,
        label=f"Online Picard 30 s ({r_pic.wall_time_s:.1f} s, 1k pores)",
    )
    ax_d.set_xlabel("Total CL + MPL pore count (N)")
    ax_d.set_ylabel("Wall-clock time (s)")
    ax_d.set_title("Computational cost scaling", fontsize=7.3, loc="left", pad=4.0)
    ax_d.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_d.legend(loc="upper left", fontsize=5.4, frameon=False, handlelength=1.8, labelspacing=0.25)

    for ax, lbl in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d"), strict=True):
        ax.text(
            -0.14,
            1.04,
            lbl,
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="black",
        )

    fig.subplots_adjust(left=0.095, right=0.985, top=0.93, bottom=0.10)
    fig.savefig(out_png, dpi=300)
    if args.pdf:
        fig.savefig(out_png.with_suffix(".pdf"))
    if args.svg:
        fig.savefig(out_png.with_suffix(".svg"))
    plt.close(fig)
    print(f"Saved: {out_png}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
