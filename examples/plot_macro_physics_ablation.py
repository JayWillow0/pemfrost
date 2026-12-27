"""Generate Nature-style macroscale multiphysics mechanism ablation figure (Fig. 11).

Panels (183 mm double-column 2x2):
- a: Supercooled nucleation closures (equilibrium smooth gate vs. 5 K / 10 K
  supercooling triggers) showing transient liquid water rise-and-freeze dynamics.
- b: Gas-phase transport and product-water phase partitioning (Darcy pressure vs.
  isobaric Fick; membrane vs. direct-liquid product water).
- c: Thermal coupling self-heating vs. isothermal approximation across -10 C and -20 C.
- d: Horizontal summary of shutdown time and peak supercooled liquid saturation across
  the 7-case controlled ablation suite.

Usage
-----
    .venv/bin/python examples/plot_macro_physics_ablation.py
    .venv/bin/python examples/plot_macro_physics_ablation.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pemfrost.benchmarks import run_macro_ablation_suite
from pemfrost.macro import ConstantCurrent, SolverOptions, solve_macro
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _result_row(case_name: str, result) -> dict[str, object]:
    """One metrics row of a macroscale run: termination, final state, budgets and temperature."""
    temp_c = result.scalars["mean_temp_k"] - 273.15
    return {
        "case_name": case_name,
        "status": result.termination.status,
        "stop_time_s": round(float(result.termination.time_s), 3),
        "v_final_v": round(float(result.scalars["voltage_v"][-1]), 4),
        "max_ccl_ice": round(float(np.max(result.scalars["max_ccl_ice"])), 4),
        "peak_ccl_liquid": round(float(np.max(result.scalars["max_ccl_liquid"])), 4),
        "water_rel_residual": result.budget.water_rel_residual,
        "max_species_rel_residual": max(result.budget.species_rel_residuals.values()),
        "energy_rel_residual": result.budget.energy_rel_residual,
        "charge_rel_residual": result.budget.charge_rel_residual,
        "mean_temp_end_c": round(float(temp_c[-1]), 3),
        "mean_temp_max_c": round(float(temp_c.max()), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run macroscale multiphysics mechanism ablation and plot Fig. 11."
    )
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "11_macro_physics_ablation.png"
    out_csv = out_dir / "11_macro_physics_ablation_metrics.csv"

    plt = _import_plt()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    opts = SolverOptions(dt_max_s=0.5)
    protocol = ConstantCurrent(1000.0)

    # ------------------------------------------------------------------
    # Panel a: Single-factor nucleation & supercooled water kinetics (-10 C, lam0=6.5)
    # All three curves share the identical Murphy-Koop dual p_sat closures so only
    # the nucleation closure varies across curves.
    # ------------------------------------------------------------------
    print("1. Running nucleation & supercooling ablation (-10 degC, unified Murphy-Koop p_sat)...")
    base_a = {
        "macro.t_init": 263.15,
        "macro.t_ambient": 263.15,
        "macro.lambda_init": 6.5,
        "thermo.p_sat_liquid": "murphy_koop_liquid",
        "thermo.p_sat_ice": "murphy_koop_ice",
    }
    nuc_specs = [
        (
            "Equilibrium gate (0.05 K)",
            {"phase.nucleation_model": "smooth_gate"},
            NATURE_PALETTE["blue_main"],
            "-",
        ),
        (
            "Supercooling trigger (5 K)",
            {
                "phase.nucleation_model": "supercooling_trigger",
                "phase.nucleation.supercooling_threshold_k": 5.0,
            },
            NATURE_PALETTE["teal_open"],
            "--",
        ),
        (
            "Supercooling trigger (12 K)",
            {
                "phase.nucleation_model": "supercooling_trigger",
                "phase.nucleation.supercooling_threshold_k": 12.0,
            },
            NATURE_PALETTE["amber"],
            "-.",
        ),
    ]
    nuc_runs = []
    for lbl, ov, col, ls in nuc_specs:
        r = solve_macro(
            "standard",
            t_end_s=50.0,
            overrides={**base_a, **ov},
            protocol=protocol,
            solver_options=opts,
        )
        nuc_runs.append((lbl, col, ls, r))

    # ------------------------------------------------------------------
    # Panel b: Darcy gas venting & product-water phase split (-20 C)
    # ------------------------------------------------------------------
    print("2. Running Darcy gas transport & product-water partitioning study...")
    base_b = {"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 4.0}
    trans_specs = [
        (
            "Isobaric Fick (ionomer product)",
            {"macro.gas_transport": "isobaric_fick"},
            NATURE_PALETTE["blue_main"],
            "-",
        ),
        (
            "Darcy pressure (ionomer product)",
            {"macro.gas_transport": "darcy_pressure"},
            NATURE_PALETTE["teal_open"],
            "--",
        ),
        (
            "Darcy + direct liquid product",
            {
                "macro.gas_transport": "darcy_pressure",
                "electrochem.product_water_weights": (0.0, 1.0, 0.0),
            },
            NATURE_PALETTE["vermilion"],
            "-.",
        ),
        (
            "Darcy + vapor product",
            {
                "macro.gas_transport": "darcy_pressure",
                "electrochem.product_water_weights": (0.0, 0.0, 1.0),
            },
            NATURE_PALETTE["amber"],
            ":",
        ),
    ]
    trans_runs = []
    for lbl, ov, col, ls in trans_specs:
        r = solve_macro(
            "huo2019",
            t_end_s=90.0,
            overrides={**base_b, **ov},
            protocol=protocol,
            solver_options=opts,
        )
        trans_runs.append((lbl, col, ls, r))

    # ------------------------------------------------------------------
    # Panel c: Thermal self-heating vs. isothermal mode
    # ------------------------------------------------------------------
    print("3. Running thermal coupling self-heating vs. isothermal study...")
    therm_specs = [
        (
            r"$-10\ ^\circ$C coupled (0.20 A cm$^{-2}$)",
            263.15,
            2000.0,
            "coupled",
            NATURE_PALETTE["vermilion"],
            "-",
        ),
        (
            r"$-10\ ^\circ$C isothermal (0.20 A cm$^{-2}$)",
            263.15,
            2000.0,
            "isothermal",
            NATURE_PALETTE["vermilion"],
            ":",
        ),
        (
            r"$-20\ ^\circ$C coupled (0.10 A cm$^{-2}$)",
            253.15,
            1000.0,
            "coupled",
            NATURE_PALETTE["blue_main"],
            "-",
        ),
        (
            r"$-20\ ^\circ$C isothermal (0.10 A cm$^{-2}$)",
            253.15,
            1000.0,
            "isothermal",
            NATURE_PALETTE["blue_main"],
            ":",
        ),
    ]
    therm_runs = []
    for lbl, tk, i_a, mode, col, ls in therm_specs:
        r = solve_macro(
            "tajiri2007_minus20c_calibrated",
            t_end_s=100.0,
            overrides={
                "macro.t_init": tk,
                "macro.t_ambient": tk,
                "macro.lambda_init": 2.9,
                "macro.thermal_mode": mode,
            },
            protocol=ConstantCurrent(i_a),
            solver_options=opts,
        )
        therm_runs.append((lbl, col, ls, r))

    # ------------------------------------------------------------------
    # Panel d: Full 7-case controlled ablation suite
    # ------------------------------------------------------------------
    print("4. Running 7-case controlled macroscale ablation suite...")
    ablation = run_macro_ablation_suite(
        t_init_k=253.15,
        lambda_init=6.0,
        current_density_a_per_m2=1000.0,
        t_end_s=80.0,
        solver_options=opts,
    )

    # Panels a, b and c: one row per run, so that every plotted curve has source data
    panel_tags = (
        (
            "a",
            ("equilibrium_gate_0.05K", "supercooling_trigger_5K", "supercooling_trigger_12K"),
            nuc_runs,
        ),
        (
            "b",
            (
                "isobaric_fick_ionomer_product",
                "darcy_ionomer_product",
                "darcy_direct_liquid_product",
                "darcy_vapor_product",
            ),
            trans_runs,
        ),
        (
            "c",
            (
                "T-10C_0.20Acm-2_coupled",
                "T-10C_0.20Acm-2_isothermal",
                "T-20C_0.10Acm-2_coupled",
                "T-20C_0.10Acm-2_isothermal",
            ),
            therm_runs,
        ),
    )
    panel_rows: list[dict[str, object]] = []
    for panel, tags, runs in panel_tags:
        panel_rows += [
            _result_row(f"{panel}_{tag}", run[3]) for tag, run in zip(tags, runs, strict=True)
        ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(panel_rows[0]))
        writer.writeheader()
        for a in ablation:
            writer.writerow(
                {
                    "case_name": a.case_name,
                    "status": a.termination_status,
                    "stop_time_s": round(a.stop_time_s, 3),
                    "v_final_v": round(a.v_final_v, 4),
                    "max_ccl_ice": round(a.max_ccl_ice, 4),
                    "peak_ccl_liquid": round(a.peak_ccl_liquid, 4),
                    "water_rel_residual": a.water_rel_residual,
                    "max_species_rel_residual": a.max_species_rel_residual,
                    "energy_rel_residual": a.energy_rel_residual,
                    "charge_rel_residual": a.charge_rel_residual,
                    "mean_temp_end_c": "",
                    "mean_temp_max_c": "",
                }
            )
        writer.writerows(panel_rows)

    # ------------------------------------------------------------------
    # Render 2x2 Nature double-column figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(NATURE_DOUBLE_COL_IN, 128.0 / 25.4),
        gridspec_kw={"hspace": 0.36, "wspace": 0.38},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel a: Ice (solid/dashed) + supercooled liquid (thin/marker)
    for lbl, col, ls, r in nuc_runs:
        ax_a.plot(
            r.times_s,
            r.scalars["max_ccl_ice"],
            color=col,
            linestyle=ls,
            lw=1.55,
            label=f"{lbl} — ice",
        )
        ax_a.plot(
            r.times_s,
            r.scalars["max_ccl_liquid"],
            color=col,
            linestyle=":",
            lw=1.1,
            alpha=0.85,
            label=f"{lbl} — liquid",
        )
    ax_a.set_xlim(0.0, 50.0)
    ax_a.set_ylim(0.0, 1.05)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Max CCL saturation")
    ax_a.set_title(
        r"Nucleation & supercooled water ($-10\ ^\circ$C)", fontsize=7.2, loc="left", pad=4.0
    )
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_a.legend(loc="upper left", fontsize=5.1, frameon=False, handlelength=1.6, labelspacing=0.22)

    # Panel b: Darcy & product water split
    for lbl, col, ls, r in trans_runs:
        ax_b.plot(
            r.times_s,
            r.scalars["max_ccl_ice"],
            color=col,
            linestyle=ls,
            lw=1.45,
            label=f"{lbl} ({r.termination.time_s:.1f} s)",
        )
    ax_b.axhline(0.98, color=NATURE_PALETTE["neutral_mid"], linestyle=":", lw=0.7)
    ax_b.set_xlim(0.0, 88.0)
    ax_b.set_ylim(0.0, 1.06)
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Max CCL ice saturation")
    ax_b.set_title(
        r"Gas transport & product-water phase ($-20\ ^\circ$C)", fontsize=7.2, loc="left", pad=4.0
    )
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="lower right", fontsize=5.2, frameon=False, handlelength=1.7, labelspacing=0.25)

    # Panel c: Thermal coupling self-heating
    for lbl, col, ls, r in therm_runs:
        t_cl_c = r.scalars["mean_temp_k"] - 273.15
        ax_c.plot(r.times_s, t_cl_c, color=col, linestyle=ls, lw=1.5, label=lbl)
    ax_c.axhline(0.0, color=NATURE_PALETTE["neutral_dark"], linestyle="--", lw=0.8)
    ax_c.text(
        98.0,
        0.4,
        "Freezing point (0 °C)",
        fontsize=5.5,
        color=NATURE_PALETTE["neutral_dark"],
        ha="right",
        va="bottom",
    )
    ax_c.set_xlim(0.0, 100.0)
    ax_c.set_ylim(-22.0, 3.5)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Mean MEA temperature (°C)")
    ax_c.set_title(
        "Self-heating thermal coupling vs. isothermal", fontsize=7.2, loc="left", pad=4.0
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_c.legend(
        loc="center left",
        bbox_to_anchor=(0.04, 0.34),
        fontsize=5.2,
        frameon=False,
        handlelength=1.7,
        labelspacing=0.25,
    )

    # Panel d: 7-case ablation summary horizontal bar chart
    short_names = [
        "Baseline (Fick)",
        "+ Darcy pressure",
        "+ Robin vapor BC",
        "+ Percolation ECSA",
        r"+ Dual $p_{\mathrm{sat}}$ & SC",
        r"+ Low-T ORR / $R_c$",
        "Full supercooled",
    ]
    y_pos = np.arange(len(ablation))[::-1]
    stop_vals = [a.stop_time_s for a in ablation]
    bar_cols = [
        NATURE_PALETTE["neutral_mid"],
        NATURE_PALETTE["blue_secondary"],
        NATURE_PALETTE["teal_open"],
        "#7C6CCF",
        NATURE_PALETTE["amber"],
        NATURE_PALETTE["vermilion"],
        NATURE_PALETTE["blue_main"],
    ]
    bars = ax_d.barh(y_pos, stop_vals, height=0.62, color=bar_cols, edgecolor="none", zorder=3)
    for bar, a in zip(bars, ablation, strict=True):
        ax_d.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{a.stop_time_s:.1f} s",
            va="center",
            ha="left",
            fontsize=5.6,
            color=NATURE_PALETTE["charcoal"],
        )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(short_names, fontsize=5.8)
    ax_d.set_xlim(0.0, max(stop_vals) * 1.22)
    ax_d.set_xlabel(r"Runtime to cutoff (s)  ($-20\ ^\circ$C, $\lambda_0 = 6.0$)")
    ax_d.set_title("Controlled 7-case mechanism ablation", fontsize=7.2, loc="left", pad=4.0)
    ax_d.grid(True, axis="x", linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)

    for ax, lbl in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d"), strict=True):
        ax.text(
            -0.15 if lbl in ("a", "c") else -0.22 if lbl == "d" else -0.14,
            1.04,
            lbl,
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="black",
        )

    fig.subplots_adjust(left=0.095, right=0.98, top=0.93, bottom=0.095)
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
