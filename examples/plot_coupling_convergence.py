"""Generate Nature-style online coupling convergence and Pareto cost figure (Fig. 12).

Quantifies the numerical advantages of in-time-step Picard tight coupling over
explicit event-triggered operator splitting:
- a: Coupling time-step convergence (dt = 0.5, 1.0, 2.0, 4.0 s vs. dt = 0.25 s
  Picard reference): voltage L2 error [mV] vs. dt.
- b: Late-stage voltage trajectories across dt = 0.5 and 4.0 s showing explicit
  operator-splitting lag vs. Picard step-size stability.
- c: Cost-accuracy Pareto trade-off across event trigger tolerances and relaxation
  factors (PNM call count & wall-clock time vs. voltage error).
- d: Per-step Picard iteration count and global PNM diffusivity decay along the
  cold-start trajectory.

Usage
-----
    .venv/bin/python examples/plot_coupling_convergence.py
    .venv/bin/python examples/plot_coupling_convergence.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pemfrost.bridge import OnlineCouplingConfig, run_online_coupled_cold_start
from pemfrost.macro import ConstantCurrent, SolverOptions
from pemfrost.micro import build_cl_mpl_composite
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _voltage_rmse_mv(
    t_test: np.ndarray,
    v_test: np.ndarray,
    t_ref: np.ndarray,
    v_ref: np.ndarray,
) -> float:
    t_end = min(float(t_test[-1]), float(t_ref[-1]))
    grid = np.linspace(0.0, t_end, 160)
    vt = np.interp(grid, t_test, v_test)
    vr = np.interp(grid, t_ref, v_ref)
    return float(np.sqrt(np.mean((vt - vr) ** 2)) * 1e3)


def _voltage_integral_rmse_mv(
    t_test: np.ndarray,
    v_test: np.ndarray,
    t_ref: np.ndarray,
    v_ref: np.ndarray,
) -> float:
    """Exact L2 integral RMSE [mV] between two piecewise-linear voltage traces over their overlap."""
    t_end = min(float(t_test[-1]), float(t_ref[-1]))
    if t_end <= 0.0:
        return 0.0
    union = np.unique(
        np.concatenate([t_test[t_test <= t_end], t_ref[t_ref <= t_end], [0.0, t_end]])
    )
    vt = np.interp(union, t_test, v_test)
    vr = np.interp(union, t_ref, v_ref)
    diff = (vt - vr) * 1.0e3
    h = np.diff(union)
    a = diff[:-1]
    b = diff[1:]
    mse = float(np.sum(h * (a * a + a * b + b * b) / 3.0)) / t_end
    return float(np.sqrt(max(mse, 0.0)))


def _first_time_below(time_s: np.ndarray, values: np.ndarray, threshold: float) -> float:
    """First output time at which ``values`` falls below ``threshold``; ``nan`` if never."""
    t = np.asarray(time_s, dtype=float)
    below = np.flatnonzero(np.asarray(values, dtype=float) < threshold)
    return float(t[int(below[0])]) if below.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run online coupling time-step convergence and Pareto benchmark (Fig. 12)."
    )
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "12_coupling_convergence.png"
    out_csv = out_dir / "12_coupling_convergence_metrics.csv"

    plt = _import_plt()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    preset = "tajiri2007_minus20c_calibrated"
    net = build_cl_mpl_composite(n_pores_cl=320, n_pores_mpl=480, mpl_thickness_m=30.0e-6, seed=42)
    overrides = {"macro.lambda_init": 2.9}
    protocol = ConstantCurrent(1000.0)
    opts = SolverOptions(dt_max_s=1.0)

    # 1. Fine Picard reference solution (dt = 0.25 s)
    print("1. Computing fine Picard tight reference (dt = 0.25 s)...")
    res_ref = run_online_coupled_cold_start(
        preset,
        net,
        t_end_s=95.0,
        overrides=overrides,
        protocol=protocol,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=0.25,
            relax_alpha=0.5,
            picard_max_iter=8,
            picard_tol=5e-4,
            zero_ice_calibration_mode="relative_to_dry",
            solve_reactive_o2_diagnostic=False,
        ),
        solver_options=opts,
    )
    t_ref = res_ref.macro_result.times_s
    v_ref = res_ref.macro_result.scalars["voltage_v"]

    # 2. Time-step convergence sweep: damped explicit (alpha=0.5), unrelaxed explicit (alpha=1.0), Picard
    print("2. Running time-step convergence sweep (dt = 0.5, 1.0, 2.0, 4.0 s)...")
    dt_vals = [0.5, 1.0, 2.0, 4.0]
    exp_runs = {}
    exp_unrel_runs = {}
    pic_runs = {}
    exp_err = []
    exp_unrel_err = []
    pic_err = []
    csv_rows: list[dict[str, object]] = []

    for dt_s in dt_vals:
        r_e = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=95.0,
            overrides=overrides,
            protocol=protocol,
            coupling_config=OnlineCouplingConfig(
                coupling_mode="explicit_event",
                dt_step_s=dt_s,
                relax_alpha=0.5,
                ice_trigger_tol=0.005,
                zero_ice_calibration_mode="relative_to_dry",
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        r_eu = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=95.0,
            overrides=overrides,
            protocol=protocol,
            coupling_config=OnlineCouplingConfig(
                coupling_mode="explicit_event",
                dt_step_s=dt_s,
                relax_alpha=1.0,
                ice_trigger_tol=0.005,
                zero_ice_calibration_mode="relative_to_dry",
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        r_p = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=95.0,
            overrides=overrides,
            protocol=protocol,
            coupling_config=OnlineCouplingConfig(
                coupling_mode="picard_tight",
                dt_step_s=dt_s,
                relax_alpha=0.5,
                picard_max_iter=8,
                picard_tol=1e-3,
                zero_ice_calibration_mode="relative_to_dry",
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        e_e = _voltage_rmse_mv(
            r_e.macro_result.times_s, r_e.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        e_e_int = _voltage_integral_rmse_mv(
            r_e.macro_result.times_s, r_e.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        e_eu = _voltage_rmse_mv(
            r_eu.macro_result.times_s, r_eu.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        e_eu_int = _voltage_integral_rmse_mv(
            r_eu.macro_result.times_s, r_eu.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        e_p = _voltage_rmse_mv(
            r_p.macro_result.times_s, r_p.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        e_p_int = _voltage_integral_rmse_mv(
            r_p.macro_result.times_s, r_p.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        exp_runs[dt_s] = r_e
        exp_unrel_runs[dt_s] = r_eu
        pic_runs[dt_s] = r_p
        exp_err.append(e_e)
        exp_unrel_err.append(e_eu)
        pic_err.append(e_p)
        for mode_lbl, r_cur, err_s, err_i in (
            ("explicit_event_alpha05", r_e, e_e, e_e_int),
            ("explicit_event_alpha10", r_eu, e_eu, e_eu_int),
            ("picard_tight", r_p, e_p, e_p_int),
        ):
            dts_actual = np.diff(r_cur.macro_result.times_s)
            n_nominal = int(np.sum(np.abs(dts_actual - dt_s) <= 1e-6))
            csv_rows.append(
                {
                    "study": "dt_convergence",
                    "mode": mode_lbl,
                    "param": dt_s,
                    "rmse_mv": round(err_s, 4),
                    "integral_rmse_mv": round(err_i, 4),
                    "stop_s": round(float(r_cur.macro_result.termination.time_s), 3),
                    "pnm_calls": r_cur.n_micro_updates,
                    "failed_refinements": r_cur.n_failed_refinements,
                    "failed_refinement_updates": r_cur.n_failed_refinement_updates,
                    "wall_s": round(r_cur.wall_time_s, 3),
                    "backoffs": r_cur.n_step_backoffs,
                    "picard_backoffs": r_cur.n_picard_backoffs,
                    "n_steps": int(dts_actual.size),
                    "n_nominal_dt_steps": n_nominal,
                }
            )

    # 3. Pareto sweep across trigger tolerance (explicit) & Picard step sizes
    print("3. Sweeping Pareto accuracy-cost trade-off...")
    pareto_exp = []
    for tol in (0.005, 0.015, 0.040, 0.080):
        r = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=95.0,
            overrides=overrides,
            protocol=protocol,
            coupling_config=OnlineCouplingConfig(
                coupling_mode="explicit_event",
                dt_step_s=1.0,
                relax_alpha=0.5,
                ice_trigger_tol=tol,
                zero_ice_calibration_mode="relative_to_dry",
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        err = _voltage_rmse_mv(
            r.macro_result.times_s, r.macro_result.scalars["voltage_v"], t_ref, v_ref
        )
        pareto_exp.append((f"tol={tol:g}", r.n_micro_updates, r.wall_time_s, err))
        csv_rows.append(
            {
                "study": "pareto_explicit",
                "mode": "explicit_event",
                "param": tol,
                "rmse_mv": round(err, 4),
                "stop_s": round(float(r.macro_result.termination.time_s), 3),
                "pnm_calls": r.n_micro_updates,
                "failed_refinements": r.n_failed_refinements,
                "failed_refinement_updates": r.n_failed_refinement_updates,
                "wall_s": round(r.wall_time_s, 3),
                "backoffs": r.n_step_backoffs,
                "picard_backoffs": r.n_picard_backoffs,
            }
        )

    pareto_pic = [
        (f"Δt={dt_s:g}s", pic_runs[dt_s].n_micro_updates, pic_runs[dt_s].wall_time_s, err)
        for dt_s, err in zip(dt_vals, pic_err, strict=True)
    ]

    # Fine reference run and per-step Picard effort behind panel d
    csv_rows.append(
        {
            "study": "reference",
            "mode": "picard_tight",
            "param": 0.25,
            "rmse_mv": 0.0,
            "stop_s": round(float(res_ref.macro_result.termination.time_s), 3),
            "pnm_calls": res_ref.n_micro_updates,
            "failed_refinements": res_ref.n_failed_refinements,
            "failed_refinement_updates": res_ref.n_failed_refinement_updates,
            "wall_s": round(res_ref.wall_time_s, 3),
            "backoffs": res_ref.n_step_backoffs,
            "picard_backoffs": res_ref.n_picard_backoffs,
        }
    )
    for param, coupled in ((0.25, res_ref), (1.0, pic_runs[1.0])):
        iters = np.asarray(coupled.picard_iters_per_step, dtype=int)[1:]
        t_run = np.asarray(coupled.macro_result.times_s, dtype=float)[1:]
        d_all = np.asarray(coupled.micro_d_global_history, dtype=float)
        d_norm = d_all[1:] / d_all[0] if d_all[0] > 0.0 else np.full(d_all.size - 1, np.nan)
        effort = [
            ("picard_max_iters", float(np.max(iters))),
            ("picard_mean_iters", float(np.mean(iters))),
            ("picard_backoffs", float(coupled.n_picard_backoffs)),
        ]
        for k in range(int(np.max(iters)) + 1):
            with_k = iters == k
            effort.append((f"steps_with_{k}_iters", float(np.sum(with_k))))
            if np.any(with_k):
                effort.append((f"first_time_with_{k}_iters", float(np.min(t_run[with_k]))))
                effort.append((f"last_time_with_{k}_iters", float(np.max(t_run[with_k]))))
                effort.append((f"d_norm_min_with_{k}_iters", float(np.min(d_norm[with_k]))))
                effort.append((f"d_norm_max_with_{k}_iters", float(np.max(d_norm[with_k]))))
        effort += [
            (f"first_time_below_{thr:g}", _first_time_below(t_run, d_norm, thr))
            for thr in (0.9, 0.5, 0.2, 0.1)
        ]
        for metric, value in effort:
            csv_rows.append(
                {
                    "study": "picard_effort",
                    "mode": "picard_tight",
                    "param": param,
                    "metric": metric,
                    "value": value,
                }
            )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "study",
                "mode",
                "param",
                "rmse_mv",
                "integral_rmse_mv",
                "stop_s",
                "pnm_calls",
                "failed_refinements",
                "failed_refinement_updates",
                "wall_s",
                "backoffs",
                "picard_backoffs",
                "n_steps",
                "n_nominal_dt_steps",
                "metric",
                "value",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # Render 2x2 Nature double-column figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(NATURE_DOUBLE_COL_IN, 126.0 / 25.4),
        gridspec_kw={"hspace": 0.36, "wspace": 0.26},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel a: dt convergence
    ax_a.plot(
        dt_vals,
        exp_err,
        "--s",
        color=NATURE_PALETTE["vermilion"],
        lw=1.3,
        ms=3.8,
        label=r"Online explicit ($\alpha = 0.5$)",
    )
    ax_a.plot(
        dt_vals,
        exp_unrel_err,
        ":^",
        color=NATURE_PALETTE["amber"],
        lw=1.35,
        ms=4.0,
        label=r"Online explicit ($\alpha = 1.0$, unrelaxed)",
    )
    ax_a.plot(
        dt_vals,
        pic_err,
        "-o",
        color=NATURE_PALETTE["blue_main"],
        lw=1.6,
        ms=4.2,
        label="Online Picard tight (in-step)",
    )
    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(dt_vals)
    ax_a.set_xticklabels([f"{d:g}" for d in dt_vals])
    ax_a.set_ylim(0.0, max(max(exp_err), max(pic_err)) * 1.32)
    ax_a.set_xlabel("Coupling time step Δt (s)")
    ax_a.set_ylabel("Voltage RMSE vs. fine ref. (mV)")
    ax_a.set_title("Time-step convergence (ref: Δt = 0.25 s)", fontsize=7.2, loc="left", pad=4.0)
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_a.legend(loc="upper left", fontsize=5.5, frameon=False, handlelength=1.8)

    # Panel b: Zoomed late-stage voltage comparison
    ax_b.plot(
        t_ref,
        v_ref,
        color=NATURE_PALETTE["charcoal"],
        lw=1.2,
        linestyle=":",
        label="Ref (Picard Δt=0.25 s)",
    )
    ax_b.plot(
        pic_runs[4.0].macro_result.times_s,
        pic_runs[4.0].macro_result.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        lw=1.55,
        linestyle="-",
        label="Picard tight (Δt = 4.0 s)",
    )
    ax_b.plot(
        exp_runs[0.5].macro_result.times_s,
        exp_runs[0.5].macro_result.scalars["voltage_v"],
        color=NATURE_PALETTE["teal_open"],
        lw=1.25,
        linestyle="--",
        label="Explicit event (α = 0.5, Δt = 0.5 s)",
    )
    ax_b.plot(
        exp_runs[4.0].macro_result.times_s,
        exp_runs[4.0].macro_result.scalars["voltage_v"],
        color=NATURE_PALETTE["vermilion"],
        lw=1.35,
        linestyle="-.",
        label="Explicit event (α = 0.5, Δt = 4.0 s)",
    )
    ax_b.set_xlim(55.0, 91.0)
    ax_b.set_ylim(0.610, 0.674)
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Cell voltage (V)")
    ax_b.set_title("Late-stage voltage lag near ice blockage", fontsize=7.2, loc="left", pad=4.0)
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="lower left", fontsize=5.3, frameon=False, handlelength=1.8, labelspacing=0.25)

    # Panel c: Cost-accuracy Pareto trade-off
    ax_c.plot(
        [p[1] for p in pareto_exp],
        [p[3] for p in pareto_exp],
        "--s",
        color=NATURE_PALETTE["vermilion"],
        lw=1.3,
        ms=3.8,
        label=r"Explicit ($\alpha=0.5$, trigger sweep)",
    )
    ax_c.plot(
        [exp_unrel_runs[d].n_micro_updates for d in dt_vals],
        exp_unrel_err,
        ":^",
        color=NATURE_PALETTE["amber"],
        lw=1.3,
        ms=3.8,
        label=r"Explicit ($\alpha=1.0$, $\Delta t$ sweep)",
    )
    ax_c.plot(
        [p[1] for p in pareto_pic],
        [p[3] for p in pareto_pic],
        "-o",
        color=NATURE_PALETTE["blue_main"],
        lw=1.55,
        ms=4.2,
        label=r"Picard tight ($\Delta t$ sweep)",
    )
    exp_offsets = [(5, -9), (4, 6), (5, 5), (5, 3)]
    for (tag, calls, _, err), off in zip(pareto_exp, exp_offsets, strict=True):
        ax_c.annotate(
            tag,
            (calls, err),
            textcoords="offset points",
            xytext=off,
            ha="left",
            fontsize=5.2,
            color=NATURE_PALETTE["vermilion"],
        )
    # dt_vals order: [0.5, 1.0, 2.0, 4.0] -> exact calls ~ [405, 249, 135, 176]
    pic_offsets = [(-2, 7), (0, 7), (0, 12), (14, 7)]
    for (tag, calls, _, err), off in zip(pareto_pic, pic_offsets, strict=True):
        ax_c.annotate(
            tag,
            (calls, err),
            textcoords="offset points",
            xytext=off,
            ha="center",
            fontsize=5.2,
            color=NATURE_PALETTE["blue_main"],
        )
    ax_c.set_xlabel("Total microscale PNM evaluations")
    ax_c.set_ylabel("Voltage RMSE vs. fine ref. (mV)")
    ax_c.set_title("Accuracy vs. PNM evaluation cost", fontsize=7.2, loc="left", pad=4.0)
    ax_c.set_ylim(
        bottom=0.0, top=max([p[3] for p in pareto_exp] + [p[3] for p in pareto_pic]) * 1.25
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_c.legend(loc="upper right", fontsize=5.4, frameon=False, handlelength=1.8)

    # Panel d: Per-step Picard iteration count along dt=1.0 s run
    rp1 = pic_runs[1.0]
    t_steps = rp1.macro_result.times_s[1:]
    iters = rp1.picard_iters_per_step[1:]
    d_glob_norm = rp1.micro_d_global_history[1:] / max(float(rp1.micro_d_global_history[0]), 1e-12)
    ax_d.bar(
        t_steps,
        iters,
        width=0.75,
        color=NATURE_PALETTE["blue_pale"],
        edgecolor=NATURE_PALETTE["blue_secondary"],
        linewidth=0.4,
        label="Picard iterations / step",
        zorder=2,
    )
    ax_d.set_xlim(0.0, 91.0)
    ax_d.set_ylim(0.0, max(int(np.max(iters)) + 3, 9))
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("Picard iterations per step", color=NATURE_PALETTE["blue_main"])
    ax_d.tick_params(axis="y", colors=NATURE_PALETTE["blue_main"])
    ax_d.set_title(
        "Per-step Picard effort vs. percolation decay", fontsize=7.2, loc="left", pad=4.0
    )
    ax_d.grid(True, axis="y", linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_linewidth(0.7)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.plot(
        t_steps,
        d_glob_norm,
        color=NATURE_PALETTE["vermilion"],
        lw=1.4,
        label=r"Global $D_{\mathrm{eff}} / D_{\mathrm{dry}}$",
        zorder=4,
    )
    ax_d2.set_ylim(0.0, 1.28)
    ax_d2.set_ylabel(
        r"Normalized $D_{\mathrm{eff}} / D_{\mathrm{dry}}$", color=NATURE_PALETTE["vermilion"]
    )
    ax_d2.tick_params(axis="y", colors=NATURE_PALETTE["vermilion"])

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.3, frameon=False, handlelength=1.6)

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

    fig.subplots_adjust(left=0.095, right=0.92, top=0.93, bottom=0.095)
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
