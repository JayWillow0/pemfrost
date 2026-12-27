"""Nature-style publication figures for 1D macroscale PEMFC cold-start validation.

Compares macroscale parameter and closure variants against digitized
Tajiri et al. (2007) Fig. 9 experimental trajectories and Huo, Jiao & Park (2019)
Figs. 4a and 5a model trajectories (-20 degC, 0.1 A cm^-2, lambda_0 = 3.4 and 2.9).

Visual conventions follow Nature-family publication standards:
- Sans-serif typography (Arial / Helvetica / DejaVu Sans), editable SVG/PDF text
  (``svg.fonttype = 'none'``, ``pdf.fonttype = 42``), physical double-column width
  (183 mm = 7.20 in), rendered glyph floor >= 5 pt, lowercase bold panel labels
  (``a``, ``b``, ``c``, ``d``), frameless shared legend, and open top/right spines.
- Colorblind-safe, grayscale-readable palette combining distinct hues and linestyles.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pemfrost.benchmarks.huo2019_tajiri2007 import (
    HUO2019_FIG4A_LAM34_MODEL,
    HUO2019_FIG5A_LAM29_MODEL,
    TAJIRI2007_FIG9_LAM29_EXP,
    TAJIRI2007_FIG9_LAM34_EXP,
    DigitizedReferenceCurve,
)
from pemfrost.core.manifest import SimulationResult
from pemfrost.macro.protocols import ConstantCurrent
from pemfrost.macro.solver import SolverOptions, solve_macro
from pemfrost.viz.micro_pyvista import (
    NATURE_DOUBLE_COL_IN,
    NATURE_PALETTE,
    _import_matplotlib,
    apply_nature_style,
)


@dataclass(frozen=True)
class MacroComparisonCase:
    """One macroscale preset + closure override variant for benchmark comparison."""

    case_id: str
    label: str
    preset_name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    color: str = "#0F4D92"
    linestyle: str = "-"
    linewidth: float = 1.4
    zorder: int = 4


def default_huo_tajiri_cases() -> tuple[MacroComparisonCase, ...]:
    """Return the five orthogonal macroscale parameter/closure variants for Fig. 4 & 5."""
    return (
        MacroComparisonCase(
            case_id="calibrated_dead_end",
            label="Calibrated (-20 °C, dead-end BC)",
            preset_name="tajiri2007_minus20c_calibrated",
            overrides={},
            color=NATURE_PALETTE["blue_main"],
            linestyle="-",
            linewidth=1.7,
            zorder=6,
        ),
        MacroComparisonCase(
            case_id="calibrated_percolation_ecsa",
            label="Calibrated + percolation ECSA cutoff",
            preset_name="tajiri2007_minus20c_calibrated",
            overrides={"electrochem.ecsa_availability": "percolation_cutoff"},
            color=NATURE_PALETTE["teal_open"],
            linestyle="-",
            linewidth=1.5,
            zorder=5,
        ),
        MacroComparisonCase(
            case_id="huo2019_direct",
            label="Huo 2019 direct (uncalibrated ORR)",
            preset_name="huo2019",
            overrides={},
            color="#7C6CCF",
            linestyle="--",
            linewidth=1.25,
            zorder=4,
        ),
        MacroComparisonCase(
            case_id="calibrated_robin_bc",
            label="Calibrated + Robin vapor BC",
            preset_name="tajiri2007_minus20c_calibrated",
            overrides={"macro.bc.cathode.vapor": "robin_mass_transfer"},
            color=NATURE_PALETTE["amber"],
            linestyle="-.",
            linewidth=1.25,
            zorder=4,
        ),
        MacroComparisonCase(
            case_id="calibrated_dirichlet_rh0",
            label="Calibrated + Dirichlet RH = 0%",
            preset_name="tajiri2007_minus20c_calibrated",
            overrides={"macro.bc.cathode.vapor": "dirichlet_reservoir"},
            color=NATURE_PALETTE["vermilion"],
            linestyle=":",
            linewidth=1.4,
            zorder=4,
        ),
    )


def _compute_voltage_metrics(
    sim: SimulationResult,
    ref: DigitizedReferenceCurve,
) -> tuple[float, float, int]:
    """Return (mean_bias_v, rmse_v, n_overlap) against a digitized reference curve."""
    t_sim = sim.times_s
    v_sim = sim.scalars["voltage_v"]
    t_ref = np.asarray(ref.times_s, dtype=float)
    v_ref = np.asarray(ref.voltages_v, dtype=float)
    if np.any(np.diff(t_sim) <= 0.0):
        raise ValueError("Simulation time grid must be strictly increasing for interpolation.")
    valid = (t_ref >= t_sim[0]) & (t_ref <= t_sim[-1])
    if not np.any(valid):
        return float("nan"), float("nan"), 0
    v_interp = np.interp(t_ref[valid], t_sim, v_sim)
    diff = v_interp - v_ref[valid]
    return float(np.mean(diff)), float(np.sqrt(np.mean(diff**2))), int(np.sum(valid))


def run_macro_huo_tajiri_cases(
    cases: tuple[MacroComparisonCase, ...] | None = None,
    *,
    t_end_s: float = 120.0,
    solver_options: SolverOptions | None = None,
) -> tuple[dict[float, dict[str, SimulationResult]], list[dict[str, Any]]]:
    """Execute all macroscale comparison cases for lambda_0 = 3.4 (Fig. 4) and 2.9 (Fig. 5)."""
    active_cases = cases if cases is not None else default_huo_tajiri_cases()
    opts = solver_options if solver_options is not None else SolverOptions(dt_max_s=1.0)
    protocol = ConstantCurrent(1000.0)

    ref_map: dict[float, tuple[DigitizedReferenceCurve, DigitizedReferenceCurve]] = {
        3.4: (TAJIRI2007_FIG9_LAM34_EXP, HUO2019_FIG4A_LAM34_MODEL),
        2.9: (TAJIRI2007_FIG9_LAM29_EXP, HUO2019_FIG5A_LAM29_MODEL),
    }

    runs: dict[float, dict[str, SimulationResult]] = {3.4: {}, 2.9: {}}
    metrics_rows: list[dict[str, Any]] = []

    for lam0 in (3.4, 2.9):
        exp_ref, huo_ref = ref_map[lam0]
        for case in active_cases:
            merged = {
                "macro.t_init": 253.15,
                "macro.t_ambient": 253.15,
                "macro.lambda_init": lam0,
                **case.overrides,
            }
            sim = solve_macro(
                case.preset_name,
                t_end_s=t_end_s,
                overrides=merged,
                protocol=protocol,
                solver_options=opts,
            )
            runs[lam0][case.case_id] = sim
            bias_huo, rmse_huo, n_huo = _compute_voltage_metrics(sim, huo_ref)
            bias_exp, rmse_exp, n_exp = _compute_voltage_metrics(sim, exp_ref)
            metrics_rows.append(
                {
                    "lambda_init": lam0,
                    "case_id": case.case_id,
                    "label": case.label,
                    "preset": case.preset_name,
                    "status": sim.termination.status,
                    "stop_time_s": round(float(sim.termination.time_s), 3),
                    "v_init_v": round(float(sim.scalars["voltage_v"][0]), 4),
                    "v_peak_v": round(float(np.max(sim.scalars["voltage_v"])), 4),
                    "v_end_v": round(float(sim.scalars["voltage_v"][-1]), 4),
                    "max_ccl_ice_end": round(float(sim.scalars["max_ccl_ice"][-1]), 4),
                    "bias_vs_huo_mv": round(bias_huo * 1e3, 2),
                    "rmse_vs_huo_mv": round(rmse_huo * 1e3, 2),
                    "n_overlap_huo": n_huo,
                    "bias_vs_tajiri_mv": round(bias_exp * 1e3, 2),
                    "rmse_vs_tajiri_mv": round(rmse_exp * 1e3, 2),
                    "n_overlap_tajiri": n_exp,
                    "water_rel_residual": float(sim.budget.water_rel_residual),
                    "energy_rel_residual": float(sim.budget.energy_rel_residual),
                }
            )

    return runs, metrics_rows


def plot_macro_huo_tajiri_comparison(
    out_path: str | Path,
    *,
    cases: tuple[MacroComparisonCase, ...] | None = None,
    runs: dict[float, dict[str, SimulationResult]] | None = None,
    metrics_rows: list[dict[str, Any]] | None = None,
    t_end_s: float = 120.0,
    solver_options: SolverOptions | None = None,
    save_csv: bool = True,
    save_pdf: bool = False,
    save_svg: bool = False,
    dpi: int = 300,
) -> Path:
    """Render Nature double-column 2x2 comparison figure for Huo Figs. 4 & 5 / Tajiri Fig. 9.

    Layout (183 mm wide):
    - Column 1 (``a``, ``c``): ``lambda_0 = 3.4`` (Tajiri 30 s dry purge / Huo Fig. 4a).
    - Column 2 (``b``, ``d``): ``lambda_0 = 2.9`` (Tajiri 60 s dry purge / Huo Fig. 5a).
    - Top row (``a``, ``b``): Cell voltage vs. time against digitized Tajiri (2007)
      experimental checkpoints and Huo (2019) model curves.
    - Bottom row (``c``, ``d``): Maximum cathode catalyst-layer ice saturation vs. time,
      linking pore blockage and boundary-condition vapor retention to shutdown timing.
    """
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    active_cases = cases if cases is not None else default_huo_tajiri_cases()
    if runs is None:
        runs, metrics_rows = run_macro_huo_tajiri_cases(
            active_cases, t_end_s=t_end_s, solver_options=solver_options
        )

    out_png = Path(out_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    if save_csv and metrics_rows:
        csv_path = out_png.with_name(f"{out_png.stem}_metrics.csv")
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metrics_rows)

    fig_w = NATURE_DOUBLE_COL_IN  # 183 mm = 7.20 in
    fig_h = 120.0 / 25.4  # 120 mm = 4.72 in
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(fig_w, fig_h),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.24, "wspace": 0.14},
    )

    col_specs = [
        (
            0,
            3.4,
            "a",
            "c",
            r"$\lambda_0 = 3.4$  (30 s purge; Huo Fig. 4a / Tajiri Fig. 9)",
            TAJIRI2007_FIG9_LAM34_EXP,
            HUO2019_FIG4A_LAM34_MODEL,
        ),
        (
            1,
            2.9,
            "b",
            "d",
            r"$\lambda_0 = 2.9$  (60 s purge; Huo Fig. 5a / Tajiri Fig. 9)",
            TAJIRI2007_FIG9_LAM29_EXP,
            HUO2019_FIG5A_LAM29_MODEL,
        ),
    ]

    legend_handles: list[Any] = []
    legend_labels: list[str] = []

    for col_idx, lam0, lbl_v, lbl_i, col_title, exp_ref, huo_ref in col_specs:
        ax_v = axes[0, col_idx]
        ax_i = axes[1, col_idx]

        # 1. Digitized Tajiri et al. (2007) experimental checkpoints with reading uncertainty
        h_exp = ax_v.errorbar(
            exp_ref.times_s,
            exp_ref.voltages_v,
            yerr=exp_ref.voltage_uncertainty_v,
            fmt="o",
            color=NATURE_PALETTE["charcoal"],
            markerfacecolor=NATURE_PALETTE["charcoal"],
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=4.0,
            elinewidth=0.7,
            capsize=1.5,
            capthick=0.6,
            zorder=8,
            label="Tajiri et al. (2007) exp. (digitized, ±10 mV)",
        )

        # 2. Digitized Huo et al. (2019) reference model curve
        (h_huo,) = ax_v.plot(
            huo_ref.times_s,
            huo_ref.voltages_v,
            linestyle="--",
            linewidth=0.95,
            marker="s",
            markersize=3.2,
            color=NATURE_PALETTE["neutral_dark"],
            markerfacecolor="white",
            markeredgewidth=0.8,
            zorder=7,
            label="Huo et al. (2019) model (digitized)",
        )

        if col_idx == 0:
            legend_handles.extend([h_exp, h_huo])
            legend_labels.extend(
                [
                    "Tajiri et al. (2007) exp. (digitized, ±10 mV)",
                    "Huo et al. (2019) model (digitized)",
                ]
            )

        # 3. Macroscale simulation variants
        for case in active_cases:
            sim = runs[lam0][case.case_id]
            t_arr = sim.times_s
            v_arr = sim.scalars["voltage_v"]
            si_arr = sim.scalars["max_ccl_ice"]

            (line_v,) = ax_v.plot(
                t_arr,
                v_arr,
                color=case.color,
                linestyle=case.linestyle,
                linewidth=case.linewidth,
                zorder=case.zorder,
                label=case.label,
            )
            ax_i.plot(
                t_arr,
                si_arr,
                color=case.color,
                linestyle=case.linestyle,
                linewidth=case.linewidth,
                zorder=case.zorder,
            )

            # Terminal event marker when shutdown occurs before t_end_s
            if sim.termination.status.startswith("event:"):
                ax_v.plot(
                    t_arr[-1],
                    v_arr[-1],
                    marker="v" if sim.termination.event_name == "voltage_cutoff" else "X",
                    markersize=3.8,
                    color=case.color,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    zorder=case.zorder + 1,
                )
                ax_i.plot(
                    t_arr[-1],
                    si_arr[-1],
                    marker="v" if sim.termination.event_name == "voltage_cutoff" else "X",
                    markersize=3.8,
                    color=case.color,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    zorder=case.zorder + 1,
                )

            if col_idx == 0:
                legend_handles.append(line_v)
                legend_labels.append(case.label)

        # Reference shutdown markers & threshold guides
        ax_v.axhline(
            0.30,
            color=NATURE_PALETTE["neutral_mid"],
            linestyle=":",
            linewidth=0.7,
            zorder=1,
        )
        ax_v.text(
            2.0,
            0.312,
            "Voltage cutoff (0.30 V)",
            fontsize=5.8,
            color=NATURE_PALETTE["neutral_dark"],
            ha="left",
            va="bottom",
        )

        ax_i.axhline(
            0.98,
            color=NATURE_PALETTE["neutral_mid"],
            linestyle=":",
            linewidth=0.7,
            zorder=1,
        )
        ax_i.text(
            2.0,
            0.995,
            r"Blockage threshold ($s_i + s_l = 0.98$)",
            fontsize=5.8,
            color=NATURE_PALETTE["neutral_dark"],
            ha="left",
            va="bottom",
        )

        # Subtle vertical reference line for Tajiri experimental shutdown time
        ax_i.axvline(
            exp_ref.shutdown_time_s,
            color=NATURE_PALETTE["neutral_light"],
            linestyle="--",
            linewidth=0.8,
            zorder=1,
        )
        ax_i.text(
            exp_ref.shutdown_time_s - 1.5,
            0.05,
            f"Exp. shutdown\n{exp_ref.shutdown_time_s:.0f} s",
            fontsize=5.6,
            color=NATURE_PALETTE["neutral_dark"],
            ha="right",
            va="bottom",
        )

        # Annotate Dirichlet RH=0% end state clearly below the dotted line (zero overlap)
        sim_dir = runs[lam0].get("calibrated_dirichlet_rh0")
        if sim_dir is not None:
            si_dir_end = float(sim_dir.scalars["max_ccl_ice"][-1])
            ax_i.text(
                117.5,
                max(si_dir_end - 0.19, 0.42),
                f"RH = 0% stalls\n(max ice = {si_dir_end:.2f})",
                fontsize=5.8,
                color=NATURE_PALETTE["vermilion"],
                ha="right",
                va="top",
            )

        # Axes ranges, ticks, titles, and panel labels
        ax_v.set_title(
            col_title, fontsize=7.5, pad=5.0, loc="left", color=NATURE_PALETTE["charcoal"]
        )
        ax_v.set_xlim(0.0, t_end_s)
        ax_v.set_ylim(0.24, 0.77)
        ax_v.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
        ax_v.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)

        ax_i.set_xlim(0.0, t_end_s)
        ax_i.set_ylim(0.0, 1.08)
        ax_i.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax_i.set_xticks([0, 20, 40, 60, 80, 100, 120])
        ax_i.set_xlabel("Time (s)", fontsize=7.0)
        ax_i.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)

        # Lowercase bold Nature panel labels (8.5 pt)
        ax_v.text(
            -0.11 if col_idx == 0 else -0.07,
            1.04,
            lbl_v,
            transform=ax_v.transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="black",
        )
        ax_i.text(
            -0.11 if col_idx == 0 else -0.07,
            1.02,
            lbl_i,
            transform=ax_i.transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="black",
        )

    axes[0, 0].set_ylabel("Cell voltage (V)", fontsize=7.0)
    axes[1, 0].set_ylabel("Max CCL ice saturation", fontsize=7.0)

    # Shared frameless legend centered above the two hero voltage panels
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=3,
        frameon=False,
        fontsize=6.2,
        columnspacing=1.1,
        handlelength=2.0,
        handletextpad=0.45,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.085, right=0.985, top=0.815, bottom=0.095)

    fig.savefig(out_png, dpi=dpi)
    if save_pdf:
        fig.savefig(out_png.with_suffix(".pdf"))
    if save_svg:
        fig.savefig(out_png.with_suffix(".svg"))
    plt.close(fig)
    return out_png


def plot_online_coupling_comparison(
    out_path: str | Path,
    *,
    uncoupled_result: SimulationResult,
    offline_bridge_result: SimulationResult,
    explicit_coupled: Any,
    picard_coupled: Any,
    lambda_init: float = 2.9,
    save_pdf: bool = False,
    save_svg: bool = False,
    dpi: int = 300,
) -> Path:
    """Render Nature double-column 2x2 comparison of uncoupled, offline-bridge, and online coupling.

    Panels (183 mm wide):
    - ``a``: Cell voltage vs. time comparing uncoupled macro, offline one-way bridge,
      online event-triggered explicit coupling, and online in-step Picard tight coupling
      against digitized Tajiri (2007) Fig. 9 & Huo (2019) model checkpoints.
    - ``b``: Spatial ice saturation evolution across coupled cathode CL & MPL slices
      during the online Picard run (showing CL/MPL interfacial freezing progression).
    - ``c``: Online micro-to-macro normalized effective O2 diffusivity
      ``D_eff,k / D_dry,k`` per cathode CL slice.
    - ``d``: Online micro-to-macro cathode CL active-site availability ``f_ECSA,k``
      per slice with coupling-iteration telemetry.
    """
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    out_png = Path(out_path)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    exp_ref = (
        TAJIRI2007_FIG9_LAM29_EXP if abs(lambda_init - 2.9) < 0.25 else TAJIRI2007_FIG9_LAM34_EXP
    )
    huo_ref = (
        HUO2019_FIG5A_LAM29_MODEL if abs(lambda_init - 2.9) < 0.25 else HUO2019_FIG4A_LAM34_MODEL
    )

    fig_w = NATURE_DOUBLE_COL_IN  # 183 mm = 7.20 in
    fig_h = 126.0 / 25.4  # 126 mm = 4.96 in
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(fig_w, fig_h),
        gridspec_kw={"hspace": 0.34, "wspace": 0.24},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # --- Panel a: Voltage comparison across coupling strategies ---
    ax_a.errorbar(
        exp_ref.times_s,
        exp_ref.voltages_v,
        yerr=exp_ref.voltage_uncertainty_v,
        fmt="o",
        color=NATURE_PALETTE["charcoal"],
        markerfacecolor=NATURE_PALETTE["charcoal"],
        markeredgecolor="white",
        markeredgewidth=0.4,
        markersize=3.6,
        elinewidth=0.65,
        capsize=1.4,
        capthick=0.55,
        zorder=8,
        label="Tajiri (2007) exp. (±10 mV)",
    )
    ax_a.plot(
        huo_ref.times_s,
        huo_ref.voltages_v,
        linestyle="--",
        linewidth=0.85,
        marker="s",
        markersize=2.8,
        color=NATURE_PALETTE["neutral_dark"],
        markerfacecolor="white",
        markeredgewidth=0.7,
        zorder=7,
        label="Huo (2019) model (digitized)",
    )

    series_a = [
        (
            uncoupled_result,
            "Uncoupled macro (Bruggeman)",
            NATURE_PALETTE["neutral_mid"],
            ":",
            1.3,
            3,
        ),
        (
            offline_bridge_result,
            "Offline 1-way bridge (PCHIP)",
            NATURE_PALETTE["amber"],
            "-.",
            1.3,
            4,
        ),
        (
            explicit_coupled.macro_result,
            f"Online explicit ({explicit_coupled.n_micro_updates} PNM calls)",
            NATURE_PALETTE["teal_open"],
            "--",
            1.35,
            5,
        ),
        (
            picard_coupled.macro_result,
            f"Online Picard tight ({picard_coupled.n_picard_iters_total} iters)",
            NATURE_PALETTE["blue_main"],
            "-",
            1.65,
            6,
        ),
    ]
    t_max_plot = 0.0
    for sim, lbl, col, ls, lw, zo in series_a:
        t_s = sim.times_s
        v_s = sim.scalars["voltage_v"]
        t_max_plot = max(t_max_plot, float(t_s[-1]))
        ax_a.plot(t_s, v_s, color=col, linestyle=ls, linewidth=lw, zorder=zo, label=lbl)
        if sim.termination.status.startswith("event:"):
            ax_a.plot(
                t_s[-1],
                v_s[-1],
                marker="X",
                markersize=3.6,
                color=col,
                markeredgecolor="white",
                markeredgewidth=0.35,
                zorder=zo + 1,
            )

    ax_a.set_xlim(0.0, max(t_max_plot * 1.04, 95.0))
    ax_a.set_ylim(0.28, 0.72)
    ax_a.set_xlabel("Time (s)", fontsize=7.0)
    ax_a.set_ylabel("Cell voltage (V)", fontsize=7.0)
    ax_a.set_title(
        rf"Coupling comparison ($\lambda_0 = {lambda_init:.1f}$, $-20\ ^\circ$C)",
        fontsize=7.3,
        loc="left",
        pad=4.0,
        color=NATURE_PALETTE["charcoal"],
    )
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)
    ax_a.legend(
        loc="lower left",
        fontsize=5.6,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.4,
        labelspacing=0.28,
    )

    # --- Panel b: Spatial ice saturation evolution across coupled slices (Picard run) ---
    m_pic = picard_coupled.macro_result
    sm = picard_coupled.slice_map
    t_pic = m_pic.times_s
    slice_colors = [
        NATURE_PALETTE["blue_main"],
        NATURE_PALETTE["teal_open"],
        NATURE_PALETTE["vermilion"],
        NATURE_PALETTE["amber"],
        NATURE_PALETTE["neutral_dark"],
    ]
    slice_styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]

    cl_labels = [
        f"CL slice {k + 1} ({'mem' if k == 0 else ('iface' if k == sm.n_ccl_slices - 1 else 'mid')})"
        for k in range(sm.n_ccl_slices)
    ]
    mpl_labels = [f"MPL slice {k + 1}" for k in range(len(sm.cmpl_cell_indices))]
    all_labels = cl_labels + mpl_labels

    for k, cid in enumerate(sm.coupled_cell_indices):
        si_k = m_pic.fields["s_i_all"][:, cid]
        ax_b.plot(
            t_pic,
            si_k,
            color=slice_colors[k % len(slice_colors)],
            linestyle=slice_styles[k % len(slice_styles)],
            linewidth=1.4 if k < sm.n_ccl_slices else 1.1,
            label=all_labels[k],
        )
    ax_b.axhline(0.98, color=NATURE_PALETTE["neutral_mid"], linestyle=":", linewidth=0.7)
    ax_b.text(
        2.0,
        0.995,
        r"Blockage ($s_i + s_l = 0.98$)",
        fontsize=5.6,
        color=NATURE_PALETTE["neutral_dark"],
        ha="left",
        va="bottom",
    )
    ax_b.set_xlim(0.0, max(float(t_pic[-1]) * 1.04, 95.0))
    ax_b.set_ylim(0.0, 1.08)
    ax_b.set_xlabel("Time (s)", fontsize=7.0)
    ax_b.set_ylabel("Slice ice saturation", fontsize=7.0)
    ax_b.set_title(
        "Through-plane ice heterogeneity (online Picard)",
        fontsize=7.3,
        loc="left",
        pad=4.0,
        color=NATURE_PALETTE["charcoal"],
    )
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.90),
        fontsize=5.6,
        frameon=False,
        handlelength=1.8,
        labelspacing=0.25,
    )

    # --- Panel c: Online micro->macro normalized slice O2 diffusivity ---
    d_hist = picard_coupled.d_o2_rel_history
    d_dry = np.maximum(d_hist[0, : sm.n_ccl_slices], 1e-12)
    for k in range(sm.n_ccl_slices):
        ax_c.plot(
            t_pic,
            d_hist[:, k] / d_dry[k],
            color=slice_colors[k % len(slice_colors)],
            linestyle=slice_styles[k % len(slice_styles)],
            linewidth=1.45,
            label=cl_labels[k],
        )
    # Overlay global PNM relative diffusivity normalized to dry
    d_glob_norm = picard_coupled.micro_d_global_history / max(
        float(picard_coupled.micro_d_global_history[0]), 1e-12
    )
    ax_c.plot(
        t_pic,
        d_glob_norm,
        color=NATURE_PALETTE["charcoal"],
        linestyle=":",
        linewidth=1.2,
        label="Global CL+MPL PNM",
    )
    ax_c.set_xlim(0.0, max(float(t_pic[-1]) * 1.04, 95.0))
    ax_c.set_ylim(0.0, 1.06)
    ax_c.set_xlabel("Time (s)", fontsize=7.0)
    ax_c.set_ylabel(r"Normalized $D_{\mathrm{O_2,eff}} / D_{\mathrm{dry}}$", fontsize=7.0)
    ax_c.set_title(
        r"Online PNM $\mathrm{O_2}$ diffusivity feedback",
        fontsize=7.3,
        loc="left",
        pad=4.0,
        color=NATURE_PALETTE["charcoal"],
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)
    ax_c.legend(
        loc="lower left",
        fontsize=5.6,
        frameon=False,
        handlelength=1.8,
        labelspacing=0.25,
    )

    # --- Panel d: Online micro->macro cathode CL ECSA availability ---
    f_hist = picard_coupled.f_ecsa_history
    for k in range(sm.n_ccl_slices):
        ax_d.plot(
            t_pic,
            f_hist[:, k],
            color=slice_colors[k % len(slice_colors)],
            linestyle=slice_styles[k % len(slice_styles)],
            linewidth=1.45,
            label=cl_labels[k],
        )
    mean_it = float(np.mean(picard_coupled.picard_iters_per_step[1:]))
    ax_d.text(
        0.03,
        0.06,
        (
            f"Picard avg: {mean_it:.2f} iters/step\n"
            f"Water res: {m_pic.budget.water_rel_residual:.1e}\n"
            f"Energy res: {m_pic.budget.energy_rel_residual:.1e}"
        ),
        transform=ax_d.transAxes,
        fontsize=5.7,
        color=NATURE_PALETTE["neutral_dark"],
        ha="left",
        va="bottom",
    )
    ax_d.set_xlim(0.0, max(float(t_pic[-1]) * 1.04, 95.0))
    ax_d.set_ylim(0.0, 1.06)
    ax_d.set_xlabel("Time (s)", fontsize=7.0)
    ax_d.set_ylabel("Active-site availability (ECSA)", fontsize=7.0)
    ax_d.set_title(
        "Online PNM active-site availability feedback",
        fontsize=7.3,
        loc="left",
        pad=4.0,
        color=NATURE_PALETTE["charcoal"],
    )
    ax_d.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8", zorder=0)
    ax_d.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 0.24),
        fontsize=5.6,
        frameon=False,
        handlelength=1.8,
        labelspacing=0.25,
    )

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

    fig.subplots_adjust(left=0.095, right=0.985, top=0.93, bottom=0.09)
    fig.savefig(out_png, dpi=dpi)
    if save_pdf:
        fig.savefig(out_png.with_suffix(".pdf"))
    if save_svg:
        fig.savefig(out_png.with_suffix(".svg"))
    plt.close(fig)
    return out_png
