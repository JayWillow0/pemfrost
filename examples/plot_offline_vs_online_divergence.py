"""Generate Nature-style offline-bridge vs. online-Picard divergence figure (Fig. 13).

Quantifies under strictly matched microscale closures (``throat_plugging``,
``bosanquet_restricted``, ``volume_saturation``, ``use_gibbs_thomson=True``,
``relative_to_dry`` calibration, dense 15-point Mode A sweep) when one-way
cell-local offline PCHIP homogenization breaks down relative to in-time-step
two-way Picard coupling:

- a: Stepped-load cold start on low-connectivity CL (Z = 4, 0.10 -> 0.30 A cm^-2
  at t = 20 s, -20 degC), showing +7.2 s unsafe runtime overprediction by the
  offline lookup table.
- b: Non-uniform spatial freezing with self-heating (T_0 = -8 degC, 0.20 A cm^-2,
  lambda_0 = 4.0) against an offline table homogenized at -20 degC, exposing a
  303 mV peak voltage discrepancy and termination-mode flip.
- c: Mechanistic slice-level audit (from panel b) comparing actual 3D non-local
  online diffusivity against cell-local offline evaluation on identical slice ice
  saturations, isolating upstream dead-cluster shadowing and dynamic Gibbs-Thomson
  pore selectivity.
- d: Summary of sign-reversing offline runtime bias (t_online - t_offline) and peak
  voltage error across six variable-load, connectivity, and thermal-shift regimes.

Usage
-----
    .venv/bin/python examples/plot_offline_vs_online_divergence.py
    .venv/bin/python examples/plot_offline_vs_online_divergence.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pemfrost.bridge import (
    OnlineCouplingConfig,
    homogenize_effective_properties,
    run_online_coupled_cold_start,
    to_macro_closures,
)
from pemfrost.macro import ConstantCurrent, PiecewiseProfile, SolverOptions, solve_macro
from pemfrost.micro import build_cl_mpl_composite, run_mode_a_sweep
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style

# Dense global saturation schedule resolving CL ice saturation across [0, 1]
SAT_LEVELS_DENSE: tuple[float, ...] = (
    0.0,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.13,
    0.16,
    0.19,
    0.22,
    0.26,
    0.30,
    0.40,
    0.60,
    0.85,
)


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _build_strict_parity_offline_bundle(network, *, temperature_k: float = 253.15):
    """Build a dense offline PCHIP closure bundle with exact micro-closure parity."""
    sweep = run_mode_a_sweep(
        network,
        sat_levels=SAT_LEVELS_DENSE,
        temperature_k=temperature_k,
        ice_growth_rule="throat_plugging",
        conductance_model="bosanquet_restricted",
        tpb_model="volume_saturation",
        use_gibbs_thomson=True,
        compute_in_plane=False,
        save_snapshots=False,
    )
    table = homogenize_effective_properties(sweep, saturation_basis="cl", n_grid=51)
    return to_macro_closures(table, diffusivity_mode="relative_to_dry", include_capillary=False)


def _voltage_discrepancy_mv(res_off, res_on) -> tuple[float, float]:
    """Return (RMSE_mV, max_abs_dV_mV) over the common pre-termination time domain."""
    t_common = min(float(res_off.times_s[-1]), float(res_on.times_s[-1]))
    tg = np.linspace(0.0, t_common, 250)
    v_off = np.interp(tg, res_off.times_s, res_off.scalars["voltage_v"])
    v_on = np.interp(tg, res_on.times_s, res_on.scalars["voltage_v"])
    diff_mv = np.abs(v_off - v_on) * 1.0e3
    return float(np.sqrt(np.mean(diff_mv**2))), float(np.max(diff_mv))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare offline PCHIP bridge vs. online Picard coupling under variable load "
        "and non-uniform ice blockage (Fig. 13)."
    )
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "13_offline_vs_online_divergence.png"
    out_csv = out_dir / "13_offline_vs_online_divergence_metrics.csv"

    plt = _import_plt()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    preset = "tajiri2007_minus20c_calibrated"
    opts = SolverOptions(dt_max_s=1.0, max_num_steps=20000)
    online_cfg = OnlineCouplingConfig(
        coupling_mode="picard_tight",
        dt_step_s=1.0,
        relax_alpha=0.5,
        picard_max_iter=6,
        picard_tol=2.0e-3,
        zero_ice_calibration_mode="relative_to_dry",
        ice_growth_rule="throat_plugging",
        conductance_model="bosanquet_restricted",
        tpb_model="volume_saturation",
        use_gibbs_thomson=True,
        solve_reactive_o2_diagnostic=False,
    )

    print("1. Building composite CL+MPL networks (Z = 6 and Z = 4) and parity offline tables...")
    net_z6 = build_cl_mpl_composite(n_pores_cl=350, n_pores_mpl=500, mean_coordination=6.0, seed=42)
    net_z4 = build_cl_mpl_composite(n_pores_cl=350, n_pores_mpl=500, mean_coordination=4.0, seed=42)
    bundle_z6 = _build_strict_parity_offline_bundle(net_z6, temperature_k=253.15)
    bundle_z4 = _build_strict_parity_offline_bundle(net_z4, temperature_k=253.15)

    step_low_high = PiecewiseProfile(
        times_s=(0.0, 24.0, 26.0, 100.0),
        values=(500.0, 500.0, 2500.0, 2500.0),
    )
    step_med_high = PiecewiseProfile(
        times_s=(0.0, 20.0, 22.0, 100.0),
        values=(1000.0, 1000.0, 3000.0, 3000.0),
    )
    ramp_load = PiecewiseProfile(
        times_s=(0.0, 60.0, 100.0),
        values=(500.0, 3500.0, 3500.0),
    )

    # Six representative variable-load, connectivity, and non-uniform freezing cases
    case_specs = [
        (
            "step_010_030_z4",
            "Step 0.10→0.30 (Z=4)",
            net_z4,
            bundle_z4,
            step_med_high,
            {"macro.lambda_init": 2.9},
            70.0,
        ),
        (
            "step_005_025_z4",
            "Step 0.05→0.25 (Z=4)",
            net_z4,
            bundle_z4,
            step_low_high,
            {"macro.lambda_init": 2.9},
            80.0,
        ),
        (
            "const_010_z6",
            "Const 0.10 (Z=6)",
            net_z6,
            bundle_z6,
            ConstantCurrent(1000.0),
            {"macro.lambda_init": 2.9},
            100.0,
        ),
        (
            "step_005_025_z6",
            "Step 0.05→0.25 (Z=6)",
            net_z6,
            bundle_z6,
            step_low_high,
            {"macro.lambda_init": 2.9},
            80.0,
        ),
        (
            "thermal_m8c_z6",
            r"$T_0 = -8\ ^\circ$C (Z=6)",
            net_z6,
            bundle_z6,
            ConstantCurrent(2000.0),
            {"macro.lambda_init": 4.0, "macro.t_init": 265.15, "macro.t_ambient": 265.15},
            80.0,
        ),
        (
            "ramp_005_035_z6",
            "Ramp 0.05→0.35 (Z=6)",
            net_z6,
            bundle_z6,
            ramp_load,
            {"macro.lambda_init": 2.9},
            80.0,
        ),
    ]

    results: dict[str, dict[str, object]] = {}
    csv_rows: list[dict[str, object]] = []

    print("2. Running strict-parity offline vs. online Picard pairs across 6 regimes...")
    for key, label, net, bundle, proto, ov, t_end in case_specs:
        res_off = solve_macro(
            preset,
            t_end_s=t_end,
            overrides={**ov, **bundle.closures},
            protocol=proto,
            solver_options=opts,
        )
        res_on = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=t_end,
            overrides=ov,
            protocol=proto,
            coupling_config=online_cfg,
            solver_options=opts,
        )
        m_on = res_on.macro_result
        rmse_mv, max_dv_mv = _voltage_discrepancy_mv(res_off, m_on)
        ccl = list(res_on.slice_map.ccl_cell_indices)
        si_ccl = m_on.fields["s_i_all"][:, ccl]
        max_dsi = float(np.max(np.max(si_ccl, axis=1) - np.min(si_ccl, axis=1)))
        dt_s = float(m_on.termination.time_s - res_off.termination.time_s)
        mode_flip = res_off.termination.status != m_on.termination.status

        results[key] = {
            "label": label,
            "res_off": res_off,
            "res_on": res_on,
            "bundle": bundle,
            "dt_s": dt_s,
            "rmse_mv": rmse_mv,
            "max_dv_mv": max_dv_mv,
            "max_dsi": max_dsi,
            "mode_flip": mode_flip,
        }
        csv_rows.append(
            {
                "case": key,
                "t_offline_s": round(float(res_off.termination.time_s), 2),
                "status_offline": res_off.termination.status,
                "t_online_s": round(float(m_on.termination.time_s), 2),
                "status_online": m_on.termination.status,
                "dt_online_minus_offline_s": round(dt_s, 2),
                "voltage_rmse_mv": round(rmse_mv, 2),
                "max_voltage_diff_mv": round(max_dv_mv, 2),
                "max_ccl_ice_gradient": round(max_dsi, 4),
                "mode_flip": mode_flip,
            }
        )
        print(
            f"   {key:18s}: off={res_off.termination.time_s:5.1f}s ({res_off.termination.status:20s}) | "
            f"on={m_on.termination.time_s:5.1f}s ({m_on.termination.status:20s}) | "
            f"dt={dt_s:+5.1f}s | RMSE={rmse_mv:4.1f}mV | maxdV={max_dv_mv:5.1f}mV | dSi={max_dsi:.3f}"
        )

    # Also compute uncoupled Bruggeman reference for panel a
    res_unc_a = solve_macro(
        preset,
        t_end_s=70.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=step_med_high,
        solver_options=opts,
    )

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # Render 2x2 Nature double-column figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(NATURE_DOUBLE_COL_IN, 132.0 / 25.4),
        gridspec_kw={"hspace": 0.38, "wspace": 0.44},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel a: Stepped-load cold start on Z = 4 (0.10 -> 0.30 A/cm^2)
    # ------------------------------------------------------------------
    ca = results["step_010_030_z4"]
    r_off_a = ca["res_off"]
    r_on_a = ca["res_on"].macro_result
    ax_a.axvspan(20.0, 22.0, color="#EEF2F7", alpha=0.9, zorder=0)
    ax_a.axvline(20.0, color="#9AA5B4", linestyle=":", lw=0.75, zorder=1)
    ax_a.plot(
        res_unc_a.times_s,
        res_unc_a.scalars["voltage_v"],
        color="#7A8699",
        linestyle=":",
        lw=1.15,
        label=f"Uncoupled Bruggeman ({res_unc_a.termination.time_s:.1f} s)",
    )
    ax_a.plot(
        r_off_a.times_s,
        r_off_a.scalars["voltage_v"],
        color=NATURE_PALETTE["vermilion"],
        linestyle="--",
        lw=1.45,
        label=f"Offline PCHIP bridge ({r_off_a.termination.time_s:.1f} s)",
    )
    ax_a.plot(
        r_on_a.times_s,
        r_on_a.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.65,
        label=f"Online Picard tight ({r_on_a.termination.time_s:.1f} s)",
    )
    ax_a.annotate(
        f"Offline overpredicts\n+{abs(float(ca['dt_s'])):.1f} s",
        xy=(float(r_on_a.termination.time_s), 0.33),
        xytext=(31.5, 0.44),
        fontsize=5.5,
        color=NATURE_PALETTE["vermilion"],
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["vermilion"], "lw": 0.85},
    )
    ax_a.text(
        23.2,
        0.675,
        r"0.10$\rightarrow$0.30 A cm$^{-2}$",
        fontsize=5.3,
        color="#4A5568",
        ha="left",
        va="top",
    )
    ax_a.set_xlim(0.0, 54.0)
    ax_a.set_ylim(0.28, 0.70)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Cell voltage (V)")
    ax_a.set_title(
        r"Stepped load on low-connectivity CL ($Z = 4$, $-20\ ^\circ$C)",
        fontsize=7.0,
        loc="left",
        pad=4.0,
    )
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_a.legend(loc="lower left", fontsize=5.2, frameon=False, handlelength=1.7, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel b: Non-uniform freezing + self-heating (T_0 = -8 C vs -20 C table)
    # ------------------------------------------------------------------
    cb = results["thermal_m8c_z6"]
    r_off_b = cb["res_off"]
    r_on_b = cb["res_on"].macro_result
    t_com_b = min(float(r_off_b.times_s[-1]), float(r_on_b.times_s[-1]))
    tg_b = np.linspace(0.0, t_com_b, 200)
    v_off_b = np.interp(tg_b, r_off_b.times_s, r_off_b.scalars["voltage_v"])
    v_on_b = np.interp(tg_b, r_on_b.times_s, r_on_b.scalars["voltage_v"])
    ax_b.fill_between(
        tg_b,
        v_off_b,
        v_on_b,
        color=NATURE_PALETTE["amber"],
        alpha=0.22,
        linewidth=0.0,
        label=f"Divergence (RMSE {float(cb['rmse_mv']):.1f} mV)",
    )
    ax_b.plot(
        r_off_b.times_s,
        r_off_b.scalars["voltage_v"],
        color=NATURE_PALETTE["vermilion"],
        linestyle="--",
        lw=1.45,
        label=f"Offline table @ $-20\\ ^\\circ$C ({r_off_b.termination.time_s:.1f} s, VC)",
    )
    ax_b.plot(
        r_on_b.times_s,
        r_on_b.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.65,
        label=f"Online Picard dynamic $T_f(r)$ ({r_on_b.termination.time_s:.1f} s, PB)",
    )
    idx_pk = int(np.argmax(np.abs(v_on_b - v_off_b)))
    ax_b.annotate(
        f"max |ΔV| = {float(cb['max_dv_mv']):.0f} mV\n(VC vs. PB flip)",
        xy=(float(tg_b[idx_pk]), float(0.5 * (v_on_b[idx_pk] + v_off_b[idx_pk]))),
        xytext=(40.0, 0.38),
        fontsize=5.5,
        color=NATURE_PALETTE["charcoal"],
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["charcoal"], "lw": 0.85},
    )
    ax_b.set_xlim(0.0, 82.0)
    ax_b.set_ylim(0.28, 0.72)
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Cell voltage (V)")
    ax_b.set_title(
        r"Non-uniform freezing & thermal shift ($T_0 = -8\ ^\circ$C)",
        fontsize=7.0,
        loc="left",
        pad=4.0,
    )
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="lower left", fontsize=5.1, frameon=False, handlelength=1.7, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel c: Mechanistic slice-level audit (Online 3D non-local vs Offline local)
    # ------------------------------------------------------------------
    res_on_b_full = cb["res_on"]
    ccl_idx = list(res_on_b_full.slice_map.ccl_cell_indices)
    t_c = r_on_b.times_s
    si_ccl = r_on_b.fields["s_i_all"][:, ccl_idx]
    d_on_rel = res_on_b_full.d_o2_rel_history[:, : len(ccl_idx)] / np.maximum(
        res_on_b_full.d_o2_rel_history[0, : len(ccl_idx)], 1.0e-12
    )
    tab_d = cb["bundle"].tabulated["gas.effective_diffusivity_factor"]
    d_off_mem = np.asarray([float(tab_d(float(v))) for v in si_ccl[:, 0]], dtype=float)
    d_off_mpl = np.asarray([float(tab_d(float(v))) for v in si_ccl[:, -1]], dtype=float)

    ax_c.plot(
        t_c,
        d_on_rel[:, 0],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.55,
        label="MEM-side CL — online 3D",
    )
    ax_c.plot(
        t_c,
        d_off_mem,
        color=NATURE_PALETTE["blue_main"],
        linestyle="--",
        lw=1.15,
        alpha=0.85,
        label="MEM-side CL — offline local",
    )
    ax_c.plot(
        t_c,
        d_on_rel[:, -1],
        color=NATURE_PALETTE["vermilion"],
        linestyle="-",
        lw=1.55,
        label="MPL-side CL — online 3D",
    )
    ax_c.plot(
        t_c,
        d_off_mpl,
        color=NATURE_PALETTE["vermilion"],
        linestyle="--",
        lw=1.15,
        alpha=0.85,
        label="MPL-side CL — offline local",
    )
    ax_c.annotate(
        "Dead-cluster\nshadowing\n" + r"($s_i \approx 0.001$)",
        xy=(35.0, float(np.interp(35.0, t_c, d_on_rel[:, 0]))),
        xytext=(36.0, 0.85),
        fontsize=5.0,
        color=NATURE_PALETTE["blue_main"],
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["blue_main"], "lw": 0.75},
    )
    ax_c.annotate(
        "False offline\ncutoff at -1.6 °C",
        xy=(55.5, 0.015),
        xytext=(25.0, 0.13),
        fontsize=5.2,
        color=NATURE_PALETTE["vermilion"],
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["vermilion"], "lw": 0.75},
    )
    ax_c.set_xlim(0.0, 80.0)
    ax_c.set_ylim(-0.03, 1.08)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel(r"Normalized slice $D_{\mathrm{O_2}}/D_{\mathrm{dry}}$")
    ax_c.set_title(
        r"Cell-local offline vs. non-local 3D slice feedback ($\Delta s_i = 0.58$)",
        fontsize=6.9,
        loc="left",
        pad=4.0,
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_c.legend(loc="upper right", fontsize=4.8, frameon=False, handlelength=1.5, labelspacing=0.22)

    # ------------------------------------------------------------------
    # Panel d: Diverging runtime-error summary across all 6 regimes
    # ------------------------------------------------------------------
    ordered_keys = [
        "step_010_030_z4",
        "step_005_025_z4",
        "const_010_z6",
        "step_005_025_z6",
        "thermal_m8c_z6",
        "ramp_005_035_z6",
    ]
    labels_d = [str(results[k]["label"]) for k in ordered_keys]
    dts_d = [float(results[k]["dt_s"]) for k in ordered_keys]
    max_dvs_d = [float(results[k]["max_dv_mv"]) for k in ordered_keys]
    flips_d = [bool(results[k]["mode_flip"]) for k in ordered_keys]
    y_pos = np.arange(len(ordered_keys))
    bar_cols = [
        NATURE_PALETTE["vermilion"] if dt < 0.0 else NATURE_PALETTE["blue_main"] for dt in dts_d
    ]

    ax_d.axvline(0.0, color=NATURE_PALETTE["charcoal"], lw=0.85, zorder=2)
    ax_d.barh(y_pos, dts_d, height=0.58, color=bar_cols, alpha=0.88, edgecolor="none", zorder=3)
    for yi, dt, mdv, flp in zip(y_pos, dts_d, max_dvs_d, flips_d, strict=True):
        star = "*" if flp else ""
        txt = f"{dt:+.1f} s ({mdv:.0f} mV){star}"
        if dt < 0.0:
            ax_d.text(
                0.28,
                yi,
                txt,
                ha="left",
                va="center",
                fontsize=5.3,
                color=NATURE_PALETTE["vermilion"],
                fontweight="bold",
            )
        else:
            ax_d.text(
                dt + 0.25,
                yi,
                txt,
                ha="left",
                va="center",
                fontsize=5.3,
                color=NATURE_PALETTE["blue_main"],
                fontweight="bold",
            )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(labels_d, fontsize=5.8)
    ax_d.invert_yaxis()
    x_min_d = min(-10.8, min(dts_d) - 1.2)
    ax_d.set_xlim(x_min_d, 10.8)
    ax_d.set_xlabel(r"Runtime bias $t_{\mathrm{online}} - t_{\mathrm{offline}}$ (s)")
    ax_d.set_title(
        "Sign-reversing offline bias across regimes (*mode flip)",
        fontsize=6.9,
        loc="left",
        pad=4.0,
    )
    ax_d.grid(True, axis="x", linestyle=":", linewidth=0.45, color="#E2E4E8")

    for ax, lbl in zip((ax_a, ax_b, ax_c, ax_d), ("a", "b", "c", "d"), strict=True):
        ax.text(
            -0.15,
            1.04,
            lbl,
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="black",
        )

    fig.subplots_adjust(left=0.085, right=0.975, top=0.93, bottom=0.095)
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
