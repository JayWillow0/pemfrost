"""Generate Nature-style offline-bridge vs. online-Picard divergence figure (Fig. 13).

Quantifies under strictly matched microscale closures (``throat_plugging``,
``bosanquet_restricted``, ``volume_saturation``, ``use_gibbs_thomson=True``,
``relative_to_dry`` calibration, dense 61-point Mode A sweep) and an exact
per-slice localized online parity control (``localize_cl_slices=True``) the
pairwise model differences across standard offline Mode A homogenization,
localized-slice online parity, and full 3D in-time-step Picard coupling:

- a: Stepped-load cold start on low-connectivity CL (Z = 4, 0.10 -> 0.30 A cm^-2
  at t = 20 s, -20 degC), comparing uncoupled Bruggeman, 61-point Mode A offline,
  localized-slice parity, and full 3D online Picard coupling.
- b: Non-uniform spatial freezing with self-heating (T_0 = -8 degC, 0.20 A cm^-2,
  lambda_0 = 4.0) comparing dense 61-point Mode A offline, per-slice localized
  online parity, and full 3D online Picard coupling.
- c: Mechanistic slice-level audit (from panel b) comparing actual 3D non-local
  online diffusivity against cell-local offline evaluation on identical slice ice
  saturations, isolating through-plane non-local shadowing.
- d: Summary of runtime differences (t_online - t_candidate) across six
  variable-load, connectivity, and thermal-shift regimes.

Source data are written next to the figure: ``<stem>_metrics.csv`` holds all
three pairwise run-time and voltage discrepancies (250-point and exact
continuous-time integral RMSE plus union-knot peak |dV|), ``<stem>_slice_audit.csv``
holds the panel c time series, ``<stem>_grid_check.csv`` holds the 25-cell
graded-CL grid verification across all three pairs, and ``<stem>_redistribution.csv``
holds the t = 35 s spatial redistribution audit with actual MPL saturation under
both fixed PNM ice-volume and fixed macro CL saturation-sum constraints.

Usage
-----
    .venv/bin/python examples/plot_offline_vs_online_divergence.py
    .venv/bin/python examples/plot_offline_vs_online_divergence.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from pemfrost.bridge import (
    OnlineCouplingConfig,
    OnlineMacroMicroCoupler,
    homogenize_effective_properties,
    run_online_coupled_cold_start,
    to_macro_closures,
)
from pemfrost.macro import (
    ConstantCurrent,
    LayerStack,
    MacroModel,
    PiecewiseProfile,
    SolverOptions,
    solve_macro,
)
from pemfrost.micro import build_cl_mpl_composite, run_mode_a_sweep
from pemfrost.micro.transport import PORE_INACCESSIBLE
from pemfrost.physics.constants import P_ATM
from pemfrost.physics.transport import d_o2_power_law_huo2019
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style

# Coarse 15-point and dense 61-point global invasion-target schedules for Mode A sweeps
SAT_LEVELS_SPARSE_15: tuple[float, ...] = (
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

SAT_LEVELS_DENSE: tuple[float, ...] = tuple(
    sorted(
        {
            round(float(x), 4)
            for x in np.concatenate(
                [
                    np.linspace(0.0, 0.36, 37),
                    np.linspace(0.38, 0.70, 17),
                    np.array([0.74, 0.78, 0.82, 0.86, 0.90, 0.94, 0.98]),
                ]
            )
        }
    )
)


def _subdivide_schedule(levels: tuple[float, ...], subdivisions: int) -> tuple[float, ...]:
    """Subdivide each interval of ``levels`` into ``subdivisions`` equal sub-intervals."""
    if subdivisions <= 1:
        return levels
    pts: list[float] = []
    for a, b in zip(levels[:-1], levels[1:], strict=True):
        pts.extend(np.linspace(a, b, subdivisions + 1)[:-1].tolist())
    pts.append(levels[-1])
    return tuple(sorted({round(float(v), 7) for v in pts}))


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _build_strict_parity_offline_bundle(
    network,
    *,
    temperature_k: float = 253.15,
    sat_levels: tuple[float, ...] = SAT_LEVELS_DENSE,
    n_grid: int = 101,
    return_sweep: bool = False,
):
    """Build a Mode A offline PCHIP bundle matching pressure, beta_ice, and d_mol_o2."""
    sweep = run_mode_a_sweep(
        network,
        sat_levels=sat_levels,
        temperature_k=temperature_k,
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
    table = homogenize_effective_properties(sweep, saturation_basis="cl", n_grid=n_grid)
    bundle = to_macro_closures(table, diffusivity_mode="relative_to_dry", include_capillary=False)
    if return_sweep:
        return bundle, sweep
    return bundle


def _voltage_discrepancy_mv(res_off, res_on) -> tuple[float, float]:
    """Return (RMSE_mV, max_abs_dV_mV) over the common pre-termination time domain."""
    t_common = min(float(res_off.times_s[-1]), float(res_on.times_s[-1]))
    tg = np.linspace(0.0, t_common, 250)
    v_off = np.interp(tg, res_off.times_s, res_off.scalars["voltage_v"])
    v_on = np.interp(tg, res_on.times_s, res_on.scalars["voltage_v"])
    diff_mv = np.abs(v_off - v_on) * 1.0e3
    return float(np.sqrt(np.mean(diff_mv**2))), float(np.max(diff_mv))


def _voltage_discrepancy_detailed_mv(res_a, res_b) -> tuple[float, float, float, float, float]:
    """Return (rmse_250, max_dv_250, integral_rmse, max_dv_union, t_common_s) in mV and s."""
    t_a = np.asarray(res_a.times_s, dtype=float)
    v_a = np.asarray(res_a.scalars["voltage_v"], dtype=float)
    t_b = np.asarray(res_b.times_s, dtype=float)
    v_b = np.asarray(res_b.scalars["voltage_v"], dtype=float)
    t_common = min(float(t_a[-1]), float(t_b[-1]))
    rmse_250, max_dv_250 = _voltage_discrepancy_mv(res_a, res_b)
    if t_common <= 0.0:
        return rmse_250, max_dv_250, 0.0, 0.0, 0.0
    union = np.unique(
        np.concatenate([t_a[t_a <= t_common], t_b[t_b <= t_common], np.array([0.0, t_common])])
    )
    va_u = np.interp(union, t_a, v_a)
    vb_u = np.interp(union, t_b, v_b)
    diff_mv = (va_u - vb_u) * 1.0e3
    h = np.diff(union)
    da = diff_mv[:-1]
    db = diff_mv[1:]
    mse = float(np.sum(h * (da * da + da * db + db * db) / 3.0)) / t_common
    int_rmse = float(np.sqrt(max(mse, 0.0)))
    max_dv_union = float(np.max(np.abs(diff_mv)))
    return rmse_250, max_dv_250, int_rmse, max_dv_union, t_common


# A cell-local lookup at or below this fraction of its dry value is treated as cut off.
LOOKUP_CUTOFF_FRACTION = 0.01
# A slice with ice saturation below this value counts as ice-free.
ICE_FREE_SATURATION = 0.01

METRICS_FIELDNAMES: tuple[str, ...] = (
    "case",
    "t_offline_s",
    "status_offline",
    "t_local_slice_s",
    "status_local_slice",
    "t_online_s",
    "status_online",
    "dt_online_minus_offline_s",
    "dt_online_minus_local_slice_s",
    "dt_local_slice_minus_offline_s",
    "t_common_off_on_s",
    "t_common_loc_on_s",
    "t_common_loc_off_s",
    "voltage_rmse_mv",
    "integral_rmse_off_on_mv",
    "rmse_local_slice_mv",
    "integral_rmse_loc_on_mv",
    "rmse_loc_vs_off_mv",
    "integral_rmse_loc_off_mv",
    "max_voltage_diff_mv",
    "max_dv_union_off_on_mv",
    "max_dv_local_slice_mv",
    "max_dv_union_loc_on_mv",
    "max_dv_loc_vs_off_mv",
    "max_dv_union_loc_off_mv",
    "max_ccl_ice_gradient",
    "mode_flip",
    "mode_flip_local_slice",
    "t_uncoupled_s",
    "status_uncoupled",
    "uncoupled_rmse_mv",
)


def write_metrics_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write per-regime metrics with an explicit schema independent of row ordering."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(METRICS_FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)


def lookup_cutoff_time_s(
    time_s: np.ndarray, lookup_fraction: np.ndarray, threshold: float = LOOKUP_CUTOFF_FRACTION
) -> float:
    """Time at which a cell-local lookup curve first falls to ``threshold``.

    The crossing is interpolated linearly between the bracketing output times.
    Returns ``nan`` when the curve never reaches the threshold.
    """
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(lookup_fraction, dtype=float)
    reached = np.flatnonzero(y <= threshold)
    if reached.size == 0:
        return float("nan")
    k = int(reached[0])
    if k == 0:
        return float(t[k])
    drop = y[k - 1] - y[k]
    if not np.isfinite(drop) or drop <= 0.0:
        return float(t[k])
    return float(t[k - 1] + (y[k - 1] - threshold) / drop * (t[k] - t[k - 1]))


def shadowing_time_s(
    time_s: np.ndarray,
    ice_saturation: np.ndarray,
    online_fraction: np.ndarray,
    lookup_fraction: np.ndarray,
    ice_free: float = ICE_FREE_SATURATION,
) -> float:
    """Time of the largest positive lookup-minus-network diffusivity gap of an ice-free slice.

    Only output times at which ``ice_saturation < ice_free`` are considered, so that
    a gap caused by ice inside the slice itself is excluded. Returns ``nan`` when no
    positive gap exists at such a time.
    """
    t = np.asarray(time_s, dtype=float)
    is_ice_free = np.asarray(ice_saturation, dtype=float) < ice_free
    gap = np.where(
        is_ice_free,
        np.asarray(lookup_fraction, dtype=float) - np.asarray(online_fraction, dtype=float),
        -np.inf,
    )
    if not np.any(np.isfinite(gap)) or float(np.max(gap)) <= 0.0:
        return float("nan")
    return float(t[int(np.argmax(gap))])


def cutoff_annotation(
    time_s: np.ndarray, lookup_fraction: np.ndarray, temperature_c: np.ndarray
) -> tuple[float, str]:
    """Return ``(time_s, label)`` of the lookup-cutoff annotation from the run's own data."""
    t_cut = lookup_cutoff_time_s(time_s, lookup_fraction)
    if not np.isfinite(t_cut):
        raise ValueError(
            "The cell-local lookup never reaches the cutoff fraction within the run, "
            "so the panel c cutoff annotation has no basis in the data."
        )
    temperature = float(np.interp(t_cut, time_s, temperature_c))
    return t_cut, f"Mode A lookup\n1% cutoff ({temperature:.1f} °C)"


def shadowing_annotation(
    time_s: np.ndarray,
    ice_saturation: np.ndarray,
    online_fraction: np.ndarray,
    lookup_fraction: np.ndarray,
) -> tuple[float, str, float]:
    """Return ``(time_s, label, online_fraction)`` of the non-local shadowing annotation."""
    t_gap = shadowing_time_s(time_s, ice_saturation, online_fraction, lookup_fraction)
    if not np.isfinite(t_gap):
        raise ValueError(
            "No output time shows a positive lookup-minus-network diffusivity gap of "
            "an ice-free slice, so the panel c shadowing annotation has no basis in the data."
        )
    return (
        t_gap,
        "Non-local\nshadowing\n"
        + rf"($s_i \approx {float(np.interp(t_gap, time_s, ice_saturation)):.3f}$)",
        float(np.interp(t_gap, time_s, online_fraction)),
    )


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

    print(
        "1. Building composite CL+MPL networks (Z = 6 and Z = 4, 30 um MPL) and dense "
        f"{len(SAT_LEVELS_DENSE)}-pt parity tables..."
    )
    net_z6 = build_cl_mpl_composite(
        n_pores_cl=350, n_pores_mpl=500, mpl_thickness_m=30.0e-6, mean_coordination=6.0, seed=42
    )
    net_z4 = build_cl_mpl_composite(
        n_pores_cl=350, n_pores_mpl=500, mpl_thickness_m=30.0e-6, mean_coordination=4.0, seed=42
    )
    bundle_z6, sweep_z6 = _build_strict_parity_offline_bundle(
        net_z6, temperature_k=253.15, return_sweep=True
    )
    bundle_z4, sweep_z4 = _build_strict_parity_offline_bundle(
        net_z4, temperature_k=253.15, return_sweep=True
    )
    local_slice_cfg = replace(online_cfg, localize_cl_slices=True)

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
    slice_audit: dict[str, dict[str, np.ndarray]] = {}
    csv_rows: list[dict[str, object]] = []

    print("2. Running dense Mode A offline, localized-slice parity, and 3D online triplets...")
    for key, label, net, bundle, proto, ov, t_end in case_specs:
        res_off = solve_macro(
            preset,
            t_end_s=t_end,
            overrides=ov,
            cathode_cl_mpl_closures=bundle.closures,
            protocol=proto,
            solver_options=opts,
        )
        res_loc_coupled = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=t_end,
            overrides=ov,
            protocol=proto,
            coupling_config=local_slice_cfg,
            solver_options=opts,
        )
        res_loc = res_loc_coupled.macro_result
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
        rmse_mv, max_dv_mv, int_off_on, max_u_off_on, tc_off_on = _voltage_discrepancy_detailed_mv(
            res_off, m_on
        )
        rmse_loc_mv, max_dv_loc_mv, int_loc_on, max_u_loc_on, tc_loc_on = (
            _voltage_discrepancy_detailed_mv(res_loc, m_on)
        )
        rmse_la_mv, max_dv_la_mv, int_loc_off, max_u_loc_off, tc_loc_off = (
            _voltage_discrepancy_detailed_mv(res_loc, res_off)
        )
        ccl = list(res_on.slice_map.ccl_cell_indices)
        si_ccl = m_on.fields["s_i_all"][:, ccl]
        max_dsi = float(np.max(np.max(si_ccl, axis=1) - np.min(si_ccl, axis=1)))

        # Panel c time series: in-step slice diffusivities, counterfactual lookup on online state,
        # and actual applied lookup along the offline trajectory (truncated at t_offline_end).
        lookup = bundle.tabulated["gas.effective_diffusivity_factor"]
        d_on_rel = res_on.d_o2_rel_history[:, : len(ccl)] / np.maximum(
            res_on.d_o2_rel_history[0, : len(ccl)], 1.0e-12
        )
        t_on = np.asarray(m_on.times_s, dtype=float)
        t_off = np.asarray(res_off.times_s, dtype=float)
        s_tot_off_iface = (
            res_off.fields["s_i_all"][:, ccl[-1]] + res_off.fields["s_l_all"][:, ccl[-1]]
        )
        d_off_actual_iface_raw = np.asarray(
            [float(lookup(float(np.clip(v, 0.0, 1.0)))) for v in s_tot_off_iface], dtype=float
        )
        d_off_actual_on_grid = np.where(
            t_on <= float(t_off[-1]) + 1e-9,
            np.interp(t_on, t_off, d_off_actual_iface_raw),
            np.nan,
        )
        slice_audit[key] = {
            "time_s": t_on,
            "si_mem": si_ccl[:, 0],
            "si_iface": si_ccl[:, -1],
            "d_online_mem": d_on_rel[:, 0],
            "d_offline_mem": np.asarray(
                [float(lookup(float(v))) for v in si_ccl[:, 0]], dtype=float
            ),
            "d_online_iface": d_on_rel[:, -1],
            "d_offline_iface": np.asarray(
                [float(lookup(float(v))) for v in si_ccl[:, -1]], dtype=float
            ),
            "d_offline_actual_iface": d_off_actual_on_grid,
            "temp_iface_c": m_on.fields["T_all"][:, ccl[-1]] - 273.15,
            "mean_temp_c": m_on.scalars["mean_temp_k"] - 273.15,
        }
        dt_s = float(m_on.termination.time_s - res_off.termination.time_s)
        dt_loc_s = float(m_on.termination.time_s - res_loc.termination.time_s)
        dt_la_s = float(res_loc.termination.time_s - res_off.termination.time_s)
        mode_flip = res_off.termination.status != m_on.termination.status
        mode_flip_loc = res_loc.termination.status != m_on.termination.status

        results[key] = {
            "label": label,
            "res_off": res_off,
            "res_loc": res_loc,
            "res_on": res_on,
            "bundle": bundle,
            "dt_s": dt_s,
            "dt_loc_s": dt_loc_s,
            "dt_la_s": dt_la_s,
            "rmse_mv": rmse_mv,
            "rmse_loc_mv": rmse_loc_mv,
            "rmse_la_mv": rmse_la_mv,
            "max_dv_mv": max_dv_mv,
            "max_dv_loc_mv": max_dv_loc_mv,
            "max_dv_la_mv": max_dv_la_mv,
            "max_dsi": max_dsi,
            "mode_flip": mode_flip,
            "mode_flip_loc": mode_flip_loc,
        }
        csv_rows.append(
            {
                "case": key,
                "t_offline_s": round(float(res_off.termination.time_s), 2),
                "status_offline": res_off.termination.status,
                "t_local_slice_s": round(float(res_loc.termination.time_s), 2),
                "status_local_slice": res_loc.termination.status,
                "t_online_s": round(float(m_on.termination.time_s), 2),
                "status_online": m_on.termination.status,
                "dt_online_minus_offline_s": round(dt_s, 2),
                "dt_online_minus_local_slice_s": round(dt_loc_s, 2),
                "dt_local_slice_minus_offline_s": round(dt_la_s, 2),
                "t_common_off_on_s": round(tc_off_on, 3),
                "t_common_loc_on_s": round(tc_loc_on, 3),
                "t_common_loc_off_s": round(tc_loc_off, 3),
                "voltage_rmse_mv": round(rmse_mv, 2),
                "integral_rmse_off_on_mv": round(int_off_on, 2),
                "rmse_local_slice_mv": round(rmse_loc_mv, 2),
                "integral_rmse_loc_on_mv": round(int_loc_on, 2),
                "rmse_loc_vs_off_mv": round(rmse_la_mv, 2),
                "integral_rmse_loc_off_mv": round(int_loc_off, 2),
                "max_voltage_diff_mv": round(max_dv_mv, 2),
                "max_dv_union_off_on_mv": round(max_u_off_on, 2),
                "max_dv_local_slice_mv": round(max_dv_loc_mv, 2),
                "max_dv_union_loc_on_mv": round(max_u_loc_on, 2),
                "max_dv_loc_vs_off_mv": round(max_dv_la_mv, 2),
                "max_dv_union_loc_off_mv": round(max_u_loc_off, 2),
                "max_ccl_ice_gradient": round(max_dsi, 4),
                "mode_flip": mode_flip,
                "mode_flip_local_slice": mode_flip_loc,
            }
        )
        print(
            f"   {key:18s}: off={res_off.termination.time_s:5.2f}s ({res_off.termination.status:18s}) | "
            f"loc={res_loc.termination.time_s:5.2f}s ({res_loc.termination.status:18s}) | "
            f"on={m_on.termination.time_s:5.2f}s ({m_on.termination.status:18s}) | "
            f"RMSE(F-A/F-L/L-A)={rmse_mv:4.1f}/{rmse_loc_mv:4.1f}/{rmse_la_mv:4.1f}mV"
        )

    # Also compute uncoupled Bruggeman references for panel a and constant-load Table 5
    res_unc_a = solve_macro(
        preset,
        t_end_s=70.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=step_med_high,
        solver_options=opts,
    )
    res_unc_const = solve_macro(
        preset,
        t_end_s=100.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        solver_options=opts,
    )
    rmse_unc_const, _ = _voltage_discrepancy_mv(
        res_unc_const, results["const_010_z6"]["res_on"].macro_result
    )
    for row in csv_rows:
        if row["case"] == "step_010_030_z4":
            row["t_uncoupled_s"] = round(float(res_unc_a.termination.time_s), 2)
            row["status_uncoupled"] = res_unc_a.termination.status
        elif row["case"] == "const_010_z6":
            row["t_uncoupled_s"] = round(float(res_unc_const.termination.time_s), 2)
            row["status_uncoupled"] = res_unc_const.termination.status
            row["uncoupled_rmse_mv"] = round(rmse_unc_const, 2)

    # Grid-refinement robustness check (25-cell graded CL stack) across key regimes
    base_stack = LayerStack.huo2019_mea()
    graded_layers = [
        replace(ly, n_cells=4, grading="to_right", grading_ratio=2.5)
        if ly.name in ("a_cl", "c_cl")
        else (replace(ly, n_cells=3) if ly.name in ("a_mpl", "c_mpl", "mem") else ly)
        for ly in base_stack.layers
    ]
    graded_stack = LayerStack(graded_layers)
    print(f"3. Running {graded_stack.n_cells}-cell graded-CL grid refinement check...")
    grid_rows: list[dict[str, object]] = []
    for g_key, net_g, bundle_g, proto_g, ov_g, t_end_g in (
        ("step_005_025_z4", net_z4, bundle_z4, step_low_high, {"macro.lambda_init": 2.9}, 80.0),
        ("step_005_025_z6", net_z6, bundle_z6, step_low_high, {"macro.lambda_init": 2.9}, 80.0),
        (
            "thermal_m8c_z6",
            net_z6,
            bundle_z6,
            ConstantCurrent(2000.0),
            {"macro.lambda_init": 4.0, "macro.t_init": 265.15, "macro.t_ambient": 265.15},
            80.0,
        ),
    ):
        r_off_g = solve_macro(
            preset,
            t_end_s=t_end_g,
            overrides=ov_g,
            stack=graded_stack,
            cathode_cl_mpl_closures=bundle_g.closures,
            protocol=proto_g,
            solver_options=opts,
        )
        r_loc_g = run_online_coupled_cold_start(
            preset,
            net_g,
            t_end_s=t_end_g,
            overrides=ov_g,
            stack=graded_stack,
            protocol=proto_g,
            coupling_config=local_slice_cfg,
            solver_options=opts,
        ).macro_result
        r_on_g = run_online_coupled_cold_start(
            preset,
            net_g,
            t_end_s=t_end_g,
            overrides=ov_g,
            stack=graded_stack,
            protocol=proto_g,
            coupling_config=online_cfg,
            solver_options=opts,
        ).macro_result
        rmse_off_g, max_dv_off_g, int_off_g, max_u_off_g, tc_off_g = (
            _voltage_discrepancy_detailed_mv(r_off_g, r_on_g)
        )
        rmse_loc_g, max_dv_loc_g, int_loc_g, max_u_loc_g, tc_loc_g = (
            _voltage_discrepancy_detailed_mv(r_loc_g, r_on_g)
        )
        rmse_la_g, max_dv_la_g, int_la_g, max_u_la_g, tc_la_g = _voltage_discrepancy_detailed_mv(
            r_loc_g, r_off_g
        )
        grid_rows.append(
            {
                "case": g_key,
                "n_cells": graded_stack.n_cells,
                "t_offline_s": round(float(r_off_g.termination.time_s), 2),
                "status_offline": r_off_g.termination.status,
                "t_local_slice_s": round(float(r_loc_g.termination.time_s), 2),
                "status_local_slice": r_loc_g.termination.status,
                "t_online_s": round(float(r_on_g.termination.time_s), 2),
                "status_online": r_on_g.termination.status,
                "dt_online_minus_offline_s": round(
                    float(r_on_g.termination.time_s - r_off_g.termination.time_s), 2
                ),
                "dt_online_minus_local_slice_s": round(
                    float(r_on_g.termination.time_s - r_loc_g.termination.time_s), 2
                ),
                "dt_local_slice_minus_offline_s": round(
                    float(r_loc_g.termination.time_s - r_off_g.termination.time_s), 2
                ),
                "t_common_off_on_s": round(tc_off_g, 3),
                "t_common_loc_on_s": round(tc_loc_g, 3),
                "t_common_loc_off_s": round(tc_la_g, 3),
                "rmse_offline_mv": round(rmse_off_g, 2),
                "integral_rmse_off_on_mv": round(int_off_g, 2),
                "rmse_local_slice_mv": round(rmse_loc_g, 2),
                "integral_rmse_loc_on_mv": round(int_loc_g, 2),
                "rmse_loc_vs_off_mv": round(rmse_la_g, 2),
                "integral_rmse_loc_off_mv": round(int_la_g, 2),
                "max_dv_offline_mv": round(max_dv_off_g, 2),
                "max_dv_union_off_on_mv": round(max_u_off_g, 2),
                "max_dv_local_slice_mv": round(max_dv_loc_g, 2),
                "max_dv_union_loc_on_mv": round(max_u_loc_g, 2),
                "max_dv_loc_vs_off_mv": round(max_dv_la_g, 2),
                "max_dv_union_loc_off_mv": round(max_u_la_g, 2),
                "mode_flip": r_off_g.termination.status != r_on_g.termination.status,
                "mode_flip_local_slice": r_loc_g.termination.status != r_on_g.termination.status,
            }
        )
        print(
            f"   [grid {graded_stack.n_cells} cells] {g_key}: "
            f"off={r_off_g.termination.time_s:.2f}s ({r_off_g.termination.status}) | "
            f"loc={r_loc_g.termination.time_s:.2f}s ({r_loc_g.termination.status}) | "
            f"on={r_on_g.termination.time_s:.2f}s ({r_on_g.termination.status})"
        )
    grid_csv = out_png.with_name(f"{out_png.stem}_grid_check.csv")
    with grid_csv.open("w", newline="", encoding="utf-8") as f:
        gw = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        gw.writeheader()
        gw.writerows(grid_rows)

    # 4. Spatial redistribution audit at t = 35 s of thermal_m8c_z6 preserving actual MPL state
    print("4. Running t = 35 s spatial redistribution audit (actual MPL, both ice constraints)...")
    res_warm_on = results["thermal_m8c_z6"]["res_on"]
    m_warm_on = res_warm_on.macro_result
    sm_warm = res_warm_on.slice_map
    coupled_warm = list(sm_warm.coupled_cell_indices)
    ccl_warm = list(sm_warm.ccl_cell_indices)
    n_ccl_w = len(ccl_warm)
    idx_35 = int(np.argmin(np.abs(m_warm_on.times_s - 35.0)))
    si_all_35 = m_warm_on.fields["s_i_all"][idx_35, coupled_warm].copy()
    sl_all_35 = m_warm_on.fields["s_l_all"][idx_35, coupled_warm].copy()
    si_35 = si_all_35[:n_ccl_w].copy()
    t_35 = m_warm_on.fields["T_all"][idx_35, coupled_warm]
    p_35 = np.full(sm_warm.n_slices, P_ATM, dtype=float)
    eta_35 = m_warm_on.fields["eta_all"][idx_35, ccl_warm]
    si_tot_35 = float(np.sum(si_35))

    # Actual per-slice PNM pore volumes [m^3] for exact pore-volume-conserving redistribution
    v_cl_pnm = np.asarray(
        [float(np.sum(net_z6.pore_volume[sm_warm.slice_pore_indices[k]])) for k in range(n_ccl_w)],
        dtype=float,
    )
    v_ice_cl_actual = float(np.sum(v_cl_pnm * si_35))
    v_ice_up_actual = float(v_cl_pnm[1] * si_35[1] + v_cl_pnm[2] * si_35[2])
    s_mid_from_if005 = (v_ice_up_actual - v_cl_pnm[2] * 0.05) / v_cl_pnm[1]
    s_eq_pnm = v_ice_up_actual / (v_cl_pnm[1] + v_cl_pnm[2])
    s_if_from_mid005 = (v_ice_up_actual - v_cl_pnm[1] * 0.05) / v_cl_pnm[2]

    coupler_audit = OnlineMacroMicroCoupler(
        MacroModel(
            preset,
            overrides={"macro.lambda_init": 4.0, "macro.t_init": 265.15, "macro.t_ambient": 265.15},
            protocol=ConstantCurrent(2000.0),
        ),
        net_z6,
        coupling_config=online_cfg,
        solver_options=opts,
    )
    d_dry_audit = coupler_audit._dry_pnm_d_rel[:n_ccl_w]

    redist_profiles: list[tuple[str, str, np.ndarray]] = [
        ("actual_mpl_fixed_pnm_ice", "actual_t35", si_35),
        (
            "actual_mpl_fixed_pnm_ice",
            "mem_fixed_mid_heavy",
            np.array([si_35[0], s_mid_from_if005, 0.05]),
        ),
        (
            "actual_mpl_fixed_pnm_ice",
            "mem_fixed_equal_upstream",
            np.array([si_35[0], s_eq_pnm, s_eq_pnm]),
        ),
        (
            "actual_mpl_fixed_pnm_ice",
            "mem_fixed_iface_heavy",
            np.array([si_35[0], 0.05, s_if_from_mid005]),
        ),
        (
            "actual_mpl_fixed_macro_sum",
            "mem_fixed_mid_heavy",
            np.array([si_35[0], si_tot_35 - si_35[0] - 0.05, 0.05]),
        ),
        (
            "actual_mpl_fixed_macro_sum",
            "mem_fixed_equal_upstream",
            np.array([si_35[0], 0.5 * (si_tot_35 - si_35[0]), 0.5 * (si_tot_35 - si_35[0])]),
        ),
        (
            "actual_mpl_fixed_macro_sum",
            "mem_fixed_iface_heavy",
            np.array([si_35[0], 0.05, si_tot_35 - si_35[0] - 0.05]),
        ),
        (
            "actual_mpl_fixed_macro_sum",
            "uniform_same_macro_sum",
            np.full(n_ccl_w, si_tot_35 / n_ccl_w),
        ),
    ]
    redist_rows: list[dict[str, object]] = []
    for constraint_lbl, pname, si_prof in redist_profiles:
        si_full = si_all_35.copy()
        sl_full = sl_all_35.copy()
        si_full[:n_ccl_w] = si_prof
        d_raw, f_raw, d_glob, _, _ = coupler_audit._evaluate_micro_raw(
            t_slice=t_35,
            p_slice=p_35,
            s_l_slice=sl_full,
            s_i_slice=si_full,
            eta_ccl_slice=eta_35,
            c_o2_gdl_mpl=10.0,
            solve_reactive=False,
        )
        perc_st = coupler_audit._last_micro_state["perc"]
        n_iso = int(np.sum(perc_st.pore_state == PORE_INACCESSIBLE))
        d_norm = d_raw[:n_ccl_w] / np.maximum(d_dry_audit, 1e-30)
        if pname == "actual_t35":
            # Verify exact identity with slice_audit history at t = 35 s
            hist_d_mem = float(slice_audit["thermal_m8c_z6"]["d_online_mem"][idx_35])
            assert abs(float(d_norm[0]) - hist_d_mem) < 1e-10, (
                f"Redistribution actual_t35 mismatch: {float(d_norm[0])} vs {hist_d_mem}"
            )
        v_ice_prof = float(np.sum(v_cl_pnm * si_prof))
        redist_rows.append(
            {
                "constraint": constraint_lbl,
                "profile": pname,
                "time_s": round(float(m_warm_on.times_s[idx_35]), 3),
                "si_mem": round(float(si_prof[0]), 10),
                "si_mid": round(float(si_prof[1]), 10),
                "si_iface": round(float(si_prof[2]), 10),
                "v_pore_cl_mem_m3": f"{float(v_cl_pnm[0]):.12e}",
                "v_pore_cl_mid_m3": f"{float(v_cl_pnm[1]):.12e}",
                "v_pore_cl_iface_m3": f"{float(v_cl_pnm[2]):.12e}",
                "si_mpl_0": round(float(si_all_35[n_ccl_w]), 10),
                "si_mpl_1": round(float(si_all_35[n_ccl_w + 1]), 10),
                "sl_mpl_0": round(float(sl_all_35[n_ccl_w]), 10),
                "sl_mpl_1": round(float(sl_all_35[n_ccl_w + 1]), 10),
                "sum_si_ccl": round(float(np.sum(si_prof)), 10),
                "v_ice_cl_pnm_m3": f"{v_ice_prof:.12e}",
                "v_ice_cl_rel_to_actual": round(v_ice_prof / v_ice_cl_actual, 10),
                "d_norm_mem": round(float(d_norm[0]), 10),
                "d_norm_mid": round(float(d_norm[1]), 10),
                "d_norm_iface": round(float(d_norm[2]), 10),
                "d_global_rel": round(float(d_glob), 10),
                "f_ecsa_mem": round(float(f_raw[0]), 10),
                "n_isolated_pores": n_iso,
            }
        )
    redist_csv = out_png.with_name(f"{out_png.stem}_redistribution.csv")
    with redist_csv.open("w", newline="", encoding="utf-8") as f:
        rw = csv.DictWriter(f, fieldnames=list(redist_rows[0].keys()))
        rw.writeheader()
        rw.writerows(redist_rows)

    # 5. Offline sampling resolution, warm-start density sweep, GT temperature replay, and Fig. 6c crossing audit
    print(
        "5. Exporting offline sampling resolution, warm-start density sweep, and GT temperature replay audit..."
    )
    sampling_rows: list[dict[str, object]] = []

    def _summarize_sweep_cl_abscissas(sweep_obj) -> dict[str, object]:
        cl_s = np.asarray([float(pt.ice_saturation_cl) for pt in sweep_obj.points], dtype=float)
        d_dry = max(float(sweep_obj.points[0].d_o2_eff_z_m2_per_s), 1.0e-30)
        d_rel = np.asarray(
            [float(pt.d_o2_eff_z_m2_per_s) / d_dry for pt in sweep_obj.points], dtype=float
        )
        ecsa = np.asarray([float(pt.active_pt_ratio) for pt in sweep_obj.points], dtype=float)
        rounded = np.round(cl_s, 10)
        uniq, counts = np.unique(rounded, return_counts=True)
        max_gap = float(np.max(np.diff(uniq))) if uniq.size > 1 else 0.0
        top_idx = int(np.argmax(counts))
        dup_mask = rounded == uniq[top_idx]
        return {
            "n_global_targets": len(sweep_obj.points),
            "n_distinct_cl_abscissas": int(uniq.size),
            "max_cl_abscissa_gap": round(max_gap, 8),
            "max_dup_cl_abscissa": round(float(uniq[top_idx]), 8),
            "n_dup_states_at_abscissa": int(counts[top_idx]),
            "dup_d_rel_min": round(float(np.min(d_rel[dup_mask])), 8),
            "dup_d_rel_max": round(float(np.max(d_rel[dup_mask])), 8),
            "dup_ecsa_min": round(float(np.min(ecsa[dup_mask])), 8),
            "dup_ecsa_max": round(float(np.max(ecsa[dup_mask])), 8),
        }

    for z_label, sw_obj in (("Z4_baseline_61", sweep_z4), ("Z6_baseline_61", sweep_z6)):
        summ = _summarize_sweep_cl_abscissas(sw_obj)
        sampling_rows.append(
            {
                "audit_section": "schedule_summary",
                "label": z_label,
                "n_proj_grid": 101,
                **summ,
            }
        )

    warm_ov = {"macro.lambda_init": 4.0, "macro.t_init": 265.15, "macro.t_ambient": 265.15}
    warm_proto = ConstantCurrent(2000.0)
    density_schedules: list[tuple[str, tuple[float, ...]]] = [
        ("warm_z6_15pt", SAT_LEVELS_SPARSE_15),
        ("warm_z6_61pt", SAT_LEVELS_DENSE),
        ("warm_z6_121pt", _subdivide_schedule(SAT_LEVELS_DENSE, 2)),
        ("warm_z6_241pt", _subdivide_schedule(SAT_LEVELS_DENSE, 4)),
        ("warm_z6_481pt", _subdivide_schedule(SAT_LEVELS_DENSE, 8)),
    ]
    for d_lbl, d_sched in density_schedules:
        if d_lbl == "warm_z6_61pt":
            sw_cur = sweep_z6
            r_off_cur = results["thermal_m8c_z6"]["res_off"]
        else:
            b_cur, sw_cur = _build_strict_parity_offline_bundle(
                net_z6, temperature_k=253.15, sat_levels=d_sched, n_grid=101, return_sweep=True
            )
            r_off_cur = solve_macro(
                preset,
                t_end_s=95.0,
                overrides=warm_ov,
                protocol=warm_proto,
                solver_options=opts,
                cathode_cl_mpl_closures=b_cur.closures,
            )
        summ = _summarize_sweep_cl_abscissas(sw_cur)
        rmse_d, max_d, int_d, max_u_d, tc_d = _voltage_discrepancy_detailed_mv(r_off_cur, m_warm_on)
        sampling_rows.append(
            {
                "audit_section": "warm_start_density_sweep",
                "label": d_lbl,
                "n_proj_grid": 101,
                **summ,
                "status_offline": r_off_cur.termination.status,
                "t_offline_s": round(float(r_off_cur.termination.time_s), 5),
                "dt_online_minus_offline_s": round(
                    float(m_warm_on.termination.time_s - r_off_cur.termination.time_s), 5
                ),
                "t_common_s": round(tc_d, 5),
                "voltage_rmse_mv": round(rmse_d, 4),
                "integral_rmse_mv": round(int_d, 4),
                "max_dv_sampled_mv": round(max_d, 4),
                "max_dv_union_mv": round(max_u_d, 4),
            }
        )

    # Controlled Gibbs-Thomson temperature replay across all evaluations of thermal_m8c_z6
    coupler_gt = OnlineMacroMicroCoupler(
        MacroModel(preset, overrides=warm_ov, protocol=warm_proto),
        net_z6,
        coupling_config=online_cfg,
        solver_options=opts,
    )
    orig_assign = coupler_gt._assign_slice_saturations
    gt_stats = {"n_evals": 0, "max_ice_diff": 0.0, "max_liq_diff": 0.0}

    def _audited_assign(t_slice, s_l_slice, s_i_slice):
        s_l_253, s_i_253 = orig_assign(np.full_like(t_slice, 253.15), s_l_slice, s_i_slice)
        s_l_act, s_i_act = orig_assign(t_slice, s_l_slice, s_i_slice)
        gt_stats["n_evals"] += 1
        gt_stats["max_liq_diff"] = max(
            gt_stats["max_liq_diff"], float(np.max(np.abs(s_l_act - s_l_253)))
        )
        gt_stats["max_ice_diff"] = max(
            gt_stats["max_ice_diff"], float(np.max(np.abs(s_i_act - s_i_253)))
        )
        return s_l_act, s_i_act

    coupler_gt._assign_slice_saturations = _audited_assign  # type: ignore[method-assign]
    res_gt_replay = coupler_gt.run(t_end_s=95.0)
    sampling_rows.append(
        {
            "audit_section": "warm_start_gt_temp_replay",
            "label": "thermal_m8c_z6_vs_253.15K",
            "n_evals": gt_stats["n_evals"],
            "max_abs_pore_ice_diff": gt_stats["max_ice_diff"],
            "max_abs_pore_liq_diff": gt_stats["max_liq_diff"],
            "max_gt_unfrozen": float(res_gt_replay.max_gt_unfrozen_fraction),
        }
    )

    # Fig. 6c 1% crossing comparison: counterfactual online-ice, resampled offline, native offline nodes
    res_warm_off = results["thermal_m8c_z6"]["res_off"]
    t_off_native = np.asarray(res_warm_off.times_s, dtype=float)
    s_tot_off_native = (
        res_warm_off.fields["s_i_all"][:, ccl_warm[-1]]
        + res_warm_off.fields["s_l_all"][:, ccl_warm[-1]]
    )
    lookup_z6 = bundle_z6.tabulated["gas.effective_diffusivity_factor"]
    d_off_native = np.asarray(
        [float(lookup_z6(float(np.clip(v, 0.0, 1.0)))) for v in s_tot_off_native], dtype=float
    )
    t_cross_native = lookup_cutoff_time_s(t_off_native, d_off_native)
    sa_warm = slice_audit["thermal_m8c_z6"]
    t_cross_resampled = lookup_cutoff_time_s(sa_warm["time_s"], sa_warm["d_offline_actual_iface"])
    t_cross_counterfactual = lookup_cutoff_time_s(sa_warm["time_s"], sa_warm["d_offline_iface"])
    valid_resamp = sa_warm["d_offline_actual_iface"][np.isfinite(sa_warm["d_offline_actual_iface"])]
    sampling_rows.append(
        {
            "audit_section": "warm_start_fig6c_crossing",
            "label": "thermal_m8c_z6_1pct_crossings",
            "t_cross_counterfactual_s": round(t_cross_counterfactual, 5),
            "t_cross_resampled_online_grid_s": round(t_cross_resampled, 5),
            "t_cross_native_offline_nodes_s": round(t_cross_native, 5),
            "min_d_resampled_online_grid": f"{float(np.min(valid_resamp)):.6e}",
            "min_d_native_offline_nodes": f"{float(np.min(d_off_native)):.6e}",
            "t_offline_s": round(float(res_warm_off.termination.time_s), 5),
        }
    )

    sampling_fieldnames: list[str] = []
    for row in sampling_rows:
        for k in row:
            if k not in sampling_fieldnames:
                sampling_fieldnames.append(k)
    sampling_csv = out_png.with_name(f"{out_png.stem}_sampling_audit.csv")
    with sampling_csv.open("w", newline="", encoding="utf-8") as f:
        sw = csv.DictWriter(f, fieldnames=sampling_fieldnames)
        sw.writeheader()
        for row in sampling_rows:
            sw.writerow({k: row.get(k, "") for k in sampling_fieldnames})

    write_metrics_csv(out_csv, csv_rows)

    out_audit = out_png.with_name(f"{out_png.stem}_slice_audit.csv")
    audit_columns = [c for c in next(iter(slice_audit.values())) if c != "time_s"]
    with out_audit.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "time_s", *audit_columns])
        writer.writeheader()
        for case_key, series in slice_audit.items():
            for i, t_i in enumerate(series["time_s"]):
                writer.writerow(
                    {
                        "case": case_key,
                        "time_s": round(float(t_i), 4),
                        **{c: float(series[c][i]) for c in audit_columns},
                    }
                )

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
        lw=1.35,
        label=f"Offline Mode A ({r_off_a.termination.time_s:.1f} s)",
    )
    r_loc_a = ca["res_loc"]
    ax_a.plot(
        r_loc_a.times_s,
        r_loc_a.scalars["voltage_v"],
        color=NATURE_PALETTE["teal_open"],
        linestyle="-.",
        lw=1.35,
        label=f"Localized slice parity ({r_loc_a.termination.time_s:.1f} s)",
    )
    ax_a.plot(
        r_on_a.times_s,
        r_on_a.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.65,
        label=f"Online Picard 3D ({r_on_a.termination.time_s:.1f} s)",
    )
    dt_loc_a = float(ca["dt_loc_s"])
    loc_verb = "overpredicts" if dt_loc_a < 0.0 else "underpredicts"
    ax_a.annotate(
        f"Localized parity\n{loc_verb} {abs(dt_loc_a):.1f} s",
        xy=(float(r_loc_a.termination.time_s), 0.315),
        xytext=(33.5, 0.455),
        fontsize=5.4,
        color=NATURE_PALETTE["teal_open"],
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["teal_open"], "lw": 0.85},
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

    def _short_status(st: str) -> str:
        return "VC" if "voltage" in st else ("PB" if "blockage" in st else st)

    ax_b.plot(
        r_off_b.times_s,
        r_off_b.scalars["voltage_v"],
        color=NATURE_PALETTE["vermilion"],
        linestyle="--",
        lw=1.45,
        label=(
            f"Offline Mode A ({r_off_b.termination.time_s:.1f} s, "
            f"{_short_status(r_off_b.termination.status)})"
        ),
    )
    ax_b.plot(
        cb["res_loc"].times_s,
        cb["res_loc"].scalars["voltage_v"],
        color=NATURE_PALETTE["teal_open"],
        linestyle=":",
        lw=1.35,
        label=(
            f"Localized slice parity ({cb['res_loc'].termination.time_s:.1f} s, "
            f"{_short_status(cb['res_loc'].termination.status)})"
        ),
    )
    ax_b.plot(
        r_on_b.times_s,
        r_on_b.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.65,
        label=(
            f"Online Picard 3D ({r_on_b.termination.time_s:.1f} s, "
            f"{_short_status(r_on_b.termination.status)})"
        ),
    )
    idx_pk = int(np.argmax(np.abs(v_on_b - v_off_b)))
    flip_note = (
        f"\n({_short_status(r_off_b.termination.status)} vs. {_short_status(r_on_b.termination.status)} flip)"
        if bool(cb["mode_flip"])
        else f"\n(RMSE {float(cb['rmse_mv']):.1f} mV)"
    )
    ax_b.annotate(
        f"max |ΔV| = {float(cb['max_dv_mv']):.0f} mV{flip_note}",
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
        r"Warm start model comparison ($T_0 = -8\ ^\circ$C, $Z = 6$)",
        fontsize=7.0,
        loc="left",
        pad=4.0,
    )
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="lower left", fontsize=5.1, frameon=False, handlelength=1.7, labelspacing=0.25)

    # ------------------------------------------------------------------
    # Panel c: Mechanistic slice-level audit (Online 3D non-local vs Offline local)
    # ------------------------------------------------------------------
    series_b = slice_audit["thermal_m8c_z6"]
    t_c = series_b["time_s"]
    si_ccl = np.column_stack([series_b["si_mem"], series_b["si_iface"]])
    d_on_rel = np.column_stack([series_b["d_online_mem"], series_b["d_online_iface"]])
    d_off_mem = series_b["d_offline_mem"]
    d_off_mpl = series_b["d_offline_iface"]
    t_shadow, shadow_label, d_online_shadow = shadowing_annotation(
        t_c, si_ccl[:, 0], d_on_rel[:, 0], d_off_mem
    )
    t_cutoff, cutoff_label = cutoff_annotation(t_c, d_off_mpl, series_b["temp_iface_c"])
    print(
        f"Panel c audit: shadowing at t = {t_shadow:.1f} s ({shadow_label.splitlines()[-1]}), "
        f"lookup cutoff at t = {t_cutoff:.1f} s ({cutoff_label.splitlines()[-1]})"
    )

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
        label="MEM-side CL — Mode A lookup (online $s_i$)",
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
        label="MPL-side CL — Mode A lookup (online $s_i$)",
    )
    ax_c.plot(
        t_c,
        series_b["d_offline_actual_iface"],
        color=NATURE_PALETTE["amber"],
        linestyle=":",
        lw=1.2,
        alpha=0.9,
        label="MPL-side CL — actual offline ($s_i + s_l$)",
    )
    ax_c.annotate(
        shadow_label,
        xy=(t_shadow, d_online_shadow),
        xytext=(15.5, 0.40),
        fontsize=4.9,
        color=NATURE_PALETTE["blue_main"],
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["blue_main"], "lw": 0.75},
    )
    ax_c.annotate(
        cutoff_label,
        xy=(t_cutoff, 0.015),
        xytext=(24.0, 0.13),
        fontsize=5.1,
        color=NATURE_PALETTE["vermilion"],
        ha="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["vermilion"], "lw": 0.75},
    )
    ax_c.set_xlim(0.0, 80.0)
    ax_c.set_ylim(-0.03, 1.08)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel(r"Normalized slice $D_{\mathrm{O_2}}/D_{\mathrm{dry}}$")
    ax_c.set_title(
        rf"Cell-local offline vs. non-local 3D slice feedback ($\Delta s_i = {float(cb['max_dsi']):.2f}$)",
        fontsize=6.9,
        loc="left",
        pad=4.0,
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_c.legend(
        loc="upper right",
        fontsize=4.6,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        handlelength=1.45,
        labelspacing=0.20,
    )

    # ------------------------------------------------------------------
    # Panel d: Grouped runtime-bias summary (Mode A offline vs. localized parity)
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
    dts_off = [float(results[k]["dt_s"]) for k in ordered_keys]
    dts_loc = [float(results[k]["dt_loc_s"]) for k in ordered_keys]
    max_dvs_off = [float(results[k]["max_dv_mv"]) for k in ordered_keys]
    y_pos = np.arange(len(ordered_keys))
    bar_h = 0.34

    ax_d.axvline(0.0, color=NATURE_PALETTE["charcoal"], lw=0.85, zorder=2)
    ax_d.barh(
        y_pos - 0.5 * bar_h,
        dts_off,
        height=bar_h,
        color=NATURE_PALETTE["vermilion"],
        alpha=0.88,
        edgecolor="none",
        zorder=3,
        label=r"$t_{\mathrm{online}} - t_{\mathrm{Mode\ A}}$",
    )
    ax_d.barh(
        y_pos + 0.5 * bar_h,
        dts_loc,
        height=bar_h,
        color=NATURE_PALETTE["teal_open"],
        alpha=0.90,
        edgecolor="none",
        zorder=3,
        label=r"$t_{\mathrm{online}} - t_{\mathrm{local\ slice}}$",
    )
    for yi, dt_o, dt_l, mdv in zip(y_pos, dts_off, dts_loc, max_dvs_off, strict=True):
        txt_o = f"{dt_o:+.1f} s ({mdv:.0f} mV)"
        x_o = max(dt_o, 0.0) + 0.22
        ax_d.text(
            x_o,
            yi - 0.5 * bar_h,
            txt_o,
            ha="left",
            va="center",
            fontsize=4.9,
            color=NATURE_PALETTE["vermilion"],
            fontweight="bold",
        )
        if abs(dt_l) >= 0.05:
            txt_l = f"{dt_l:+.1f} s"
            if dt_l < -1.5:
                ax_d.text(
                    dt_l - 0.18,
                    yi + 0.5 * bar_h,
                    txt_l,
                    ha="right",
                    va="center",
                    fontsize=4.9,
                    color=NATURE_PALETTE["teal_open"],
                    fontweight="bold",
                )
            else:
                ax_d.text(
                    max(dt_l, 0.0) + 0.22,
                    yi + 0.5 * bar_h,
                    txt_l,
                    ha="left",
                    va="center",
                    fontsize=4.9,
                    color=NATURE_PALETTE["teal_open"],
                    fontweight="bold",
                )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(labels_d, fontsize=5.8)
    ax_d.invert_yaxis()
    min_x = min(min(dts_off), min(dts_loc), -2.0) - 2.3
    max_x = max(max(dts_off), max(dts_loc), 1.5) + 4.3
    ax_d.set_xlim(min_x, max_x)
    ax_d.set_xlabel(r"Runtime difference $t_{\mathrm{online}} - t_{\mathrm{candidate}}$ (s)")
    ax_d.set_title(
        "Runtime bias: Mode A offline vs. localized parity",
        fontsize=6.9,
        loc="left",
        pad=4.0,
    )
    ax_d.grid(True, axis="x", linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_d.legend(loc="lower left", fontsize=4.9, frameon=False, handlelength=1.4)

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
    print(f"Saved: {out_audit}")


if __name__ == "__main__":
    main()
