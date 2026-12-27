"""Generate Nature-style offline-bridge vs. online-Picard divergence figure (Fig. 13).

Quantifies under strictly matched microscale closures (``throat_plugging``,
``bosanquet_restricted``, ``volume_saturation``, ``use_gibbs_thomson=True``,
``relative_to_dry`` calibration, dense 15-point Mode A sweep) when one-way
cell-local offline PCHIP homogenization breaks down relative to in-time-step
two-way Picard coupling:

- a: Stepped-load cold start on low-connectivity CL (Z = 4, 0.10 -> 0.30 A cm^-2
  at t = 20 s, -20 degC), showing the runtime overprediction of the offline
  lookup table.
- b: Non-uniform spatial freezing with self-heating (T_0 = -8 degC, 0.20 A cm^-2,
  lambda_0 = 4.0) against an offline table homogenized at -20 degC, exposing the
  voltage discrepancy and termination-mode flip.
- c: Mechanistic slice-level audit (from panel b) comparing actual 3D non-local
  online diffusivity against cell-local offline evaluation on identical slice ice
  saturations, isolating upstream dead-cluster shadowing and dynamic Gibbs-Thomson
  pore selectivity.
- d: Summary of sign-reversing offline runtime bias (t_online - t_offline) and peak
  voltage error across six variable-load, connectivity, and thermal-shift regimes.

Source data are written next to the figure: ``<stem>_metrics.csv`` holds the
per-regime run times and voltage errors, and ``<stem>_slice_audit.csv`` holds the
panel c time series (slice ice saturations, in-step and cell-local diffusivities,
and temperatures). The panel c annotations are evaluated from these series.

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
    OnlineMacroMicroCoupler,
    homogenize_effective_properties,
    pava_isotonic,
    run_online_coupled_cold_start,
    to_macro_closures,
)
from pemfrost.core import ops
from pemfrost.core.tabulated import Tabulated1D
from pemfrost.macro import (
    ConstantCurrent,
    LayerStack,
    MacroModel,
    PiecewiseProfile,
    SolverOptions,
    solve_macro,
)
from pemfrost.micro import build_cl_mpl_composite, run_mode_a_sweep
from pemfrost.physics.constants import P_ATM
from pemfrost.physics.transport import d_o2_power_law_huo2019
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
    """Build a dense Mode A offline PCHIP bundle matching pressure, beta_ice, and d_mol_o2."""
    sweep = run_mode_a_sweep(
        network,
        sat_levels=SAT_LEVELS_DENSE,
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
    table = homogenize_effective_properties(sweep, saturation_basis="cl", n_grid=51)
    return to_macro_closures(table, diffusivity_mode="relative_to_dry", include_capillary=False)


def _build_local_allocator_closures(
    network,
    preset: str,
    online_cfg: OnlineCouplingConfig,
    *,
    temperature_k: float = 253.15,
    min_diffusivity_factor: float = 1.0e-5,
    min_ecsa_factor: float = 1.0e-4,
) -> tuple[dict[str, object], Tabulated1D]:
    """Build a cell-local 1D lookup using the exact online allocator under uniform CL saturation.

    Isolates spatial non-locality by sharing the identical large-pore-first allocator,
    Dirichlet decomposition, pressure, ``beta_ice``, and ``d_mol_o2`` with online coupling.
    """
    model = MacroModel(preset, overrides={"macro.lambda_init": 2.9})
    coupler = OnlineMacroMicroCoupler(model, network, coupling_config=online_cfg)
    sm = coupler.slice_map
    s_grid = np.linspace(0.0, 0.98, 25)
    t_vec = np.full(sm.n_slices, temperature_k, dtype=float)
    p_vec = np.full(sm.n_slices, P_ATM, dtype=float)
    sl_vec = np.zeros(sm.n_slices, dtype=float)
    eta_vec = np.full(sm.n_ccl_slices, -0.45, dtype=float)

    d_vals = np.zeros_like(s_grid)
    f_vals = np.zeros_like(s_grid)
    d_dry = 0.0
    for idx, s_val in enumerate(s_grid):
        si_vec = np.zeros(sm.n_slices, dtype=float)
        si_vec[: sm.n_ccl_slices] = float(s_val)
        _, f_raw, d_glob, _, _ = coupler._evaluate_micro_raw(
            t_slice=t_vec,
            p_slice=p_vec,
            s_l_slice=sl_vec,
            s_i_slice=si_vec,
            eta_ccl_slice=eta_vec,
            c_o2_gdl_mpl=10.0,
            solve_reactive=False,
        )
        if idx == 0:
            d_dry = max(float(d_glob), 1e-30)
        d_vals[idx] = float(d_glob) / d_dry
        f_vals[idx] = float(np.mean(f_raw))

    y_d = np.maximum(pava_isotonic(d_vals, increasing=False), min_diffusivity_factor)
    y_f = np.clip(pava_isotonic(f_vals, increasing=False), min_ecsa_factor, 1.0)
    tab_d = Tabulated1D(
        x=s_grid, y=y_d, interp="pchip", extrapolate="clamp", name="local_alloc_d"
    )
    tab_f = Tabulated1D(
        x=s_grid, y=y_f, interp="pchip", extrapolate="clamp", name="local_alloc_ecsa"
    )

    def _d_fn(eps, s_l, s_i, r_pore_m=None, params=None):
        s_tot = ops.clip(ops.maximum(s_l, 0.0) + ops.maximum(s_i, 0.0), 0.0, 1.0)
        return ops.power(ops.smooth_pos(eps, 1.0e-6), 1.5) * ops.maximum(
            tab_d(s_tot), min_diffusivity_factor
        )

    def _f_fn(s_i, s_l=0.0, params=None):
        s_clamped = ops.clip(ops.maximum(s_i, 0.0), 0.0, 1.0)
        return ops.clip(tab_f(s_clamped), min_ecsa_factor, 1.0)

    return (
        {
            "gas.effective_diffusivity_factor": _d_fn,
            "electrochem.ecsa_availability": _f_fn,
        },
        tab_d,
    )


def _voltage_discrepancy_mv(res_off, res_on) -> tuple[float, float]:
    """Return (RMSE_mV, max_abs_dV_mV) over the common pre-termination time domain."""
    t_common = min(float(res_off.times_s[-1]), float(res_on.times_s[-1]))
    tg = np.linspace(0.0, t_common, 250)
    v_off = np.interp(tg, res_off.times_s, res_off.scalars["voltage_v"])
    v_on = np.interp(tg, res_on.times_s, res_on.scalars["voltage_v"])
    diff_mv = np.abs(v_off - v_on) * 1.0e3
    return float(np.sqrt(np.mean(diff_mv**2))), float(np.max(diff_mv))


# A cell-local lookup at or below this fraction of its dry value is treated as cut off.
LOOKUP_CUTOFF_FRACTION = 0.01
# A slice with ice saturation below this value counts as ice-free.
ICE_FREE_SATURATION = 0.01

METRICS_FIELDNAMES: tuple[str, ...] = (
    "case",
    "t_offline_s",
    "status_offline",
    "t_local_alloc_s",
    "status_local_alloc",
    "t_online_s",
    "status_online",
    "dt_online_minus_offline_s",
    "dt_online_minus_local_alloc_s",
    "voltage_rmse_mv",
    "rmse_local_alloc_mv",
    "max_voltage_diff_mv",
    "max_ccl_ice_gradient",
    "mode_flip",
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
    """Return ``(time_s, label, online_fraction)`` of the dead-cluster shadowing annotation."""
    t_gap = shadowing_time_s(time_s, ice_saturation, online_fraction, lookup_fraction)
    if not np.isfinite(t_gap):
        raise ValueError(
            "No output time shows a positive lookup-minus-network diffusivity gap of "
            "an ice-free slice, so the panel c shadowing annotation has no basis in the data."
        )
    return (
        t_gap,
        "Dead-cluster\nshadowing\n"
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

    print("1. Building composite CL+MPL networks (Z = 6 and Z = 4, 30 um MPL) and parity tables...")
    net_z6 = build_cl_mpl_composite(
        n_pores_cl=350, n_pores_mpl=500, mpl_thickness_m=30.0e-6, mean_coordination=6.0, seed=42
    )
    net_z4 = build_cl_mpl_composite(
        n_pores_cl=350, n_pores_mpl=500, mpl_thickness_m=30.0e-6, mean_coordination=4.0, seed=42
    )
    bundle_z6 = _build_strict_parity_offline_bundle(net_z6, temperature_k=253.15)
    bundle_z4 = _build_strict_parity_offline_bundle(net_z4, temperature_k=253.15)
    local_z6, _ = _build_local_allocator_closures(net_z6, preset, online_cfg, temperature_k=253.15)
    local_z4, _ = _build_local_allocator_closures(net_z4, preset, online_cfg, temperature_k=253.15)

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

    print("2. Running cathode-scoped Mode A offline, local-allocator, and online Picard triplets...")
    local_map = {id(net_z6): local_z6, id(net_z4): local_z4}
    for key, label, net, bundle, proto, ov, t_end in case_specs:
        res_off = solve_macro(
            preset,
            t_end_s=t_end,
            overrides=ov,
            cathode_cl_mpl_closures=bundle.closures,
            protocol=proto,
            solver_options=opts,
        )
        res_loc = solve_macro(
            preset,
            t_end_s=t_end,
            overrides=ov,
            cathode_cl_mpl_closures=local_map[id(net)],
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
        rmse_loc_mv, _ = _voltage_discrepancy_mv(res_loc, m_on)
        ccl = list(res_on.slice_map.ccl_cell_indices)
        si_ccl = m_on.fields["s_i_all"][:, ccl]
        max_dsi = float(np.max(np.max(si_ccl, axis=1) - np.min(si_ccl, axis=1)))

        # Panel c time series: in-step slice diffusivities, counterfactual lookup on online state,
        # and actual applied lookup along the offline trajectory (using s_i + s_l).
        lookup = bundle.tabulated["gas.effective_diffusivity_factor"]
        d_on_rel = res_on.d_o2_rel_history[:, : len(ccl)] / np.maximum(
            res_on.d_o2_rel_history[0, : len(ccl)], 1.0e-12
        )
        t_on = np.asarray(m_on.times_s, dtype=float)
        t_off = np.asarray(res_off.times_s, dtype=float)
        s_tot_off_iface = res_off.fields["s_i_all"][:, ccl[-1]] + res_off.fields["s_l_all"][:, ccl[-1]]
        d_off_actual_iface_raw = np.asarray(
            [float(lookup(float(np.clip(v, 0.0, 1.0)))) for v in s_tot_off_iface], dtype=float
        )
        d_off_actual_on_grid = np.interp(
            t_on, t_off, d_off_actual_iface_raw, right=float(d_off_actual_iface_raw[-1])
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
        mode_flip = res_off.termination.status != m_on.termination.status

        results[key] = {
            "label": label,
            "res_off": res_off,
            "res_loc": res_loc,
            "res_on": res_on,
            "bundle": bundle,
            "dt_s": dt_s,
            "dt_loc_s": dt_loc_s,
            "rmse_mv": rmse_mv,
            "rmse_loc_mv": rmse_loc_mv,
            "max_dv_mv": max_dv_mv,
            "max_dsi": max_dsi,
            "mode_flip": mode_flip,
        }
        csv_rows.append(
            {
                "case": key,
                "t_offline_s": round(float(res_off.termination.time_s), 2),
                "status_offline": res_off.termination.status,
                "t_local_alloc_s": round(float(res_loc.termination.time_s), 2),
                "status_local_alloc": res_loc.termination.status,
                "t_online_s": round(float(m_on.termination.time_s), 2),
                "status_online": m_on.termination.status,
                "dt_online_minus_offline_s": round(dt_s, 2),
                "dt_online_minus_local_alloc_s": round(dt_loc_s, 2),
                "voltage_rmse_mv": round(rmse_mv, 2),
                "rmse_local_alloc_mv": round(rmse_loc_mv, 2),
                "max_voltage_diff_mv": round(max_dv_mv, 2),
                "max_ccl_ice_gradient": round(max_dsi, 4),
                "mode_flip": mode_flip,
            }
        )
        print(
            f"   {key:18s}: off={res_off.termination.time_s:5.2f}s ({res_off.termination.status:18s}) | "
            f"loc={res_loc.termination.time_s:5.2f}s | "
            f"on={m_on.termination.time_s:5.2f}s ({m_on.termination.status:18s}) | "
            f"dt={dt_s:+5.2f}s | RMSE={rmse_mv:4.1f}mV | maxdV={max_dv_mv:5.1f}mV"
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

    # Grid-refinement robustness check (26-cell graded CL stack) on the two mode-reversal cases
    print("3. Running 26-cell graded-CL grid refinement check on mode-reversal cases...")
    base_stack = LayerStack.huo2019_mea()
    from dataclasses import replace

    graded_layers = [
        replace(ly, n_cells=4, grading="to_right", grading_ratio=2.5)
        if ly.name in ("a_cl", "c_cl")
        else (replace(ly, n_cells=3) if ly.name in ("a_mpl", "c_mpl", "mem") else ly)
        for ly in base_stack.layers
    ]
    graded_stack = LayerStack(graded_layers)
    grid_rows: list[dict[str, object]] = []
    for g_key, net_g, bundle_g, proto_g, ov_g, t_end_g in (
        ("step_005_025_z4", net_z4, bundle_z4, step_low_high, {"macro.lambda_init": 2.9}, 80.0),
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
        grid_rows.append(
            {
                "case": g_key,
                "n_cells": graded_stack.n_cells,
                "t_offline_s": round(float(r_off_g.termination.time_s), 2),
                "status_offline": r_off_g.termination.status,
                "t_online_s": round(float(r_on_g.termination.time_s), 2),
                "status_online": r_on_g.termination.status,
                "dt_online_minus_offline_s": round(
                    float(r_on_g.termination.time_s - r_off_g.termination.time_s), 2
                ),
                "mode_flip": r_off_g.termination.status != r_on_g.termination.status,
            }
        )
        print(
            f"   [grid {graded_stack.n_cells} cells] {g_key}: "
            f"off={r_off_g.termination.time_s:.2f}s ({r_off_g.termination.status}) | "
            f"on={r_on_g.termination.time_s:.2f}s ({r_on_g.termination.status})"
        )
    grid_csv = out_png.with_name(f"{out_png.stem}_grid_check.csv")
    with grid_csv.open("w", newline="", encoding="utf-8") as f:
        gw = csv.DictWriter(f, fieldnames=list(grid_rows[0].keys()))
        gw.writeheader()
        gw.writerows(grid_rows)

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
        label=f"Offline Mode A table ({r_off_b.termination.time_s:.1f} s, VC)",
    )
    ax_b.plot(
        cb["res_loc"].times_s,
        cb["res_loc"].scalars["voltage_v"],
        color=NATURE_PALETTE["teal_open"],
        linestyle=":",
        lw=1.35,
        label=f"Local-allocator table ({cb['res_loc'].termination.time_s:.1f} s)",
    )
    ax_b.plot(
        r_on_b.times_s,
        r_on_b.scalars["voltage_v"],
        color=NATURE_PALETTE["blue_main"],
        linestyle="-",
        lw=1.65,
        label=f"Online Picard 3D ({r_on_b.termination.time_s:.1f} s, PB)",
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
        r"Warm start & occupancy-path divergence ($T_0 = -8\ ^\circ$C)",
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
        xytext=(15.5, 0.72),
        fontsize=4.8,
        color=NATURE_PALETTE["blue_main"],
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": NATURE_PALETTE["blue_main"], "lw": 0.75},
    )
    ax_c.annotate(
        cutoff_label,
        xy=(t_cutoff, 0.015),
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
    x_span = max(2.8, max(abs(v) for v in dts_d) + 1.2)
    ax_d.set_xlim(-x_span, x_span + 2.4)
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
    print(f"Saved: {out_audit}")


if __name__ == "__main__":
    main()
