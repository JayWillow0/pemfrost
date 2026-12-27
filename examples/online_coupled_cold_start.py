"""Run and plot online two-way micro-macro cold-start coupling vs. uncoupled and offline bridge.

Compares four multiscale coupling levels on the -20 degC, 0.1 A cm^-2, lambda_0 = 2.9
cold-start benchmark (Tajiri et al. 2007 Fig. 9 / Huo et al. 2019 Fig. 5a):

1. Uncoupled 1D macroscale model (Bruggeman diffusivity + Eq. 6 ECSA).
2. Offline one-way bridge (Mode A homogenization -> smooth C1 PCHIP closures).
3. Online event-triggered explicit operator splitting with under-relaxation.
4. Online in-time-step Picard tight coupling (fixed-point convergence per step).

Usage
-----
    .venv/bin/python examples/online_coupled_cold_start.py
    .venv/bin/python examples/online_coupled_cold_start.py --n-cl 600 --n-mpl 900 --pdf --svg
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
from pemfrost.diagnostics import audit_conservation
from pemfrost.macro import ConstantCurrent, SolverOptions, solve_macro
from pemfrost.micro import build_cl_mpl_composite, export_vtp, run_mode_a_sweep
from pemfrost.physics.constants import P_ATM
from pemfrost.physics.transport import d_o2_power_law_huo2019
from pemfrost.viz import plot_online_coupling_comparison, render_dynamic_evolution_png


def _snapshot_audit_rows(res) -> list[dict[str, object]]:
    """Per-snapshot state of the catalyst layer behind the tube-rendering figure.

    Ice saturation, pore accessibility, and O2 concentration are pore-volume-weighted
    over all CL pores. Half-layer Pt activity is Pt-area-weighted over the
    membrane-side and interface-side halves of the CL, consistent with
    ``active_pt_ratio`` and the slice ``f_ecsa`` feedback. The diffusivity refers to
    the whole CL + MPL network and is normalized by the first snapshot.
    """
    net = res.network
    in_cl = net.region_id == net.region_names.index("CL")
    edges = np.asarray(res.slice_map.slice_z_edges_m, dtype=float)
    z_mid = 0.5 * (edges[0] + edges[int(np.sum(res.slice_map.slice_is_cl))])
    z = net.pore_coords[:, 2]
    vol_all = np.asarray(net.pore_volume, dtype=float)
    vol_cl = vol_all[in_cl]
    v_cl = float(np.sum(vol_cl))
    pt_area = np.asarray(net.pore_props["pt_area_m2"], dtype=float)
    near_membrane = in_cl & (z < z_mid)
    near_interface = in_cl & (z >= z_mid)
    pt_mem = pt_area[near_membrane]
    pt_iface = pt_area[near_interface]
    w_pt_mem = float(np.sum(pt_mem))
    w_pt_iface = float(np.sum(pt_iface))
    d_dry: float | None = None
    rows: list[dict[str, object]] = []
    for t_key in sorted(res.snapshots):
        snap = res.snapshots[t_key]
        percolation = snap.transport.percolation
        state = np.asarray(percolation.pore_state)[in_cl]
        activity = np.asarray(percolation.pore_pt_activity, dtype=float)
        c_o2 = np.asarray(snap.c_o2_pore, dtype=float) / max(float(snap.c_o2_gdl_mol_per_m3), 1e-30)
        d_raw = float(snap.transport.relative_diffusivity)
        if d_dry is None:
            d_dry = d_raw
        c_o2_cl = c_o2[in_cl]
        finite_cl = np.isfinite(c_o2_cl)
        v_fin = float(np.sum(vol_cl[finite_cl]))
        acc_cl = (state == 0) & finite_cl
        v_acc = float(np.sum(vol_cl[acc_cl]))
        s_l_arr = (
            np.asarray(snap.s_l_pore, dtype=float)[in_cl]
            if hasattr(snap, "s_l_pore") and snap.s_l_pore is not None
            else np.zeros_like(vol_cl)
        )
        s_i_arr = np.asarray(snap.s_i_pore, dtype=float)[in_cl]
        gas_vol_cl = vol_cl * np.maximum(1.0 - s_i_arr - s_l_arr, 0.0)
        v_acc_gas = float(np.sum(gas_vol_cl[acc_cl]))
        pt_rem_tot = float(np.sum(pt_area[in_cl] * activity[in_cl]))
        pt_rem_mem = float(np.sum(pt_mem * activity[near_membrane]))
        rows.append(
            {
                "time_s": round(float(snap.time_s), 4),
                "cl_ice_saturation": float(np.sum(vol_cl * s_i_arr) / v_cl),
                "cl_volume_fraction_accessible": float(np.sum(vol_cl[state == 0]) / v_cl),
                "cl_volume_fraction_plugged": float(np.sum(vol_cl[state == 1]) / v_cl),
                "cl_volume_fraction_isolated": float(np.sum(vol_cl[state == 2]) / v_cl),
                "network_percolating_gas_fraction": float(percolation.percolating_gas_fraction),
                "active_pt_ratio": float(percolation.active_pt_ratio),
                "pt_loss_plugged": float(percolation.pt_loss_plugged),
                "pt_loss_isolated": float(percolation.pt_loss_inaccessible),
                "pt_activity_membrane_side": (
                    float(pt_rem_mem / w_pt_mem) if w_pt_mem > 0.0 else 0.0
                ),
                "pt_activity_interface_side": (
                    float(np.sum(pt_iface * activity[near_interface]) / w_pt_iface)
                    if w_pt_iface > 0.0
                    else 0.0
                ),
                "pt_share_of_remaining_membrane_side": (
                    float(pt_rem_mem / pt_rem_tot) if pt_rem_tot > 0.0 else float("nan")
                ),
                "cl_mean_o2_over_gdl": (
                    float(np.sum(vol_cl[finite_cl] * c_o2_cl[finite_cl]) / v_fin)
                    if v_fin > 0.0
                    else float("nan")
                ),
                "cl_accessible_pore_o2_over_gdl": (
                    float(np.sum(vol_cl[acc_cl] * c_o2_cl[acc_cl]) / v_acc)
                    if v_acc > 0.0
                    else float("nan")
                ),
                "cl_accessible_gas_o2_over_gdl": (
                    float(np.sum(gas_vol_cl[acc_cl] * c_o2_cl[acc_cl]) / v_acc_gas)
                    if v_acc_gas > 0.0
                    else float("nan")
                ),
                "network_relative_diffusivity": d_raw,
                "network_relative_diffusivity_to_dry": d_raw / max(d_dry, 1e-30),
            }
        )
    return rows


def _slice_history_rows(res) -> list[dict[str, object]]:
    """Through-plane slice histories of the coupled run behind panels b-d of the comparison figure.

    Slices are numbered from the membrane towards the GDL and ``is_cl`` marks the
    catalyst-layer slices. Diffusivities are normalized by the first value of each
    slice and of the whole network, respectively.
    """
    m = res.macro_result
    s_i = m.fields["s_i_all"][:, res.slice_map.coupled_cell_indices]
    d_rel = res.d_o2_rel_history / np.maximum(res.d_o2_rel_history[0], 1.0e-12)
    f_ecsa = res.f_ecsa_history
    d_global = np.asarray(res.micro_d_global_history, dtype=float)
    d_global = d_global / max(float(d_global[0]), 1.0e-30)
    is_cl = np.asarray(res.slice_map.slice_is_cl, dtype=bool)
    n_times = min(len(m.times_s), s_i.shape[0], d_rel.shape[0], f_ecsa.shape[0], d_global.size)
    rows: list[dict[str, object]] = []
    for i in range(n_times):
        row: dict[str, object] = {"time_s": round(float(m.times_s[i]), 4)}
        n_cl_seen = 0
        for j in range(len(is_cl)):
            row[f"s_i_slice_{j + 1}"] = float(s_i[i, j])
            row[f"d_rel_slice_{j + 1}"] = float(d_rel[i, j])
            row[f"slice_{j + 1}_is_cl"] = int(is_cl[j])
            if is_cl[j]:
                row[f"f_ecsa_slice_{j + 1}"] = float(f_ecsa[i, n_cl_seen])
                n_cl_seen += 1
        row["d_rel_global"] = float(d_global[i])
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run online two-way micro-macro cold-start coupling and render a Nature-style "
            "comparison figure against uncoupled and offline-bridged macro models."
        )
    )
    parser.add_argument("--n-cl", type=int, default=800, help="CL pores (default: 800).")
    parser.add_argument("--n-mpl", type=int, default=1200, help="MPL pores (default: 1200).")
    parser.add_argument("--seed", type=int, default=42, help="Micro network RNG seed.")
    parser.add_argument("--lambda-init", type=float, default=2.9, help="Initial membrane lambda.")
    parser.add_argument("--t-end", type=float, default=100.0, help="Max integration time [s].")
    parser.add_argument("--dt", type=float, default=1.0, help="Coupling macro step [s].")
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "07_online_coupled_comparison.png"

    preset = "tajiri2007_minus20c_calibrated"
    overrides = {"macro.lambda_init": args.lambda_init}
    protocol = ConstantCurrent(1000.0)
    opts = SolverOptions(dt_max_s=1.0)

    print(f"1. Building CL ({args.n_cl} pores) + MPL ({args.n_mpl} pores) composite network...")
    net = build_cl_mpl_composite(
        n_pores_cl=args.n_cl,
        n_pores_mpl=args.n_mpl,
        mpl_thickness_m=30.0e-6,
        seed=args.seed,
    )

    print("2. Running uncoupled 1D macroscale baseline...")
    res_unc = solve_macro(
        preset, t_end_s=args.t_end, overrides=overrides, protocol=protocol, solver_options=opts
    )
    audit_conservation(res_unc, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    print("3. Building offline one-way bridge table and running bridged macroscale model...")
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8),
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
    table = homogenize_effective_properties(sweep, saturation_basis="cl")
    # Match closure and layer-scope parity with online coupling (cathode CL/MPL only).
    bundle = to_macro_closures(table, diffusivity_mode="relative_to_dry", include_capillary=False)
    res_off = solve_macro(
        preset,
        t_end_s=args.t_end,
        overrides=overrides,
        cathode_cl_mpl_closures=bundle.closures,
        protocol=protocol,
        solver_options=opts,
    )
    audit_conservation(res_off, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    print("4. Running online two-way explicit event-triggered coupling...")
    res_exp = run_online_coupled_cold_start(
        preset,
        net,
        t_end_s=args.t_end,
        overrides=overrides,
        protocol=protocol,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            dt_step_s=args.dt,
            relax_alpha=0.5,
            ice_trigger_tol=0.005,
            zero_ice_calibration_mode="relative_to_dry",
        ),
        solver_options=opts,
    )
    audit_conservation(
        res_exp.macro_result, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    print("5. Running online two-way in-time-step Picard tight coupling...")
    res_pic = run_online_coupled_cold_start(
        preset,
        net,
        t_end_s=args.t_end,
        overrides=overrides,
        protocol=protocol,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=args.dt,
            relax_alpha=0.5,
            picard_max_iter=8,
            picard_tol=1e-3,
            zero_ice_calibration_mode="relative_to_dry",
            snapshot_times_s=(0.0, 60.0, 75.0, args.t_end),
        ),
        solver_options=opts,
    )
    audit_conservation(
        res_pic.macro_result, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    rows = [
        (
            "Uncoupled macro (Bruggeman)",
            res_unc,
            0,
            0,
            res_unc.wall_time_s,
        ),
        (
            "Offline 1-way bridge (PCHIP)",
            res_off,
            0,
            0,
            res_off.wall_time_s,
        ),
        (
            "Online explicit event-triggered",
            res_exp.macro_result,
            res_exp.n_micro_updates,
            res_exp.n_picard_iters_total,
            res_exp.wall_time_s,
        ),
        (
            "Online in-step Picard tight",
            res_pic.macro_result,
            res_pic.n_micro_updates,
            res_pic.n_picard_iters_total,
            res_pic.wall_time_s,
        ),
    ]

    print(
        f"\n{'Strategy':<32s} | {'t_stop':>6s} | {'Status':<20s} | {'V_pk':>5s} | "
        f"{'V_end':>5s} | {'PNM':>4s} | {'Wall':>5s} | {'w_res':>7s} | {'e_res':>7s}"
    )
    print("-" * 112)
    csv_rows: list[dict[str, object]] = []
    for name, m, n_pnm, n_pic, wt in rows:
        b = m.budget
        v_pk = float(m.scalars["voltage_v"].max())
        v_end = float(m.scalars["voltage_v"][-1])
        print(
            f"{name:<32s} | {m.termination.time_s:6.1f} | {m.termination.status:<20s} | "
            f"{v_pk:5.3f} | {v_end:5.3f} | {n_pnm:4d} | {wt:4.1f}s | "
            f"{b.water_rel_residual:7.1e} | {b.energy_rel_residual:7.1e}"
        )
        csv_rows.append(
            {
                "strategy": name,
                "stop_time_s": round(float(m.termination.time_s), 3),
                "status": m.termination.status,
                "v_peak_v": round(v_pk, 4),
                "v_end_v": round(v_end, 4),
                "max_ccl_ice_end": round(float(m.scalars["max_ccl_ice"][-1]), 4),
                "n_micro_updates": n_pnm,
                "n_picard_iters": n_pic,
                "wall_time_s": round(float(wt), 3),
                "water_rel_residual": float(b.water_rel_residual),
                "energy_rel_residual": float(b.energy_rel_residual),
            }
        )

    csv_path = out_png.with_name(f"{out_png.stem}_metrics.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    audit_path = out_dir / "08_online_coupled_micro_evolution_metrics.csv"
    audit_rows = _snapshot_audit_rows(res_pic)
    with audit_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    history_path = out_dir / "07_online_coupled_comparison_slice_history.csv"
    history_rows = _slice_history_rows(res_pic)
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    saved = plot_online_coupling_comparison(
        out_png,
        uncoupled_result=res_unc,
        offline_bridge_result=res_off,
        explicit_coupled=res_exp,
        picard_coupled=res_pic,
        lambda_init=args.lambda_init,
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"\nSaved figure: {saved}")
    print(f"Saved metrics: {csv_path}")

    out_micro_png = out_dir / "08_online_coupled_micro_evolution.png"
    print("6. Rendering 3D cylindrical-tube microscale cloud-map evolution (08)...")
    saved_micro = render_dynamic_evolution_png(
        res_pic,  # type: ignore[arg-type]
        out_micro_png,
        y_slice_frac=(0.35, 0.65),
        save_pdf=args.pdf,
        save_svg=args.svg,
    )
    print(f"Saved micro cloud-map figure: {saved_micro}")
    print(f"Saved snapshot audit: {audit_path}")
    print(f"Saved slice histories: {history_path}")

    t_last = sorted(res_pic.snapshots.keys())[-1]
    snap_last = res_pic.snapshots[t_last]
    vtp_path = export_vtp(
        res_pic.network,
        out_dir / "cl_mpl_online_coupled_final.vtp",
        freezing=snap_last.freezing,
        transport=snap_last.transport,
    )
    print(f"Saved final coupled 3D VTP: {vtp_path}")


if __name__ == "__main__":
    main()
