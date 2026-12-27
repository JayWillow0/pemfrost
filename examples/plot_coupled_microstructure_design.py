"""Generate Nature-style coupled microstructure design and operating-map figure (Fig. 10).

Demonstrates unique predictions enabled by online two-way micro-macro Picard coupling
that 1D empirical Bruggeman closures cannot resolve:
- a: CL pore-network coordination number Z = 4, 6, 8 (3 random seeds each, mean +/- SD)
  at high cold-start load (0.25 A cm^-2, -20 degC, absolute PNM diffusivity).
- b: Synchronized macro-micro CL porosity (0.30, 0.40, 0.50) and bimodal pore topology
  (``agglomerate_backbone`` vs. ``random_knn`` at fixed porosity 0.40) at 0.20 A cm^-2.
- c: Online 3D PNM Picard (absolute) vs. uncoupled 1D Bruggeman across current densities
  (0.10, 0.20, 0.30 A cm^-2), quantifying divergence under mass-transfer-limited loads.
- d: Cold-start operating regime map (shutdown time / self-startup across T_0 and lambda_0).

Usage
-----
    .venv/bin/python examples/plot_coupled_microstructure_design.py
    .venv/bin/python examples/plot_coupled_microstructure_design.py --pdf --svg
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from pemfrost.bridge import OnlineCouplingConfig, run_online_coupled_cold_start
from pemfrost.macro import ConstantCurrent, LayerStack, SolverOptions, solve_macro
from pemfrost.micro import PorousNetwork, build_cl_mpl_composite
from pemfrost.micro.generator import _build_knn_throats
from pemfrost.viz import NATURE_DOUBLE_COL_IN, NATURE_PALETTE, apply_nature_style


def _layer_degree_stats(net: PorousNetwork) -> tuple[float, float, int]:
    """Return ``(cl_mean_degree, mpl_mean_degree, n_interfacial_throats)``."""
    deg = np.zeros(net.n_pores, dtype=float)
    np.add.at(deg, net.throat_conns[:, 0], 1.0)
    np.add.at(deg, net.throat_conns[:, 1], 1.0)
    cl_mask = net.region_mask("CL")
    mpl_mask = net.region_mask("MPL")
    n_iface = int(np.sum(net.throat_props["is_interfacial"]))
    return float(np.mean(deg[cl_mask])), float(np.mean(deg[mpl_mask])), n_iface


def _rewire_cl_to_knn_preserving_mpl(
    net_backbone: PorousNetwork,
    *,
    mean_coordination: float = 6.0,
) -> PorousNetwork:
    """Replace only CL-internal throats with spatial k-NN while freezing MPL and interfacial edges.

    Every pore coordinate, radius, volume, Pt area, contact angle, MPL-internal throat,
    CL/MPL interfacial throat, and every shared CL-internal edge's throat radius is
    preserved bit-identically from ``net_backbone``.
    """
    cl_mask = net_backbone.region_mask("CL")
    cl_idx = np.flatnonzero(cl_mask)
    conns = net_backbone.throat_conns
    p0, p1 = conns[:, 0], conns[:, 1]
    is_cl_internal = cl_mask[p0] & cl_mask[p1]
    keep_mask = ~is_cl_internal  # MPL-internal + CL/MPL interfacial throats

    # Map existing CL-internal undirected edges to their exact baseline throat radius
    shared_radii: dict[tuple[int, int], float] = {}
    for tid in np.flatnonzero(is_cl_internal):
        u, v = int(p0[tid]), int(p1[tid])
        key = (u, v) if u < v else (v, u)
        shared_radii[key] = float(net_backbone.throat_radius[tid])

    # Build spatial k-NN strictly inside CL pores
    lx_m, ly_m, _ = net_backbone.domain_size_m
    k_nn = max(3, int(round(0.75 * mean_coordination)))
    knn_local, knn_len = _build_knn_throats(
        net_backbone.pore_coords[cl_idx],
        k_neighbors=k_nn,
        lx=lx_m,
        ly=ly_m,
        periodic_xy=net_backbone.periodic_xy,
    )
    new_p0 = cl_idx[knn_local[:, 0]]
    new_p1 = cl_idx[knn_local[:, 1]]
    u_arr = np.minimum(new_p0, new_p1)
    v_arr = np.maximum(new_p0, new_p1)

    # Deterministic per-edge radius assignment for new edges (independent of array order)
    new_r = np.empty(u_arr.size, dtype=float)
    r_pore = net_backbone.pore_radius
    for i in range(u_arr.size):
        u, v = int(u_arr[i]), int(v_arr[i])
        if (u, v) in shared_radii:
            new_r[i] = shared_radii[(u, v)]
        else:
            edge_rng = np.random.default_rng(
                (net_backbone.seed + 1) * 1_000_003 + u * 10_007 + v
            )
            aspect = 0.45 + float(edge_rng.random()) * (0.85 - 0.45)
            r_min = float(min(r_pore[u], r_pore[v]))
            new_r[i] = min(aspect * r_min, r_min)

    theta_p = net_backbone.pore_props["contact_angle_rad"]
    new_theta = 0.5 * (theta_p[u_arr] + theta_p[v_arr])
    cl_area_mult = float(np.median(net_backbone.throat_props["area_multiplier"][is_cl_internal]))
    new_area_mult = np.full(u_arr.size, cl_area_mult, dtype=float)
    new_is_iface = np.zeros(u_arr.size, dtype=bool)
    new_is_crack = np.zeros(u_arr.size, dtype=bool)

    comb_conns = np.vstack([conns[keep_mask], np.column_stack([u_arr, v_arr])])
    comb_r = np.concatenate([net_backbone.throat_radius[keep_mask], new_r])
    comb_len = np.concatenate([net_backbone.throat_length[keep_mask], knn_len])
    comb_props = {
        "contact_angle_rad": np.concatenate(
            [net_backbone.throat_props["contact_angle_rad"][keep_mask], new_theta]
        ),
        "is_interfacial": np.concatenate(
            [net_backbone.throat_props["is_interfacial"][keep_mask], new_is_iface]
        ),
        "is_crack": np.concatenate(
            [net_backbone.throat_props["is_crack"][keep_mask], new_is_crack]
        ),
        "area_multiplier": np.concatenate(
            [net_backbone.throat_props["area_multiplier"][keep_mask], new_area_mult]
        ),
    }

    return PorousNetwork(
        pore_coords=net_backbone.pore_coords.copy(),
        pore_radius=net_backbone.pore_radius.copy(),
        pore_volume=net_backbone.pore_volume.copy(),
        throat_conns=comb_conns,
        throat_radius=comb_r,
        throat_length=comb_len,
        region_id=net_backbone.region_id.copy(),
        region_names=net_backbone.region_names,
        boundary_labels={k: v.copy() for k, v in net_backbone.boundary_labels.items()},
        pore_props={k: v.copy() for k, v in net_backbone.pore_props.items()},
        throat_props=comb_props,
        domain_size_m=net_backbone.domain_size_m,
        seed=net_backbone.seed,
        periodic_xy=net_backbone.periodic_xy,
        metadata={
            **net_backbone.metadata,
            "bimodal_topologies": ("random_knn_frozen_mpl", "knn"),
        },
    )


def _make_cl_porosity_stack(eps_cl: float) -> LayerStack:
    """Return a Huo (2019) LayerStack with cathode CL porosity matched to the 3D PNM."""
    base = LayerStack.huo2019_mea()
    layers = [replace(ly, porosity=eps_cl) if ly.name == "c_cl" else ly for ly in base.layers]
    return LayerStack(layers)


def _import_plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _interp_ensemble(
    runs: list[tuple[np.ndarray, np.ndarray]],
    t_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate seed ensemble over common pre-shutdown time domain -> (t_valid, mean, sd)."""
    t_common_end = min(float(t[-1]) for t, _ in runs)
    t_v = t_grid[t_grid <= t_common_end]
    mat = np.vstack([np.interp(t_v, t, y) for t, y in runs])
    return t_v, np.mean(mat, axis=0), np.std(mat, axis=0, ddof=1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run online coupled microstructure sensitivity and operating map (Fig. 10)."
    )
    parser.add_argument("--out", type=str, default="runs/viz", help="Output directory.")
    parser.add_argument("--pdf", action="store_true", help="Also export editable vector PDF.")
    parser.add_argument("--svg", action="store_true", help="Also export editable vector SVG.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "10_coupled_microstructure_design.png"
    out_csv = out_dir / "10_coupled_microstructure_design_metrics.csv"

    plt = _import_plt()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)

    preset = "tajiri2007_minus20c_calibrated"
    opts = SolverOptions(dt_max_s=1.0, max_num_steps=20000)
    cfg_abs = OnlineCouplingConfig(
        coupling_mode="picard_tight",
        dt_step_s=1.0,
        relax_alpha=0.5,
        picard_max_iter=6,
        picard_tol=2e-3,
        zero_ice_calibration_mode="absolute",
        solve_reactive_o2_diagnostic=False,
    )
    csv_rows: list[dict[str, object]] = []

    # ------------------------------------------------------------------
    # Panel a: Coordination number Z = 4, 6, 8 (3 seeds, mean +/- SD) at 0.25 A/cm^2
    # ------------------------------------------------------------------
    print("1. Running multi-seed coordination sensitivity (Z = 4, 6, 8 at 0.25 A/cm^2)...")
    seeds = (41, 42, 43)
    z_specs = [
        (4.0, "Z = 4.0 (low connectivity)", NATURE_PALETTE["vermilion"], ":"),
        (6.0, "Z = 6.0 (baseline CL)", NATURE_PALETTE["blue_main"], "-"),
        (8.0, "Z = 8.0 (high connectivity)", NATURE_PALETTE["teal_open"], "--"),
    ]
    z_results: list[
        tuple[float, str, str, str, list[tuple[np.ndarray, np.ndarray]], list[float]]
    ] = []
    for z_val, lbl, col, ls in z_specs:
        ens = []
        stops = []
        for sd in seeds:
            net = build_cl_mpl_composite(
                n_pores_cl=320,
                n_pores_mpl=480,
                mpl_thickness_m=30.0e-6,
                mean_coordination=z_val,
                seed=sd,
            )
            deg_cl, deg_mpl, n_iface = _layer_degree_stats(net)
            r = run_online_coupled_cold_start(
                preset,
                net,
                t_end_s=50.0,
                overrides={"macro.lambda_init": 2.9},
                protocol=ConstantCurrent(2500.0),
                coupling_config=cfg_abs,
                solver_options=opts,
            )
            m = r.macro_result
            ens.append((m.times_s, m.scalars["voltage_v"]))
            stops.append(float(m.termination.time_s))
            csv_rows.append(
                {
                    "panel": "a_coordination_seed",
                    "case": f"Z={z_val}_seed={sd}",
                    "metric_1": round(float(m.termination.time_s), 3),
                    "metric_2": round(float(m.scalars["voltage_v"][-1]), 4),
                    "note": (
                        f"{m.termination.status}; deg_CL={deg_cl:.2f}; "
                        f"deg_MPL={deg_mpl:.2f}; n_iface={n_iface}"
                    ),
                    "picard_backoffs": r.n_picard_backoffs,
                }
            )
        z_results.append((z_val, lbl, col, ls, ens, stops))
        csv_rows.append(
            {
                "panel": "a_coordination",
                "case": f"Z={z_val}",
                "metric_1": round(float(np.mean(stops)), 2),
                "metric_2": round(float(np.std(stops, ddof=1)), 2),
                "note": "mean_stop_s / sd_stop_s (n=3 composite-network target Z)",
            }
        )

    # ------------------------------------------------------------------
    # Panel b: Synchronized macro-micro CL porosity & paired frozen-MPL topology (0.20 A/cm^2)
    # ------------------------------------------------------------------
    print("2. Running synchronized CL porosity and 3-seed frozen-MPL CL topology study...")
    micro_cases = [
        (
            r"$\varepsilon_{\mathrm{CL}} = 0.30$ (dense CL)",
            0.30,
            "agglomerate_backbone",
            NATURE_PALETTE["vermilion"],
            ":",
        ),
        (
            r"$\varepsilon_{\mathrm{CL}} = 0.40$ (backbone, seed 42)",
            0.40,
            "agglomerate_backbone",
            NATURE_PALETTE["blue_main"],
            "-",
        ),
        (
            r"$\varepsilon_{\mathrm{CL}} = 0.50$ (open CL)",
            0.50,
            "agglomerate_backbone",
            NATURE_PALETTE["teal_open"],
            "--",
        ),
    ]
    micro_runs = []
    backbone_40_seed42 = None
    for lbl, eps_cl, topo, col, ls in micro_cases:
        net = build_cl_mpl_composite(
            n_pores_cl=350,
            n_pores_mpl=500,
            mpl_thickness_m=30.0e-6,
            cl_porosity=eps_cl,
            bimodal_topology=topo,
            seed=42,
        )
        if abs(eps_cl - 0.40) < 1e-9:
            backbone_40_seed42 = net
        r = run_online_coupled_cold_start(
            preset,
            net,
            t_end_s=70.0,
            overrides={"macro.lambda_init": 2.9},
            stack=_make_cl_porosity_stack(eps_cl),
            protocol=ConstantCurrent(2000.0),
            coupling_config=cfg_abs,
            solver_options=opts,
        )
        m = r.macro_result
        micro_runs.append((lbl, col, ls, m, r))
        csv_rows.append(
            {
                "panel": "b_porosity_topology",
                "case": lbl,
                "metric_1": round(float(m.termination.time_s), 2),
                "metric_2": round(float(m.scalars["voltage_v"][-1]), 4),
                "note": m.termination.status,
                "picard_backoffs": r.n_picard_backoffs,
            }
        )

    # 3-seed paired frozen-MPL CL topology comparison at fixed eps_CL = 0.40
    paired_bb_stops: list[float] = []
    paired_knn_stops: list[float] = []
    paired_pct_shifts: list[float] = []
    for sd in seeds:
        net_bb = (
            backbone_40_seed42
            if (sd == 42 and backbone_40_seed42 is not None)
            else build_cl_mpl_composite(
                n_pores_cl=350,
                n_pores_mpl=500,
                mpl_thickness_m=30.0e-6,
                cl_porosity=0.40,
                bimodal_topology="agglomerate_backbone",
                seed=sd,
            )
        )
        net_knn = _rewire_cl_to_knn_preserving_mpl(net_bb, mean_coordination=6.0)
        deg_bb, mpl_bb, if_bb = _layer_degree_stats(net_bb)
        deg_kn, mpl_kn, if_kn = _layer_degree_stats(net_knn)
        assert abs(mpl_bb - mpl_kn) < 1e-12 and if_bb == if_kn
        r_bb = run_online_coupled_cold_start(
            preset,
            net_bb,
            t_end_s=70.0,
            overrides={"macro.lambda_init": 2.9},
            stack=_make_cl_porosity_stack(0.40),
            protocol=ConstantCurrent(2000.0),
            coupling_config=cfg_abs,
            solver_options=opts,
        )
        r_kn = run_online_coupled_cold_start(
            preset,
            net_knn,
            t_end_s=70.0,
            overrides={"macro.lambda_init": 2.9},
            stack=_make_cl_porosity_stack(0.40),
            protocol=ConstantCurrent(2000.0),
            coupling_config=cfg_abs,
            solver_options=opts,
        )
        t_bb = float(r_bb.macro_result.termination.time_s)
        t_kn = float(r_kn.macro_result.termination.time_s)
        pct = 100.0 * (t_kn - t_bb) / t_bb
        paired_bb_stops.append(t_bb)
        paired_knn_stops.append(t_kn)
        paired_pct_shifts.append(pct)
        if sd == 42:
            micro_runs.append(
                (
                    r"$\varepsilon_{\mathrm{CL}} = 0.40$ (k-NN, frozen MPL)",
                    NATURE_PALETTE["amber"],
                    "-.",
                    r_kn.macro_result,
                    r_kn,
                )
            )
        csv_rows.append(
            {
                "panel": "b_paired_topology_seed",
                "case": f"eps040_seed={sd}",
                "metric_1": round(t_bb, 3),
                "metric_2": round(t_kn, 3),
                "note": (
                    f"pct_shift={pct:+.2f}%; deg_CL={deg_bb:.2f}->{deg_kn:.2f}; "
                    f"deg_MPL={mpl_bb:.2f}; n_iface={if_bb}; "
                    f"status={r_bb.macro_result.termination.status}/{r_kn.macro_result.termination.status}"
                ),
                "picard_backoffs": r_kn.n_picard_backoffs,
            }
        )
    csv_rows.append(
        {
            "panel": "b_paired_topology_summary",
            "case": "eps040_frozen_mpl_n3",
            "metric_1": round(float(np.mean(paired_pct_shifts)), 2),
            "metric_2": round(float(np.std(paired_pct_shifts, ddof=1)), 2),
            "note": (
                f"mean_pct_shift / sd_pct_shift; "
                f"bb={np.mean(paired_bb_stops):.2f}+/-{np.std(paired_bb_stops, ddof=1):.2f}s; "
                f"knn={np.mean(paired_knn_stops):.2f}+/-{np.std(paired_knn_stops, ddof=1):.2f}s"
            ),
        }
    )

    # ------------------------------------------------------------------
    # Panel c: Online PNM (absolute) vs. Bruggeman across current densities
    # ------------------------------------------------------------------
    print("3. Comparing online PNM vs. Bruggeman across current densities (0.10-0.30 A/cm^2)...")
    net_base = build_cl_mpl_composite(
        n_pores_cl=350, n_pores_mpl=500, mpl_thickness_m=30.0e-6, seed=42
    )
    i_cases = [
        (1000.0, r"0.10 A cm$^{-2}$", NATURE_PALETTE["blue_main"]),
        (2000.0, r"0.20 A cm$^{-2}$", NATURE_PALETTE["teal_open"]),
        (3000.0, r"0.30 A cm$^{-2}$", NATURE_PALETTE["vermilion"]),
    ]
    load_runs = []
    for i_val, lbl, col in i_cases:
        r_b = solve_macro(
            preset,
            t_end_s=100.0,
            overrides={"macro.lambda_init": 2.9},
            protocol=ConstantCurrent(i_val),
            solver_options=opts,
        )
        r_p = run_online_coupled_cold_start(
            preset,
            net_base,
            t_end_s=100.0,
            overrides={"macro.lambda_init": 2.9},
            protocol=ConstantCurrent(i_val),
            coupling_config=cfg_abs,
            solver_options=opts,
        )
        load_runs.append((i_val, lbl, col, r_b, r_p.macro_result))
        # Dry relative diffusivity that the network passes to the CL cells (absolute calibration)
        d_cl_dry = r_p.d_o2_rel_history[0, : len(r_p.slice_map.ccl_cell_indices)]
        csv_rows.append(
            {
                "panel": "c_current_divergence",
                "case": f"I={i_val:.0f}_A_m2",
                "metric_1": round(float(r_b.termination.time_s), 2),
                "metric_2": round(float(r_p.macro_result.termination.time_s), 2),
                "note": "bruggeman_stop_s / online_picard_stop_s",
                "cl_slice_d_rel_dry_min": round(float(np.min(d_cl_dry)), 4),
                "cl_slice_d_rel_dry_max": round(float(np.max(d_cl_dry)), 4),
                "picard_backoffs": r_p.n_picard_backoffs,
            }
        )

    # ------------------------------------------------------------------
    # Panel d: Cold-start operating regime map (T_0 x lambda_0)
    # ------------------------------------------------------------------
    print("4. Computing cold-start operating regime heatmap (T_0 x lambda_0)...")
    temps_c = [-10.0, -15.0, -20.0, -25.0]
    lams = [2.5, 2.9, 3.4, 4.5]
    stop_mat = np.zeros((len(temps_c), len(lams)), dtype=float)
    status_mat: list[list[str]] = []
    cfg_map = OnlineCouplingConfig(
        coupling_mode="explicit_event",
        dt_step_s=1.5,
        relax_alpha=0.5,
        ice_trigger_tol=0.01,
        zero_ice_calibration_mode="relative_to_dry",
        solve_reactive_o2_diagnostic=False,
    )
    for r_i, tc in enumerate(temps_c):
        row_st: list[str] = []
        for c_i, lam0 in enumerate(lams):
            res_m = run_online_coupled_cold_start(
                preset,
                net_base,
                t_end_s=120.0,
                overrides={
                    "macro.t_init": 273.15 + tc,
                    "macro.t_ambient": 273.15 + tc,
                    "macro.lambda_init": lam0,
                },
                protocol=ConstantCurrent(1000.0),
                coupling_config=cfg_map,
                solver_options=opts,
            ).macro_result
            t_st = float(res_m.termination.time_s)
            stop_mat[r_i, c_i] = t_st
            t_max_cl = float(np.max(res_m.scalars["mean_temp_k"]))
            tag = "OK" if (res_m.termination.status == "completed" or t_max_cl >= 273.15) else "BLK"
            row_st.append(tag)
            csv_rows.append(
                {
                    "panel": "d_operating_map",
                    "case": f"T={tc:.0f}C_lam={lam0:.1f}",
                    "metric_1": round(t_st, 2),
                    "metric_2": round(t_max_cl - 273.15, 2),
                    "note": res_m.termination.status,
                }
            )
        status_mat.append(row_st)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "panel",
                "case",
                "metric_1",
                "metric_2",
                "note",
                "cl_slice_d_rel_dry_min",
                "cl_slice_d_rel_dry_max",
                "picard_backoffs",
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
        figsize=(NATURE_DOUBLE_COL_IN, 128.0 / 25.4),
        gridspec_kw={"hspace": 0.36, "wspace": 0.25},
    )
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel a: Coordination number with mean +/- SD band
    t_grid = np.linspace(0.0, 50.0, 120)
    for _z_val, lbl, col, ls, ens, stops in z_results:
        tv, mu, sd = _interp_ensemble(ens, t_grid)
        ax_a.plot(
            tv,
            mu,
            color=col,
            linestyle=ls,
            lw=1.5,
            label=f"{lbl} ({np.mean(stops):.1f}±{np.std(stops, ddof=1):.1f} s)",
        )
        ax_a.fill_between(tv, mu - sd, mu + sd, color=col, alpha=0.18, linewidth=0.0)
    ax_a.set_xlim(0.0, 42.0)
    ax_a.set_ylim(0.26, 0.60)
    ax_a.set_xlabel("Time (s)")
    ax_a.set_ylabel("Cell voltage (V)")
    ax_a.set_title(
        r"Composite-network target $Z$ (0.25 A cm$^{-2}$, n = 3 seeds)",
        fontsize=7.0,
        loc="left",
        pad=4.0,
    )
    ax_a.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_a.legend(loc="lower left", fontsize=5.4, frameon=False, handlelength=1.8, labelspacing=0.28)

    # Panel b: Synchronized macro-micro CL porosity & bimodal topology
    for lbl, col, ls, m, _ in micro_runs:
        ax_b.plot(
            m.times_s,
            m.scalars["voltage_v"],
            color=col,
            linestyle=ls,
            lw=1.45,
            label=f"{lbl} ({m.termination.time_s:.1f} s)",
        )
    ax_b.set_xlim(0.0, 60.0)
    ax_b.set_ylim(0.28, 0.65)
    ax_b.set_xlabel("Time (s)")
    ax_b.set_ylabel("Cell voltage (V)")
    ax_b.set_title(
        r"Synchronized CL $\varepsilon_{\mathrm{CL}}$ & topology (0.20 A cm$^{-2}$)",
        fontsize=7.2,
        loc="left",
        pad=4.0,
    )
    ax_b.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_b.legend(loc="upper left", fontsize=5.1, frameon=False, handlelength=1.7, labelspacing=0.22)

    # Panel c: Online PNM vs. Bruggeman across current densities
    for _i_val, lbl, col, r_b, r_p in load_runs:
        ax_c.plot(
            r_b.times_s,
            r_b.scalars["voltage_v"],
            color=col,
            linestyle="--",
            lw=1.1,
            alpha=0.85,
            label=f"Bruggeman {lbl}",
        )
        ax_c.plot(
            r_p.times_s,
            r_p.scalars["voltage_v"],
            color=col,
            linestyle="-",
            lw=1.6,
            label=f"Online Picard {lbl}",
        )
    ax_c.set_xlim(0.0, 96.0)
    ax_c.set_ylim(0.26, 0.83)
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Cell voltage (V)")
    ax_c.set_title(
        r"Online PNM vs. Bruggeman across load ($-20\ ^\circ$C)",
        fontsize=7.2,
        loc="left",
        pad=4.0,
    )
    ax_c.grid(True, linestyle=":", linewidth=0.45, color="#E2E4E8")
    ax_c.legend(
        loc="upper right",
        ncol=2,
        fontsize=4.8,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
        labelspacing=0.22,
    )

    # Panel d: Cold-start operating regime heatmap
    im = ax_d.imshow(stop_mat, cmap="YlGnBu", aspect="auto", vmin=45.0, vmax=120.0)
    ax_d.set_xticks(range(len(lams)))
    ax_d.set_xticklabels([f"{lam_v:.1f}" for lam_v in lams])
    ax_d.set_yticks(range(len(temps_c)))
    ax_d.set_yticklabels([f"{t:.0f} °C" for t in temps_c])
    ax_d.set_xlabel(r"Initial membrane hydration ($\lambda_0$)")
    ax_d.set_ylabel(r"Initial temperature ($T_0$)")
    ax_d.set_title(
        r"Coupled cold-start runtime map (0.10 A cm$^{-2}$)",
        fontsize=7.2,
        loc="left",
        pad=4.0,
    )
    for r_i in range(len(temps_c)):
        for c_i in range(len(lams)):
            val = stop_mat[r_i, c_i]
            txt = f">{val:.0f} s" if status_mat[r_i][c_i] == "OK" else f"{val:.0f} s"
            txt_col = "white" if val > 92.0 else NATURE_PALETTE["charcoal"]
            ax_d.text(
                c_i,
                r_i,
                txt,
                ha="center",
                va="center",
                fontsize=6.0,
                fontweight="bold",
                color=txt_col,
            )
    cbar = fig.colorbar(im, ax=ax_d, pad=0.03, fraction=0.05)
    cbar.set_label("Runtime to cutoff (s)", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.8, width=0.6)
    cbar.outline.set_linewidth(0.6)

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

    fig.subplots_adjust(left=0.095, right=0.96, top=0.93, bottom=0.095)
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
