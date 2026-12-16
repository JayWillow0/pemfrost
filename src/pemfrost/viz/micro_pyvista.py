"""Nature-style pure-tube PyVista and Matplotlib visualization for pemfrost.micro.

Renders pore-throat networks strictly as **3D cylindrical tubes** (no ball-and-stick
spheres), with tube radii proportional to throat radii and crisp per-throat colors
using unshared segment endpoints so state colors never bleed across nodes.

Visual conventions follow Nature-family publication standards:
- Sans-serif typography (Arial / Helvetica / DejaVu Sans), editable SVG/PDF text
  (``svg.fonttype = 'none'``, ``pdf.fonttype = 42``), physical double-column width
  (183 mm = 7.20 in), rendered glyph floor >= 5 pt, lowercase bold panel labels
  (``a``, ``b``, ``c``, ``d``), frameless legends, and open top/right spines.
- Colorblind-safe, grayscale-readable palettes (no rainbow/jet/turbo colormaps).
- Four-row cross-section plate inspired by Ye, Coppens & Zhou (*AIChE J.* 65,
  2019, 140–150, Fig. 5):
  (a) Pore blockage states (Accessible / Ice-plugged / Isolated inaccessible),
  (b) Normalized O2 concentration profile,
  (c) Ice saturation in CL/MPL channels,
  (d) CL Pt active-site activity.

Heavy optional dependencies (``pyvista``, ``matplotlib``) are imported lazily
inside functions. Unit conversions (m -> um, Pa -> bar) occur strictly at this
visualization boundary.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pemfrost.core.exceptions import OptionalDependencyError, ParameterError
from pemfrost.micro.dynamic import DynamicPNMResult
from pemfrost.micro.freezing import FreezingResult
from pemfrost.micro.homogenizer import ModeASweepResult
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import (
    PORE_ACCESSIBLE,
    PORE_INACCESSIBLE,
    PORE_PLUGGED,
    GasTransportResult,
)

TubeColorField = Literal["ye_state", "c_o2", "ice_sat", "pt_activity", "region"]

# Physical Nature journal double-column width: 183 mm = 7.2047 in
NATURE_DOUBLE_COL_IN: float = 183.0 / 25.4

# Restrained, colorblind-safe Nature editorial palette
NATURE_PALETTE: dict[str, str] = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_soft": "#5B8FD6",
    "blue_pale": "#B4C0E4",
    "teal_open": "#33B5A5",
    "teal_dark": "#42949E",
    "vermilion": "#D24B40",
    "amber": "#E28E2C",
    "charcoal": "#272727",
    "neutral_dark": "#4D4D4D",
    "neutral_mid": "#8F8F8F",
    "neutral_light": "#D8D8D8",
    "neutral_context": "#E2E4E8",
}


def _import_pyvista() -> Any:
    try:
        import pyvista as pv
    except ImportError as exc:
        raise OptionalDependencyError(
            "PyVista is required for 3D tube rendering. Install with `pip install pemfrost[viz]`."
        ) from exc
    return pv


def _import_matplotlib() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise OptionalDependencyError(
            "Matplotlib is required for publication plotting. Install with `pip install pemfrost[viz]`."
        ) from exc
    return plt


def apply_nature_style(font_size: float = 7.0, axes_linewidth: float = 0.8) -> None:
    """Apply Nature-family publication rcParams with editable SVG/PDF text."""
    plt = _import_matplotlib()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": font_size,
            "axes.titlesize": font_size + 0.5,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.5,
            "legend.fontsize": font_size - 0.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": axes_linewidth,
            "xtick.major.width": axes_linewidth,
            "ytick.major.width": axes_linewidth,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _throat_states_ye(
    network: PorousNetwork,
    transport: GasTransportResult | None,
) -> np.ndarray:
    """Classify each throat into 3 states: 0=Accessible, 1=Plugged, 2=Inaccessible."""
    n_t = network.n_throats
    if transport is None:
        return np.zeros(n_t, dtype=np.int8)
    p_state = transport.percolation.pore_state
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    t_open = transport.throat_open

    t_state = np.full(n_t, PORE_INACCESSIBLE, dtype=np.int8)
    is_plugged = (~t_open) | (p_state[p0] == PORE_PLUGGED) | (p_state[p1] == PORE_PLUGGED)
    is_accessible = t_open & (p_state[p0] == PORE_ACCESSIBLE) & (p_state[p1] == PORE_ACCESSIBLE)
    t_state[is_plugged] = PORE_PLUGGED
    t_state[is_accessible] = PORE_ACCESSIBLE
    return t_state


def _build_tube_mesh(
    network: PorousNetwork,
    throat_mask: np.ndarray,
    *,
    freezing: FreezingResult | None = None,
    transport: GasTransportResult | None = None,
    c_o2_norm_pore: np.ndarray | None = None,
    radius_scale: float = 0.22,
    n_sides: int = 8,
) -> Any:
    """Build a crisp 3D PyVista cylindrical tube mesh (zero spheres, zero node color bleed)."""
    pv = _import_pyvista()
    t_idx = np.flatnonzero(throat_mask)
    if t_idx.size == 0:
        return pv.PolyData()

    um = 1.0e6
    coords_um = network.pore_coords * um
    conns = network.throat_conns[t_idx]
    p0 = conns[:, 0]
    p1 = conns[:, 1]

    n_seg = int(t_idx.size)
    pts = np.empty((2 * n_seg, 3), dtype=float)
    pts[0::2] = coords_um[p0]
    pts[1::2] = coords_um[p1]
    lines = np.column_stack(
        [
            np.full(n_seg, 2, dtype=np.int64),
            np.arange(0, 2 * n_seg, 2, dtype=np.int64),
            np.arange(1, 2 * n_seg, 2, dtype=np.int64),
        ]
    ).ravel()
    poly = pv.PolyData(pts, lines=lines)

    lx, ly, lz = network.domain_size_m
    mean_spacing_um = ((lx * ly * lz) / max(network.n_pores, 1)) ** (1.0 / 3.0) * um
    r_t = network.throat_radius[t_idx]
    med_r = float(np.median(network.throat_radius))
    rel_r = np.power(np.maximum(r_t / max(med_r, 1e-12), 0.08), 0.38)
    tube_r = np.clip(radius_scale * mean_spacing_um * rel_r, 0.09, 0.34)
    poly["tube_radius_um"] = np.repeat(tube_r, 2).astype(np.float32)

    t_state = _throat_states_ye(network, transport)[t_idx]
    poly["ye_state"] = np.repeat(t_state, 2).astype(np.float32)

    s_i_all = freezing.s_i_pore if freezing is not None else np.zeros(network.n_pores)
    t_si = 0.5 * (s_i_all[p0] + s_i_all[p1])
    poly["ice_sat"] = np.repeat(t_si, 2).astype(np.float32)

    cl_mask = (
        network.region_mask("CL")
        if "CL" in network.region_names
        else np.ones(network.n_pores, dtype=bool)
    )
    is_cl_t = cl_mask[p0] | cl_mask[p1]

    if transport is not None:
        c_p = c_o2_norm_pore if c_o2_norm_pore is not None else transport.c_o2_pore
        c_t = 0.5 * (c_p[p0] + c_p[p1])
        c_t = np.where(
            (t_state == PORE_ACCESSIBLE) & np.isfinite(c_t), np.clip(c_t, 0.0, 1.0), -0.25
        )

        pt_p = transport.percolation.pore_pt_activity
        # Average Pt activity strictly over CL endpoints of each CL throat
        pt_num = np.where(cl_mask[p0], pt_p[p0], 0.0) + np.where(cl_mask[p1], pt_p[p1], 0.0)
        pt_den = cl_mask[p0].astype(float) + cl_mask[p1].astype(float)
        pt_t = np.where(is_cl_t, pt_num / np.maximum(pt_den, 1.0), 1.5)
        # Deactivated CL channels (plugged/inaccessible) marked < 0 -> charcoal; non-CL MPL marked > 1 -> light gray
        pt_t = np.where(is_cl_t & (t_state != PORE_ACCESSIBLE), -0.25, pt_t)
    else:
        c_t = np.ones(n_seg, dtype=float)
        pt_t = np.where(is_cl_t, 1.0, 1.5)

    poly["c_o2"] = np.repeat(c_t, 2).astype(np.float32)
    poly["pt_activity"] = np.repeat(pt_t, 2).astype(np.float32)

    reg_t = np.maximum(network.region_id[p0], network.region_id[p1])
    poly["region"] = np.repeat(reg_t, 2).astype(np.float32)

    return poly.tube(scalars="tube_radius_um", absolute=True, n_sides=n_sides, capping=True)


def _populate_tube_subplot(
    plotter: Any,
    network: PorousNetwork,
    tubes: Any,
    *,
    color_by: TubeColorField,
    y_slice_frac: tuple[float, float] | None,
    front_orthographic: bool,
    show_interface_line: bool = True,
) -> None:
    """Add Nature-styled cylindrical tubes and camera to the active PyVista subplot."""
    pv = _import_pyvista()
    from matplotlib.colors import ListedColormap

    if tubes.n_points > 0:
        if color_by == "ye_state":
            # Colorblind-safe Nature 3-state palette: teal (accessible), charcoal (plugged), vermilion (isolated)
            cmap = ListedColormap(
                [
                    NATURE_PALETTE["teal_open"],
                    NATURE_PALETTE["charcoal"],
                    NATURE_PALETTE["vermilion"],
                ]
            )
            plotter.add_mesh(
                tubes,
                scalars="ye_state",
                cmap=cmap,
                clim=[-0.5, 2.5],
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.35,
                diffuse=0.70,
                specular=0.12,
            )
        elif color_by == "c_o2":
            # Perceptually uniform viridis (no rainbow/turbo); charcoal for plugged/inaccessible
            plotter.add_mesh(
                tubes,
                scalars="c_o2",
                cmap="viridis",
                clim=[0.0, 1.0],
                below_color=NATURE_PALETTE["charcoal"],
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.35,
                diffuse=0.70,
                specular=0.12,
            )
        elif color_by == "ice_sat":
            # Neutral light gray (dry) -> sequential Nature steel-blue (frozen ice)
            cmap = ListedColormap(
                [
                    NATURE_PALETTE["neutral_light"],
                    NATURE_PALETTE["blue_pale"],
                    NATURE_PALETTE["blue_soft"],
                    NATURE_PALETTE["blue_secondary"],
                    NATURE_PALETTE["blue_main"],
                ]
            )
            plotter.add_mesh(
                tubes,
                scalars="ice_sat",
                cmap=cmap,
                clim=[0.0, 1.0],
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.35,
                diffuse=0.70,
            )
        elif color_by == "pt_activity":
            # CL Pt active-site activity in perceptually uniform plasma; deactivated CL charcoal;
            # non-catalytic MPL channels rendered in muted neutral context gray (> 1.0 above_color)
            plotter.add_mesh(
                tubes,
                scalars="pt_activity",
                cmap="plasma",
                clim=[0.0, 1.0],
                below_color=NATURE_PALETTE["charcoal"],
                above_color=NATURE_PALETTE["neutral_context"],
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.35,
                diffuse=0.70,
            )
        elif color_by == "region":
            cmap = ListedColormap([NATURE_PALETTE["teal_dark"], NATURE_PALETTE["amber"]])
            plotter.add_mesh(
                tubes,
                scalars="region",
                cmap=cmap,
                clim=[-0.5, 1.5],
                smooth_shading=True,
                show_scalar_bar=False,
                ambient=0.35,
                diffuse=0.70,
            )
        else:
            raise ParameterError(f"Unsupported color_by '{color_by}'.")

    lx_um, ly_um, lz_um = (d * 1.0e6 for d in network.domain_size_m)
    z_ifaces = network.metadata.get("z_interfaces_m")
    if show_interface_line and isinstance(z_ifaces, (tuple, list)) and len(z_ifaces) > 2:
        z_mid_um = float(z_ifaces[1]) * 1.0e6
        if front_orthographic:
            y_front = (y_slice_frac[0] * ly_um - 0.5) if y_slice_frac is not None else -0.5
            line = pv.Line((0.0, y_front, z_mid_um), (lx_um, y_front, z_mid_um))
            plotter.add_mesh(line, color=NATURE_PALETTE["amber"], line_width=2.6)
        else:
            plane = pv.Plane(
                center=(0.5 * lx_um, 0.5 * ly_um, z_mid_um),
                direction=(0.0, 0.0, 1.0),
                i_size=lx_um,
                j_size=ly_um,
            )
            plotter.add_mesh(
                plane,
                color=NATURE_PALETTE["amber"],
                opacity=0.14,
                show_edges=True,
                edge_color=NATURE_PALETTE["amber"],
            )

    center = (0.5 * lx_um, 0.5 * ly_um, 0.5 * lz_um)
    if front_orthographic:
        plotter.enable_parallel_projection()
        eye = (center[0], -2.2 * ly_um, center[2])
        plotter.camera_position = [eye, center, (0.0, 0.0, 1.0)]
        plotter.reset_camera()
        plotter.camera.zoom(1.18)
    else:
        plotter.show_bounds(
            xtitle="x (um)",
            ytitle="y (um)",
            ztitle="z (um)",
            color=NATURE_PALETTE["neutral_dark"],
            font_size=10,
            grid="back",
            location="outer",
        )
        plotter.reset_camera()
        eye = (center[0] + 2.05 * lx_um, center[1] - 1.85 * ly_um, center[2] + 0.50 * lz_um)
        plotter.camera_position = [eye, center, (0.0, 0.0, 1.0)]
        plotter.camera.zoom(1.02)


def _save_bundle(
    fig: Any,
    out_path: Path,
    *,
    dpi: int = 300,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Save primary PNG output and optional editable-text vector PDF/SVG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight", facecolor="white")
    if save_pdf:
        fig.savefig(str(out_path.with_suffix(".pdf")), bbox_inches="tight", facecolor="white")
    if save_svg:
        fig.savefig(str(out_path.with_suffix(".svg")), bbox_inches="tight", facecolor="white")
    return out_path


def render_ye2019_figure_png(
    sweep: ModeASweepResult,
    out_path: str | Path,
    *,
    sat_levels: tuple[float, ...] = (0.0, 0.08, 0.24, 0.50),
    y_slice_frac: tuple[float, float] = (0.36, 0.64),
    panel_px: int = 440,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Render a Nature-style 4-row x 4-stage pure-tube PyVista plate (Ye et al. 2019 layout).

    Rows (lowercase bold Nature labels ``a``–``d``):
    - **a**: Pore blockage states (Accessible / Ice-plugged / Isolated inaccessible).
    - **b**: Normalized O2 concentration profile (``viridis``, charcoal = blocked/isolated).
    - **c**: Ice saturation profile in CL and MPL channels (gray -> Nature steel-blue).
    - **d**: CL Pt active-site activity (``plasma``, non-catalytic MPL in neutral light gray).
    """
    pv = _import_pyvista()
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch

    out = Path(out_path)
    available = sorted(sweep.snapshots.keys())
    if not available:
        raise ParameterError(
            "sweep.snapshots is empty; run run_mode_a_sweep(..., save_snapshots=True)."
        )

    chosen = [min(available, key=lambda s: abs(s - target)) for target in sat_levels[:4]]
    by_sat = {p.target_liquid_sat: p for p in sweep.points}
    n_cols = len(chosen)

    ly = sweep.network.domain_size_m[1]
    y = sweep.network.pore_coords[:, 1]
    p_keep = (y >= y_slice_frac[0] * ly) & (y <= y_slice_frac[1] * ly)
    p0, p1 = sweep.network.throat_conns[:, 0], sweep.network.throat_conns[:, 1]
    t_keep = p_keep[p0] & p_keep[p1]

    col_tubes = [
        _build_tube_mesh(
            sweep.network,
            t_keep,
            freezing=sweep.snapshots[s][0],
            transport=sweep.snapshots[s][1],
            radius_scale=0.22,
            n_sides=8,
        )
        for s in chosen
    ]

    row_fields: list[tuple[str, TubeColorField, str]] = [
        ("a", "ye_state", "Ice-plugged and isolated pore distributions"),
        ("b", "c_o2", r"Normalized $\mathrm{O}_2$ concentration (GDL top to membrane bottom)"),
        ("c", "ice_sat", "Ice saturation in CL and MPL channels"),
        ("d", "pt_activity", "CL Pt active-site activity (non-catalytic MPL in light gray)"),
    ]
    n_rows = len(row_fields)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plotter = pv.Plotter(
            shape=(n_rows, n_cols),
            off_screen=True,
            window_size=(panel_px * n_cols, panel_px * n_rows),
            border=False,
        )
    plotter.set_background("#ffffff")
    for r_idx, (_, field, _) in enumerate(row_fields):
        for c_idx in range(n_cols):
            plotter.subplot(r_idx, c_idx)
            _populate_tube_subplot(
                plotter,
                sweep.network,
                col_tubes[c_idx],
                color_by=field,
                y_slice_frac=y_slice_frac,
                front_orthographic=True,
                show_interface_line=True,
            )
    full_img = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()

    h_tot, w_tot = full_img.shape[:2]
    tile_h = h_tot // n_rows
    tile_w = w_tot // n_cols

    # Physical Nature double-column width (183 mm = 7.20 in)
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 9.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        nrows=12,
        ncols=n_cols,
        height_ratios=[0.22, 1.0, 0.25, 0.22, 1.0, 0.27, 0.22, 1.0, 0.27, 0.22, 1.0, 0.27],
        hspace=0.18,
        wspace=0.04,
    )

    for r_idx, (panel_letter, _, section_title) in enumerate(row_fields):
        title_row = 3 * r_idx
        img_row = 3 * r_idx + 1

        ax_title = fig.add_subplot(gs[title_row, :])
        ax_title.axis("off")
        ax_title.text(
            0.0,
            0.35,
            panel_letter,
            transform=ax_title.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color="black",
            ha="left",
            va="bottom",
        )
        ax_title.text(
            0.028,
            0.35,
            section_title,
            transform=ax_title.transAxes,
            fontsize=7.5,
            fontweight="bold",
            color=NATURE_PALETTE["charcoal"],
            ha="left",
            va="bottom",
        )

        for c_idx, sat_key in enumerate(chosen):
            ax = fig.add_subplot(gs[img_row, c_idx])
            tile = full_img[
                r_idx * tile_h : (r_idx + 1) * tile_h,
                c_idx * tile_w : (c_idx + 1) * tile_w,
            ]
            pt = by_sat[sat_key]
            ax.imshow(tile)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

            col_header = (
                f"CL ice = {pt.ice_saturation_cl:.2f} (total = {pt.ice_saturation_global:.2f})"
            )
            ax.set_title(col_header, fontsize=6.5, color=NATURE_PALETTE["neutral_dark"], pad=2.5)

            # Calibrated 10 um scale bar positioned cleanly below top-left tile (no overlap on tubes)
            if r_idx == 0 and c_idx == 0:
                bar_frac = 10.0 / (sweep.network.domain_size_m[0] * 1.0e6) * 0.80
                ax.plot(
                    [0.08, 0.08 + bar_frac],
                    [-0.04, -0.04],
                    transform=ax.transAxes,
                    color=NATURE_PALETTE["charcoal"],
                    lw=1.8,
                    clip_on=False,
                )
                ax.text(
                    0.08 + 0.5 * bar_frac,
                    -0.095,
                    "10 μm",
                    transform=ax.transAxes,
                    fontsize=6.2,
                    fontweight="bold",
                    color=NATURE_PALETTE["charcoal"],
                    ha="center",
                    va="top",
                    clip_on=False,
                )

    # Row a legend
    ax_leg0 = fig.add_subplot(gs[2, :])
    ax_leg0.axis("off")
    handles0 = [
        Patch(facecolor=NATURE_PALETTE["teal_open"], edgecolor="none", label="Accessible"),
        Patch(facecolor=NATURE_PALETTE["charcoal"], edgecolor="none", label="Ice-plugged"),
        Patch(
            facecolor=NATURE_PALETTE["vermilion"], edgecolor="none", label="Isolated inaccessible"
        ),
        Patch(
            facecolor=NATURE_PALETTE["amber"],
            edgecolor="none",
            label="CL/MPL interface (z = 10 μm)",
        ),
    ]
    ax_leg0.legend(
        handles=handles0,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handlelength=1.4,
        columnspacing=1.4,
    )

    # Row b legend + viridis O2 colorbar
    ax_leg1 = fig.add_subplot(gs[5, :])
    ax_leg1.axis("off")
    ax_leg1.legend(
        handles=[
            Patch(
                facecolor=NATURE_PALETTE["charcoal"],
                edgecolor="none",
                label="Plugged or inaccessible",
            )
        ],
        loc="center left",
        bbox_to_anchor=(0.08, 0.56),
        frameon=False,
        fontsize=6.5,
    )
    pos1 = ax_leg1.get_position()
    cax1 = fig.add_axes(
        [
            pos1.x0 + 0.50 * pos1.width,
            pos1.y0 + 0.36 * pos1.height,
            0.34 * pos1.width,
            0.32 * pos1.height,
        ]
    )
    cb1 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis"), cax=cax1, orientation="horizontal"
    )
    cb1.outline.set_linewidth(0.6)
    cb1.set_ticks([0.0, 0.5, 1.0])
    cb1.set_ticklabels(["0.0 (Mem)", "0.5", "1.0 (GDL)"])
    cb1.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    # Row c legend + steel-blue ice colorbar
    ax_leg2 = fig.add_subplot(gs[8, :])
    ax_leg2.axis("off")
    ax_leg2.legend(
        handles=[
            Patch(
                facecolor=NATURE_PALETTE["neutral_light"],
                edgecolor=NATURE_PALETTE["neutral_mid"],
                linewidth=0.5,
                label="Dry pore channel",
            )
        ],
        loc="center left",
        bbox_to_anchor=(0.08, 0.56),
        frameon=False,
        fontsize=6.5,
    )
    ice_cmap = ListedColormap(
        [
            NATURE_PALETTE["neutral_light"],
            NATURE_PALETTE["blue_pale"],
            NATURE_PALETTE["blue_soft"],
            NATURE_PALETTE["blue_secondary"],
            NATURE_PALETTE["blue_main"],
        ]
    )
    pos2 = ax_leg2.get_position()
    cax2 = fig.add_axes(
        [
            pos2.x0 + 0.50 * pos2.width,
            pos2.y0 + 0.36 * pos2.height,
            0.34 * pos2.width,
            0.32 * pos2.height,
        ]
    )
    cb2 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap=ice_cmap), cax=cax2, orientation="horizontal"
    )
    cb2.outline.set_linewidth(0.6)
    cb2.set_ticks([0.0, 0.5, 1.0])
    cb2.set_ticklabels(["0.0 (Dry)", "0.5", "1.0 (Ice)"])
    cb2.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    # Row d legend + plasma CL Pt activity colorbar
    ax_leg3 = fig.add_subplot(gs[11, :])
    ax_leg3.axis("off")
    ax_leg3.legend(
        handles=[
            Patch(facecolor=NATURE_PALETTE["charcoal"], edgecolor="none", label="Deactivated CL"),
            Patch(
                facecolor=NATURE_PALETTE["neutral_context"],
                edgecolor=NATURE_PALETTE["neutral_mid"],
                linewidth=0.5,
                label="MPL (no Pt)",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(0.04, 0.56),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.2,
    )
    pos3 = ax_leg3.get_position()
    cax3 = fig.add_axes(
        [
            pos3.x0 + 0.50 * pos3.width,
            pos3.y0 + 0.36 * pos3.height,
            0.34 * pos3.width,
            0.32 * pos3.height,
        ]
    )
    cb3 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="plasma"), cax=cax3, orientation="horizontal"
    )
    cb3.outline.set_linewidth(0.6)
    cb3.set_ticks([0.0, 0.5, 1.0])
    cb3.set_ticklabels(["0.0", "0.5", "1.0 (Active Pt)"])
    cb3.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    _save_bundle(fig, out, dpi=300, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return out


def render_3d_tube_network_png(
    sweep: ModeASweepResult,
    out_path: str | Path,
    *,
    sat_target: float = 0.16,
    panel_px: int = 640,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Render a Nature-style 1x2 isometric 3D pure-tube plate: Blockage state & O2 field."""
    pv = _import_pyvista()
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    out = Path(out_path)
    available = sorted(sweep.snapshots.keys())
    nearest = min(available, key=lambda s: abs(s - sat_target))
    frz, tr = sweep.snapshots[nearest]
    pt = {p.target_liquid_sat: p for p in sweep.points}[nearest]

    ly = sweep.network.domain_size_m[1]
    y = sweep.network.pore_coords[:, 1]
    p_keep = (y >= 0.25 * ly) & (y <= 0.75 * ly)
    p0, p1 = sweep.network.throat_conns[:, 0], sweep.network.throat_conns[:, 1]
    t_keep = p_keep[p0] & p_keep[p1]

    tubes = _build_tube_mesh(
        sweep.network, t_keep, freezing=frz, transport=tr, radius_scale=0.16, n_sides=8
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plotter = pv.Plotter(
            shape=(1, 2),
            off_screen=True,
            window_size=(panel_px * 2, panel_px),
            border=False,
        )
    plotter.set_background("#ffffff")
    for c_idx, field in enumerate(("ye_state", "c_o2")):
        plotter.subplot(0, c_idx)
        _populate_tube_subplot(
            plotter,
            sweep.network,
            tubes,
            color_by=field,  # type: ignore[arg-type]
            y_slice_frac=(0.25, 0.75),
            front_orthographic=False,
            show_interface_line=True,
        )
    full_img = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()

    w_half = full_img.shape[1] // 2
    img_state = full_img[:, :w_half]
    img_o2 = full_img[:, w_half:]

    fig, axes = plt.subplots(1, 2, figsize=(NATURE_DOUBLE_COL_IN, 3.6), dpi=300, facecolor="white")
    axes[0].imshow(img_state)
    axes[0].axis("off")
    axes[0].text(-0.02, 1.03, "a", transform=axes[0].transAxes, fontsize=8.5, fontweight="bold")
    axes[0].set_title(
        f"3D tube blockage (CL ice = {pt.ice_saturation_cl:.2f}, active Pt = {pt.active_pt_ratio:.2f})",
        fontsize=7.2,
        pad=4,
    )
    axes[0].legend(
        handles=[
            Patch(facecolor=NATURE_PALETTE["teal_open"], label="Accessible"),
            Patch(facecolor=NATURE_PALETTE["charcoal"], label="Ice-plugged"),
            Patch(facecolor=NATURE_PALETTE["vermilion"], label="Isolated"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.5, -0.05),
    )

    axes[1].imshow(img_o2)
    axes[1].axis("off")
    axes[1].text(-0.02, 1.03, "b", transform=axes[1].transAxes, fontsize=8.5, fontweight="bold")
    axes[1].set_title(
        rf"3D $\mathrm{{O}}_2$ concentration ($D_{{\mathrm{{eff}},z}} / D_{{\mathrm{{mol}}}}$ = {pt.relative_diffusivity_z:.4f})",
        fontsize=7.4,
        pad=4,
    )
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis"),
        ax=axes[1],
        fraction=0.040,
        pad=0.02,
    )
    cb.outline.set_linewidth(0.6)
    cb.set_label(r"Normalized $\mathrm{O}_2$ concentration", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    fig.tight_layout()
    _save_bundle(fig, out, dpi=300, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return out


def plot_mode_a_summary_png(
    sweep: ModeASweepResult,
    out_path: str | Path,
    *,
    dpi: int = 300,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Plot a Nature-style 1x3 quantitative summary (D_eff, Pt deactivation breakdown, p_c curve)."""
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    out = Path(out_path)

    arr = sweep.as_arrays()
    s_i_glob = arr["s_i_global"]

    fig, axes = plt.subplots(1, 3, figsize=(NATURE_DOUBLE_COL_IN, 2.95), dpi=dpi, facecolor="white")

    # Panel a: Effective O2 diffusivity & percolating gas fraction
    ax = axes[0]
    d0_z = max(float(arr["rel_d_z"][0]), 1e-12)
    ax.plot(
        s_i_glob,
        arr["rel_d_z"] / d0_z,
        "o-",
        color=NATURE_PALETTE["blue_main"],
        lw=1.4,
        ms=3.5,
        label="Through-plane z",
    )
    if np.all(np.isfinite(arr["rel_d_x"])) and arr["rel_d_x"][0] > 0:
        d0_x = float(arr["rel_d_x"][0])
        ax.plot(
            s_i_glob,
            arr["rel_d_x"] / d0_x,
            "s--",
            color=NATURE_PALETTE["teal_dark"],
            lw=1.2,
            ms=3.2,
            label="In-plane x",
        )
    ax.plot(
        s_i_glob,
        arr["percolating_gas_fraction"],
        "^:",
        color=NATURE_PALETTE["amber"],
        lw=1.2,
        ms=3.2,
        label="Percolating gas",
    )
    ax.text(-0.20, 1.18, "a", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Global ice saturation")
    ax.set_ylabel("Normalized diffusivity / open gas")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel b: Three-mechanism Pt deactivation breakdown (Ye et al. 2019)
    ax = axes[1]
    ax.stackplot(
        s_i_glob,
        arr["active_pt_ratio"],
        arr["pt_loss_site_coverage"],
        arr["pt_loss_plugged"],
        arr["pt_loss_inaccessible"],
        labels=[
            "Active Pt",
            "Site coverage",
            "Plugged pores",
            "Isolated pores",
        ],
        colors=[
            NATURE_PALETTE["teal_open"],
            NATURE_PALETTE["amber"],
            NATURE_PALETTE["charcoal"],
            NATURE_PALETTE["vermilion"],
        ],
        alpha=0.90,
    )
    ax.text(-0.20, 1.18, "b", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Global ice saturation")
    ax.set_ylabel("Fraction of total CL Pt area")
    ax.set_ylim(0.0, 1.0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel c: Capillary drainage pressure curve & MPL breakthrough
    ax = axes[2]
    inv = sweep.invasion
    step = max(1, inv.saturation_curve.size // 400)
    ax.plot(
        inv.saturation_curve[::step],
        inv.pc_curve_pa[::step] / 1.0e5,
        "-",
        color=NATURE_PALETTE["blue_main"],
        lw=1.4,
        label="Capillary pressure",
    )
    if inv.mpl_breakthrough_pc_pa is not None:
        bt_bar = inv.mpl_breakthrough_pc_pa / 1.0e5
        ax.axhline(
            bt_bar,
            color=NATURE_PALETTE["vermilion"],
            ls="--",
            lw=1.1,
            label=f"MPL breakthrough ({bt_bar:.1f} bar)",
        )
    ax.text(-0.20, 1.18, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Invaded liquid saturation")
    ax.set_ylabel("Capillary entry pressure (bar)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=1,
        frameon=False,
        fontsize=6.0,
        handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.6, rect=(0.0, 0.0, 1.0, 0.96))
    _save_bundle(fig, out, dpi=dpi, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return out


def render_dynamic_evolution_png(
    result: DynamicPNMResult,
    out_path: str | Path,
    *,
    snapshot_times: tuple[float, ...] | None = None,
    y_slice_frac: tuple[float, float] = (0.35, 0.65),
    panel_px: int = 440,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Render a Nature-style 4-row transient pure-tube evolution plate from a dynamic PNM run.

    Rows (lowercase bold Nature labels ``a``–``d``):
    - **a**: Pore blockage states (Accessible / Ice-plugged / Isolated inaccessible).
    - **b**: Normalized reactive O2 concentration ``c_O2 / c_O2,GDL`` (``viridis``, charcoal = blocked).
    - **c**: Ice saturation in CL and MPL channels (gray -> Nature steel-blue).
    - **d**: CL Pt active-site activity (``plasma``, non-catalytic MPL in neutral light gray).
    """
    pv = _import_pyvista()
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.patches import Patch

    out = Path(out_path)
    available = sorted(result.snapshots.keys())
    if not available:
        raise ParameterError("DynamicPNMResult.snapshots is empty; cannot render evolution plate.")

    if snapshot_times is not None:
        chosen_raw = [
            min(available, key=lambda t: abs(t - target)) for target in snapshot_times[:4]
        ]
        # Preserve requested order while deduplicating identical snaps
        chosen: list[float] = []
        for t in chosen_raw:
            if t not in chosen:
                chosen.append(t)
    else:
        if len(available) <= 4:
            chosen = available
        else:
            idx = np.unique(np.linspace(0, len(available) - 1, 4, dtype=int))
            chosen = [available[int(i)] for i in idx]

    n_cols = len(chosen)
    net = result.network
    ly = net.domain_size_m[1]
    y = net.pore_coords[:, 1]
    p_keep = (y >= y_slice_frac[0] * ly) & (y <= y_slice_frac[1] * ly)
    p0, p1 = net.throat_conns[:, 0], net.throat_conns[:, 1]
    t_keep = p_keep[p0] & p_keep[p1]

    cl_mask = (
        net.region_mask("CL") if "CL" in net.region_names else np.ones(net.n_pores, dtype=bool)
    )
    v_cl = float(np.sum(net.pore_volume[cl_mask]))

    col_tubes = []
    col_cl_ice: list[float] = []
    for t_key in chosen:
        snap = result.snapshots[t_key]
        c_norm = snap.c_o2_pore / max(snap.c_o2_gdl_mol_per_m3, 1e-30)
        col_tubes.append(
            _build_tube_mesh(
                net,
                t_keep,
                freezing=snap.freezing,
                transport=snap.transport,
                c_o2_norm_pore=c_norm,
                radius_scale=0.22,
                n_sides=8,
            )
        )
        s_i_cl = float(np.sum(net.pore_volume[cl_mask] * snap.s_i_pore[cl_mask])) / max(v_cl, 1e-30)
        col_cl_ice.append(s_i_cl)

    row_fields: list[tuple[str, TubeColorField, str]] = [
        ("a", "ye_state", "Transient ice-plugged and isolated pore distributions"),
        (
            "b",
            "c_o2",
            r"Normalized reactive $\mathrm{O}_2$ concentration ($c_{\mathrm{O}_2} / c_{\mathrm{O}_2,\mathrm{GDL}}$)",
        ),
        ("c", "ice_sat", "Transient ice saturation in CL and MPL channels"),
        ("d", "pt_activity", "CL Pt active-site activity (non-catalytic MPL in light gray)"),
    ]
    n_rows = len(row_fields)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        plotter = pv.Plotter(
            shape=(n_rows, n_cols),
            off_screen=True,
            window_size=(panel_px * n_cols, panel_px * n_rows),
            border=False,
        )
    plotter.set_background("#ffffff")
    for r_idx, (_, field, _) in enumerate(row_fields):
        for c_idx in range(n_cols):
            plotter.subplot(r_idx, c_idx)
            _populate_tube_subplot(
                plotter,
                net,
                col_tubes[c_idx],
                color_by=field,
                y_slice_frac=y_slice_frac,
                front_orthographic=True,
                show_interface_line=True,
            )
    full_img = np.asarray(plotter.screenshot(return_img=True))
    plotter.close()

    h_tot, w_tot = full_img.shape[:2]
    tile_h = h_tot // n_rows
    tile_w = w_tot // n_cols

    fig = plt.figure(figsize=(NATURE_DOUBLE_COL_IN, 9.6), dpi=300, facecolor="white")
    gs = fig.add_gridspec(
        nrows=12,
        ncols=n_cols,
        height_ratios=[0.22, 1.0, 0.25, 0.22, 1.0, 0.27, 0.22, 1.0, 0.27, 0.22, 1.0, 0.27],
        hspace=0.18,
        wspace=0.04,
    )

    for r_idx, (panel_letter, _, section_title) in enumerate(row_fields):
        title_row = 3 * r_idx
        img_row = 3 * r_idx + 1

        ax_title = fig.add_subplot(gs[title_row, :])
        ax_title.axis("off")
        ax_title.text(
            0.0,
            0.35,
            panel_letter,
            transform=ax_title.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color="black",
            ha="left",
            va="bottom",
        )
        ax_title.text(
            0.028,
            0.35,
            section_title,
            transform=ax_title.transAxes,
            fontsize=7.5,
            fontweight="bold",
            color=NATURE_PALETTE["charcoal"],
            ha="left",
            va="bottom",
        )

        for c_idx, t_key in enumerate(chosen):
            ax = fig.add_subplot(gs[img_row, c_idx])
            tile = full_img[
                r_idx * tile_h : (r_idx + 1) * tile_h,
                c_idx * tile_w : (c_idx + 1) * tile_w,
            ]
            ax.imshow(tile)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

            col_header = f"t = {t_key:.1f} s (CL ice = {col_cl_ice[c_idx]:.2f})"
            ax.set_title(col_header, fontsize=6.5, color=NATURE_PALETTE["neutral_dark"], pad=2.5)

            if r_idx == 0 and c_idx == 0:
                bar_frac = 10.0 / (net.domain_size_m[0] * 1.0e6) * 0.80
                ax.plot(
                    [0.08, 0.08 + bar_frac],
                    [-0.04, -0.04],
                    transform=ax.transAxes,
                    color=NATURE_PALETTE["charcoal"],
                    lw=1.8,
                    clip_on=False,
                )
                ax.text(
                    0.08 + 0.5 * bar_frac,
                    -0.095,
                    "10 μm",
                    transform=ax.transAxes,
                    fontsize=6.2,
                    fontweight="bold",
                    color=NATURE_PALETTE["charcoal"],
                    ha="center",
                    va="top",
                    clip_on=False,
                )

    # Row a legend
    ax_leg0 = fig.add_subplot(gs[2, :])
    ax_leg0.axis("off")
    ax_leg0.legend(
        handles=[
            Patch(facecolor=NATURE_PALETTE["teal_open"], edgecolor="none", label="Accessible"),
            Patch(facecolor=NATURE_PALETTE["charcoal"], edgecolor="none", label="Ice-plugged"),
            Patch(
                facecolor=NATURE_PALETTE["vermilion"],
                edgecolor="none",
                label="Isolated inaccessible",
            ),
            Patch(
                facecolor=NATURE_PALETTE["amber"],
                edgecolor="none",
                label="CL/MPL interface (z = 10 μm)",
            ),
        ],
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handlelength=1.4,
        columnspacing=1.4,
    )

    # Row b legend + viridis O2 colorbar
    ax_leg1 = fig.add_subplot(gs[5, :])
    ax_leg1.axis("off")
    ax_leg1.legend(
        handles=[
            Patch(
                facecolor=NATURE_PALETTE["charcoal"],
                edgecolor="none",
                label="Plugged or inaccessible",
            )
        ],
        loc="center left",
        bbox_to_anchor=(0.08, 0.56),
        frameon=False,
        fontsize=6.5,
    )
    pos1 = ax_leg1.get_position()
    cax1 = fig.add_axes(
        [
            pos1.x0 + 0.50 * pos1.width,
            pos1.y0 + 0.36 * pos1.height,
            0.34 * pos1.width,
            0.32 * pos1.height,
        ]
    )
    cb1 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="viridis"), cax=cax1, orientation="horizontal"
    )
    cb1.outline.set_linewidth(0.6)
    cb1.set_ticks([0.0, 0.5, 1.0])
    cb1.set_ticklabels(["0.0 (Depleted)", "0.5", "1.0 (GDL)"])
    cb1.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    # Row c legend + steel-blue ice colorbar
    ax_leg2 = fig.add_subplot(gs[8, :])
    ax_leg2.axis("off")
    ax_leg2.legend(
        handles=[
            Patch(
                facecolor=NATURE_PALETTE["neutral_light"],
                edgecolor=NATURE_PALETTE["neutral_mid"],
                linewidth=0.5,
                label="Dry pore channel",
            )
        ],
        loc="center left",
        bbox_to_anchor=(0.08, 0.56),
        frameon=False,
        fontsize=6.5,
    )
    ice_cmap = ListedColormap(
        [
            NATURE_PALETTE["neutral_light"],
            NATURE_PALETTE["blue_pale"],
            NATURE_PALETTE["blue_soft"],
            NATURE_PALETTE["blue_secondary"],
            NATURE_PALETTE["blue_main"],
        ]
    )
    pos2 = ax_leg2.get_position()
    cax2 = fig.add_axes(
        [
            pos2.x0 + 0.50 * pos2.width,
            pos2.y0 + 0.36 * pos2.height,
            0.34 * pos2.width,
            0.32 * pos2.height,
        ]
    )
    cb2 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap=ice_cmap), cax=cax2, orientation="horizontal"
    )
    cb2.outline.set_linewidth(0.6)
    cb2.set_ticks([0.0, 0.5, 1.0])
    cb2.set_ticklabels(["0.0 (Dry)", "0.5", "1.0 (Ice)"])
    cb2.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    # Row d legend + plasma CL Pt activity colorbar
    ax_leg3 = fig.add_subplot(gs[11, :])
    ax_leg3.axis("off")
    ax_leg3.legend(
        handles=[
            Patch(facecolor=NATURE_PALETTE["charcoal"], edgecolor="none", label="Deactivated CL"),
            Patch(
                facecolor=NATURE_PALETTE["neutral_context"],
                edgecolor=NATURE_PALETTE["neutral_mid"],
                linewidth=0.5,
                label="MPL (no Pt)",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(0.04, 0.56),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.2,
    )
    pos3 = ax_leg3.get_position()
    cax3 = fig.add_axes(
        [
            pos3.x0 + 0.50 * pos3.width,
            pos3.y0 + 0.36 * pos3.height,
            0.34 * pos3.width,
            0.32 * pos3.height,
        ]
    )
    cb3 = fig.colorbar(
        ScalarMappable(norm=Normalize(0.0, 1.0), cmap="plasma"), cax=cax3, orientation="horizontal"
    )
    cb3.outline.set_linewidth(0.6)
    cb3.set_ticks([0.0, 0.5, 1.0])
    cb3.set_ticklabels(["0.0", "0.5", "1.0 (Active Pt)"])
    cb3.ax.tick_params(labelsize=6.0, width=0.6, length=2.2)

    _save_bundle(fig, out, dpi=300, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return out


def plot_dynamic_summary_png(
    result: DynamicPNMResult,
    out_path: str | Path,
    *,
    dpi: int = 300,
    save_pdf: bool = False,
    save_svg: bool = False,
) -> Path:
    """Plot a Nature-style 1x3 transient quantitative summary for a dynamic PNM cold-start run.

    Panels:
    - **a**: Transient CL ice, global ice, and supercooled CL liquid saturation vs time.
    - **b**: Normalized apparent current, through-plane O2 diffusivity, and percolating gas
      fraction vs CL ice saturation (highlighting two-stage deactivation).
    - **c**: Transient 3-mechanism CL Pt deactivation breakdown (active / site / plugged / isolated).
    """
    plt = _import_matplotlib()
    apply_nature_style(font_size=7.0, axes_linewidth=0.8)
    out = Path(out_path)

    t = result.times_s
    sc = result.scalars
    s_i_cl = sc["ice_saturation_cl"]
    s_i_glob = sc["ice_saturation_global"]
    s_l_cl = sc["liquid_saturation_cl"]
    i_app = sc["apparent_current_a_per_m2"]
    rel_d = sc["relative_diffusivity_z"]

    fig, axes = plt.subplots(1, 3, figsize=(NATURE_DOUBLE_COL_IN, 2.95), dpi=dpi, facecolor="white")

    # Panel a: Transient multiphase water/ice evolution
    ax = axes[0]
    ax.plot(t, s_i_cl, "-", color=NATURE_PALETTE["blue_main"], lw=1.4, label="CL ice")
    ax.plot(t, s_i_glob, "-.", color=NATURE_PALETTE["blue_soft"], lw=1.2, label="Global ice")
    ax.plot(t, s_l_cl, "--", color=NATURE_PALETTE["teal_open"], lw=1.4, label="CL supercooled liq.")
    ax.text(-0.20, 1.18, "a", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pore saturation")
    y_top = max(float(np.max(s_i_cl)), float(np.max(s_l_cl)), 0.1) * 1.12
    ax.set_ylim(-0.01, min(1.05, y_top))
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel b: Two-stage electrochemical & transport decay vs CL ice saturation
    ax = axes[1]
    i0 = max(float(i_app[0]), 1e-12)
    d0 = max(float(rel_d[0]), 1e-12)
    ax.plot(
        s_i_cl,
        i_app / i0,
        "-",
        color=NATURE_PALETTE["vermilion"],
        lw=1.4,
        label=r"Current $I / I_0$",
    )
    ax.plot(
        s_i_cl,
        rel_d / d0,
        "--",
        color=NATURE_PALETTE["blue_main"],
        lw=1.3,
        label=r"$\mathrm{O}_2$ diff. $D_z / D_{z,0}$",
    )
    ax.plot(
        s_i_cl,
        sc["percolating_gas_fraction"],
        ":",
        color=NATURE_PALETTE["amber"],
        lw=1.3,
        label="Percolating gas",
    )
    ax.text(-0.20, 1.18, "b", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("CL ice saturation")
    ax.set_ylabel("Normalized performance")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # Panel c: Transient 3-mechanism CL Pt deactivation stacked area
    ax = axes[2]
    ax.stackplot(
        t,
        sc["active_pt_ratio"],
        sc["pt_loss_site_coverage"],
        sc["pt_loss_plugged"],
        sc["pt_loss_inaccessible"],
        labels=[
            "Active Pt",
            "Site coverage",
            "Plugged pores",
            "Isolated pores",
        ],
        colors=[
            NATURE_PALETTE["teal_open"],
            NATURE_PALETTE["amber"],
            NATURE_PALETTE["charcoal"],
            NATURE_PALETTE["vermilion"],
        ],
        alpha=0.90,
    )
    ax.text(-0.20, 1.18, "c", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Fraction of total CL Pt area")
    ax.set_ylim(0.0, 1.0)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    fig.tight_layout(w_pad=1.6, rect=(0.0, 0.0, 1.0, 0.96))
    _save_bundle(fig, out, dpi=dpi, save_pdf=save_pdf, save_svg=save_svg)
    plt.close(fig)
    return out
