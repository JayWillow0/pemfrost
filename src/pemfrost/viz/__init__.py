"""Nature-style visualization utilities (pure-tube PyVista PNG/PDF and Matplotlib summaries)."""

from __future__ import annotations

from pemfrost.viz.micro_pyvista import (
    NATURE_DOUBLE_COL_IN,
    NATURE_PALETTE,
    TubeColorField,
    apply_nature_style,
    plot_dynamic_summary_png,
    plot_mode_a_summary_png,
    render_3d_tube_network_png,
    render_dynamic_evolution_png,
    render_ye2019_figure_png,
)

__all__ = [
    "NATURE_DOUBLE_COL_IN",
    "NATURE_PALETTE",
    "TubeColorField",
    "apply_nature_style",
    "plot_dynamic_summary_png",
    "plot_mode_a_summary_png",
    "render_3d_tube_network_png",
    "render_dynamic_evolution_png",
    "render_ye2019_figure_png",
]
