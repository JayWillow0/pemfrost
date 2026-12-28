"""Online two-way in-time-step coupling between 1D macroscale MEA DAE and 3D CL/MPL PNM.

Couples :class:`pemfrost.macro.MacroModel` / :class:`pemfrost.macro.MacroSolver`
with a 3D :class:`pemfrost.micro.PorousNetwork` (CL or CL+MPL) without modifying
``pemfrost.micro`` and using only optional runtime CasADi symbolic cell-field
overrides in ``pemfrost.macro`` (zero CasADi graph recompilation per step).

Two online coupling strategies are supported:

- ``"explicit_event"``: event-triggered explicit operator splitting with
  under-relaxation ``alpha`` and consistent DAE algebraic re-synchronization
  whenever slice ice saturation or temperature changes exceed configured thresholds.
- ``"picard_tight"`` (default): true in-time-step Picard fixed-point iteration
  re-integrating ``(x_n, z_n) -> (x_{n+1}, z_{n+1})`` until relative residuals
  on coupled slice diffusivities and cathode ECSA availability converge below
  ``picard_tol``.

Spatial alignment maps 1D cathode CL cells proportionally onto the 3D network's
CL region and cathode MPL cells onto the MPL region along the shared through-plane
coordinate (membrane -> CL -> MPL -> GDL), preserving full interfacial connectivity
across the CL/MPL boundary so interfacial ice-wall percolation cutoffs propagate
directly into the 1D macroscale model.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from pemfrost.core.exceptions import ParameterError, SolverConvergenceError
from pemfrost.core.manifest import SimulationResult, TerminationInfo
from pemfrost.macro.events import EventSpec
from pemfrost.macro.geometry import LayerStack
from pemfrost.macro.model import MacroModel
from pemfrost.macro.protocols import ConstantCurrent, OperatingProtocol, PiecewiseProfile
from pemfrost.macro.solver import (
    ExternalCellFieldSpec,
    MacroSolver,
    SolverOptions,
    _eval_event_indicator,
)
from pemfrost.micro.dynamic import DynamicSnapshot
from pemfrost.micro.freezing import R_MOL_O2_M, FreezingResult, evaluate_ice_growth_rule
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import (
    PORE_ACCESSIBLE,
    GasTransportResult,
    evaluate_throat_conductance,
    prune_dead_clusters,
)
from pemfrost.physics.constants import FARADAY, M_O2, T_MELT_WATER
from pemfrost.physics.phase_change import freeze_temperature_gibbs_thomson
from pemfrost.physics.transport import (
    bosanquet_diffusivity,
    water_density_ice_constant,
    water_density_liquid_constant,
)
from pemfrost.presets.macro_presets import Preset

OnlineCouplingMode = Literal["explicit_event", "picard_tight"]
ZeroIceCalibrationMode = Literal["relative_to_dry", "absolute"]


@dataclass(frozen=True)
class OnlineCouplingConfig:
    """Configuration for online two-way micro-macro cold-start coupling."""

    coupling_mode: OnlineCouplingMode = "picard_tight"
    dt_step_s: float = 1.0
    relax_alpha: float = 0.5
    ice_trigger_tol: float = 0.005
    temp_trigger_tol_k: float = 0.5
    picard_max_iter: int = 8
    picard_tol: float = 1.0e-3
    d_rel_floor: float = 1.0e-6
    ecsa_floor: float = 1.0e-4
    zero_ice_calibration_mode: ZeroIceCalibrationMode = "relative_to_dry"
    couple_mpl: bool = True
    couple_vapor_diffusivity: bool = True
    couple_n2_diffusivity: bool = True
    ice_growth_rule: str = "throat_plugging"
    conductance_model: str = "bosanquet_restricted"
    tpb_model: str = "volume_saturation"
    tpb_beta_ice: float = 1.0
    tpb_beta_liquid: float = 0.0
    use_gibbs_thomson: bool = True
    freeze_priority_seed: int = 0
    solve_reactive_o2_diagnostic: bool = True
    localize_cl_slices: bool = False
    snapshot_times_s: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.coupling_mode not in ("explicit_event", "picard_tight"):
            raise ParameterError(
                f"Unsupported coupling_mode '{self.coupling_mode}'; "
                "expected 'explicit_event' or 'picard_tight'."
            )
        if self.zero_ice_calibration_mode not in ("relative_to_dry", "absolute"):
            raise ParameterError(
                f"Unsupported zero_ice_calibration_mode '{self.zero_ice_calibration_mode}'; "
                "expected 'relative_to_dry' or 'absolute'."
            )
        if self.dt_step_s <= 0.0:
            raise ParameterError(f"dt_step_s must be positive, got {self.dt_step_s}.")
        if not (0.0 < self.relax_alpha <= 1.0):
            raise ParameterError(f"relax_alpha must lie in (0, 1], got {self.relax_alpha}.")
        if self.ice_trigger_tol < 0.0 or self.temp_trigger_tol_k < 0.0:
            raise ParameterError("Event trigger tolerances must be non-negative.")
        if self.picard_max_iter < 1:
            raise ParameterError(f"picard_max_iter must be >= 1, got {self.picard_max_iter}.")
        if self.picard_tol <= 0.0:
            raise ParameterError(f"picard_tol must be > 0, got {self.picard_tol}.")
        if self.d_rel_floor <= 0.0 or self.ecsa_floor <= 0.0:
            raise ParameterError("d_rel_floor and ecsa_floor must be strictly positive.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize coupling configuration options to a plain JSON-safe dictionary."""
        return {
            "coupling_mode": self.coupling_mode,
            "dt_step_s": self.dt_step_s,
            "relax_alpha": self.relax_alpha,
            "ice_trigger_tol": self.ice_trigger_tol,
            "temp_trigger_tol_k": self.temp_trigger_tol_k,
            "picard_max_iter": self.picard_max_iter,
            "picard_tol": self.picard_tol,
            "d_rel_floor": self.d_rel_floor,
            "ecsa_floor": self.ecsa_floor,
            "zero_ice_calibration_mode": self.zero_ice_calibration_mode,
            "couple_mpl": self.couple_mpl,
            "couple_vapor_diffusivity": self.couple_vapor_diffusivity,
            "couple_n2_diffusivity": self.couple_n2_diffusivity,
            "ice_growth_rule": self.ice_growth_rule,
            "conductance_model": self.conductance_model,
            "tpb_model": self.tpb_model,
            "tpb_beta_ice": self.tpb_beta_ice,
            "tpb_beta_liquid": self.tpb_beta_liquid,
            "use_gibbs_thomson": self.use_gibbs_thomson,
            "freeze_priority_seed": self.freeze_priority_seed,
            "solve_reactive_o2_diagnostic": self.solve_reactive_o2_diagnostic,
            "localize_cl_slices": self.localize_cl_slices,
        }


@dataclass(frozen=True)
class SpatialSliceMap:
    """Layer-consistent 1D-macro-cell to 3D-PNM-slice mapping (membrane -> CL -> MPL -> GDL)."""

    ccl_cell_indices: tuple[int, ...]
    cmpl_cell_indices: tuple[int, ...]
    coupled_cell_indices: tuple[int, ...]
    slice_pore_indices: tuple[np.ndarray, ...]
    slice_cutplane_throats: tuple[tuple[np.ndarray, ...], ...]
    slice_z_edges_m: np.ndarray  # shape (n_slices + 1,)
    slice_z_centers_m: np.ndarray  # shape (n_slices,)
    slice_thickness_m: np.ndarray  # shape (n_slices,)
    slice_is_cl: np.ndarray  # bool shape (n_slices,)

    @property
    def n_slices(self) -> int:
        """Total number of coupled through-plane macro-micro slices."""
        return len(self.coupled_cell_indices)

    @property
    def n_ccl_slices(self) -> int:
        """Number of coupled slices belonging to the cathode catalyst layer."""
        return len(self.ccl_cell_indices)


@dataclass
class OnlineCoupledResult:
    """Combined result bundle from an online two-way micro-macro cold-start simulation."""

    macro_result: SimulationResult
    network: PorousNetwork
    coupling_config: OnlineCouplingConfig
    slice_map: SpatialSliceMap
    d_o2_rel_history: np.ndarray  # shape (n_times, n_slices)
    f_ecsa_history: np.ndarray  # shape (n_times, n_ccl_slices)
    micro_d_global_history: np.ndarray  # shape (n_times,)
    micro_reactive_current_history: np.ndarray  # shape (n_times,)
    micro_o2_max_rel_residual: float
    n_micro_updates: int
    n_picard_iters_total: int
    max_picard_residual: float
    picard_iters_per_step: np.ndarray
    snapshots: dict[float, DynamicSnapshot]
    wall_time_s: float
    n_picard_backoffs: int = 0
    n_step_backoffs: int = 0
    n_failed_refinements: int = 0
    n_failed_refinement_updates: int = 0
    max_gt_unfrozen_fraction: float = 0.0


def build_spatial_slice_map(
    stack: LayerStack,
    network: PorousNetwork,
    *,
    couple_mpl: bool = True,
) -> SpatialSliceMap:
    """Map 1D cathode CL (and optionally MPL) cells onto proportional 3D PNM slices.

    Both ``LayerStack`` (cathode side: MEM -> CL -> MPL -> GDL) and ``PorousNetwork``
    (``z``: membrane -> CL -> MPL -> GDL) share the exact same through-plane ordering.
    Proportional layer-wise mapping ensures CL pores map exclusively to CL macro cells
    and MPL pores exclusively to MPL macro cells without cross-interface leakage.
    """
    ccl_idx = tuple(int(i) for i in np.flatnonzero(stack.is_cathode_cl))
    if not ccl_idx:
        raise ParameterError("Macro LayerStack has no cathode CL cells to couple.")
    if "CL" not in network.region_names:
        raise ParameterError("Micro PorousNetwork must contain a 'CL' region for coupling.")

    sides_arr = np.asarray(stack.cell_sides)
    kinds_arr = np.asarray(stack.cell_kinds)
    mpl_mask_macro = (sides_arr == "cathode") & (kinds_arr == "MPL")
    has_macro_mpl = bool(np.any(mpl_mask_macro))
    has_micro_mpl = "MPL" in network.region_names
    use_mpl = couple_mpl and has_macro_mpl and has_micro_mpl
    cmpl_idx = tuple(int(i) for i in np.flatnonzero(mpl_mask_macro)) if use_mpl else ()

    z_p = network.pore_coords[:, 2]
    conns = network.throat_conns
    z_p0 = z_p[conns[:, 0]]
    z_p1 = z_p[conns[:, 1]]
    z_lo_t = np.minimum(z_p0, z_p1)
    z_hi_t = np.maximum(z_p0, z_p1)

    slice_pores: list[np.ndarray] = []
    slice_cut_throats: list[tuple[np.ndarray, ...]] = []
    z_edges_list: list[float] = []
    is_cl_list: list[bool] = []

    def _partition_region(
        cell_ids: tuple[int, ...],
        region_mask: np.ndarray,
        z_start: float,
        z_end: float,
        is_cl: bool,
    ) -> None:
        reg_pores = np.flatnonzero(region_mask)
        if reg_pores.size < len(cell_ids):
            raise ParameterError(
                f"Micro region has only {reg_pores.size} pores for {len(cell_ids)} macro cells."
            )
        # Proportional macro cell fractions within this layer
        dx_layer = np.asarray([stack.dx_m[c] for c in cell_ids], dtype=float)
        frac_edges = np.concatenate(([0.0], np.cumsum(dx_layer) / float(np.sum(dx_layer))))
        local_z_edges = z_start + frac_edges * (z_end - z_start)

        if not z_edges_list:
            z_edges_list.append(float(local_z_edges[0]))

        z_reg = z_p[reg_pores]
        n_c = len(cell_ids)
        for k in range(n_c):
            zlo = float(local_z_edges[k])
            zhi = float(local_z_edges[k + 1])
            z_edges_list.append(zhi)
            if k < n_c - 1:
                sel = reg_pores[(z_reg >= zlo) & (z_reg < zhi)]
            else:
                sel = reg_pores[(z_reg >= zlo) & (z_reg <= zhi + 1e-15)]
            if sel.size == 0:
                raise ParameterError(
                    f"Micro region slice {k} ({zlo:.4e}..{zhi:.4e} m) contains 0 pores; "
                    "coarsen the macro layer discretization or use a denser pore network "
                    "to maintain strictly disjoint slice ownership."
                )
            slice_pores.append(sel.astype(np.int64))
            # Throats crossing three interior cut-planes (25%, 50%, 75%) of the slice
            planes_k: list[np.ndarray] = []
            t_mid = 0.5 * (z_p0 + z_p1)
            for frac in (0.25, 0.50, 0.75):
                zcut = zlo + frac * (zhi - zlo)
                cross = np.flatnonzero((z_lo_t <= zcut) & (z_hi_t >= zcut))
                if cross.size == 0:
                    cross = np.flatnonzero((t_mid >= zlo) & (t_mid <= zhi))
                planes_k.append(cross.astype(np.int64))
            slice_cut_throats.append(tuple(planes_k))
            is_cl_list.append(is_cl)

    cl_mask = network.region_mask("CL")
    z_ifaces = network.metadata.get("z_interfaces_m")
    if use_mpl:
        mpl_mask = network.region_mask("MPL")
        # Prefer exact geometric CL/MPL interface from network metadata when present
        if isinstance(z_ifaces, (list, tuple)) and len(z_ifaces) >= 2:
            z_iface = float(z_ifaces[1])
        else:
            z_cl_max = float(np.max(z_p[cl_mask]))
            z_mpl_min = float(np.min(z_p[mpl_mask]))
            z_iface = 0.5 * (z_cl_max + z_mpl_min)
        z_top = float(network.domain_size_m[2])
        _partition_region(ccl_idx, cl_mask, 0.0, z_iface, is_cl=True)
        _partition_region(cmpl_idx, mpl_mask, z_iface, z_top, is_cl=False)
    else:
        if has_micro_mpl and isinstance(z_ifaces, (list, tuple)) and len(z_ifaces) >= 2:
            z_cl_top = float(z_ifaces[1])
        else:
            z_cl_top = (
                float(np.max(z_p[cl_mask])) if has_micro_mpl else float(network.domain_size_m[2])
            )
        _partition_region(ccl_idx, cl_mask, 0.0, z_cl_top, is_cl=True)

    z_edges = np.asarray(z_edges_list, dtype=float)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    z_thick = np.maximum(z_edges[1:] - z_edges[:-1], 1e-12)

    all_assigned = np.concatenate(slice_pores)
    if np.unique(all_assigned).size != all_assigned.size:
        raise ParameterError(
            "Spatial slice partitioning produced overlapping pore ownership across slices."
        )

    return SpatialSliceMap(
        ccl_cell_indices=ccl_idx,
        cmpl_cell_indices=cmpl_idx,
        coupled_cell_indices=ccl_idx + cmpl_idx,
        slice_pore_indices=tuple(slice_pores),
        slice_cutplane_throats=tuple(slice_cut_throats),
        slice_z_edges_m=z_edges,
        slice_z_centers_m=z_centers,
        slice_thickness_m=z_thick,
        slice_is_cl=np.asarray(is_cl_list, dtype=bool),
    )


def _solve_network_diffusion_profile(
    network: PorousNetwork,
    g_o2: np.ndarray,
    accessible_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Solve steady pure O2 diffusion (c_gdl = 1, c_mem = 0) on the accessible pore graph.

    Returns ``(c_norm, total_flux_per_unit_dc)`` where ``total_flux_per_unit_dc`` has
    units of conductance [m^3/s] for unit concentration difference.
    """
    n_p = network.n_pores
    supply = network.boundary_labels["gdl"] & accessible_mask
    target = network.boundary_labels["membrane"] & accessible_mask
    if not (np.any(supply) and np.any(target)):
        return np.zeros(n_p, dtype=float), 0.0

    conns = network.throat_conns
    p0 = conns[:, 0]
    p1 = conns[:, 1]
    active_t = (g_o2 > 0.0) & accessible_mask[p0] & accessible_mask[p1]
    if not np.any(active_t):
        return np.zeros(n_p, dtype=float), 0.0

    a0 = p0[active_t]
    a1 = p1[active_t]
    ag = g_o2[active_t]

    dirichlet = supply | target
    interior = accessible_mask & (~dirichlet)
    c_norm = np.zeros(n_p, dtype=float)
    c_norm[supply] = 1.0
    c_norm[target] = 0.0

    if np.any(interior):
        int_nodes = np.flatnonzero(interior)
        n_int = int_nodes.size
        node_map = np.full(n_p, -1, dtype=np.int64)
        node_map[int_nodes] = np.arange(n_int, dtype=np.int64)

        diag = np.zeros(n_int, dtype=float)
        rhs = np.zeros(n_int, dtype=float)
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        m0 = node_map[a0]
        m1 = node_map[a1]

        # Both interior
        both = (m0 >= 0) & (m1 >= 0)
        if np.any(both):
            r0 = m0[both]
            r1 = m1[both]
            gb = ag[both]
            np.add.at(diag, r0, gb)
            np.add.at(diag, r1, gb)
            rows.extend([r0, r1])
            cols.extend([r1, r0])
            vals.extend([-gb, -gb])

        # One interior, one Dirichlet
        only0 = (m0 >= 0) & (m1 < 0)
        if np.any(only0):
            r0 = m0[only0]
            gb = ag[only0]
            np.add.at(diag, r0, gb)
            np.add.at(rhs, r0, gb * c_norm[a1[only0]])

        only1 = (m1 >= 0) & (m0 < 0)
        if np.any(only1):
            r1 = m1[only1]
            gb = ag[only1]
            np.add.at(diag, r1, gb)
            np.add.at(rhs, r1, gb * c_norm[a0[only1]])

        # Tiny diagonal safeguard only for disconnected numerical islands (already pruned)
        idx_diag = np.arange(n_int, dtype=np.int64)
        rows.append(idx_diag)
        cols.append(idx_diag)
        vals.append(np.maximum(diag, 1e-30))

        mat = csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_int, n_int),
        )
        c_int = np.asarray(spsolve(mat, rhs), dtype=float)
        if not np.all(np.isfinite(c_int)):
            raise SolverConvergenceError("Non-finite solution in PNM steady O2 diffusion solve.")
        if float(np.min(c_int)) < -1e-9 or float(np.max(c_int)) > 1.0 + 1e-9:
            raise SolverConvergenceError(
                f"PNM steady diffusion solve violated discrete maximum principle: "
                f"[{float(np.min(c_int)):.3e}, {float(np.max(c_int)):.3e}]."
            )
        c_norm[int_nodes] = np.clip(c_int, 0.0, 1.0)

    # Total molar flux leaving the GDL supply boundary (exact nodal balance)
    s0 = supply[a0] & (~supply[a1])
    s1 = supply[a1] & (~supply[a0])
    j_gdl = float(
        np.sum(ag[s0] * (c_norm[a0[s0]] - c_norm[a1[s0]]))
        + np.sum(ag[s1] * (c_norm[a1[s1]] - c_norm[a0[s1]]))
    )
    return c_norm, max(j_gdl, 0.0)


def _solve_reactive_o2_diagnostic(
    network: PorousNetwork,
    g_o2: np.ndarray,
    accessible_mask: np.ndarray,
    pore_pt_activity: np.ndarray,
    c_o2_gdl_mol_per_m3: float,
    k_rxn_pore_m3_per_s: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Solve steady reactive O2 transport on accessible pores for micro-macro diagnostics.

    Returns ``(apparent_current_a_per_m2, o2_conservation_rel_residual, c_o2_pore)``.
    """
    n_p = network.n_pores
    supply = network.boundary_labels["gdl"] & accessible_mask
    if not np.any(supply) or c_o2_gdl_mol_per_m3 <= 0.0:
        return 0.0, 0.0, np.zeros(n_p, dtype=float)

    conns = network.throat_conns
    p0 = conns[:, 0]
    p1 = conns[:, 1]
    active_t = (g_o2 > 0.0) & accessible_mask[p0] & accessible_mask[p1]
    a0 = p0[active_t]
    a1 = p1[active_t]
    ag = g_o2[active_t]

    interior = accessible_mask & (~supply)
    c_o2 = np.zeros(n_p, dtype=float)
    c_o2[supply] = c_o2_gdl_mol_per_m3

    if np.any(interior):
        int_nodes = np.flatnonzero(interior)
        n_int = int_nodes.size
        node_map = np.full(n_p, -1, dtype=np.int64)
        node_map[int_nodes] = np.arange(n_int, dtype=np.int64)

        diag = k_rxn_pore_m3_per_s[int_nodes].copy()
        rhs = np.zeros(n_int, dtype=float)
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []

        m0 = node_map[a0]
        m1 = node_map[a1]

        both = (m0 >= 0) & (m1 >= 0)
        if np.any(both):
            r0 = m0[both]
            r1 = m1[both]
            gb = ag[both]
            np.add.at(diag, r0, gb)
            np.add.at(diag, r1, gb)
            rows.extend([r0, r1])
            cols.extend([r1, r0])
            vals.extend([-gb, -gb])

        only0 = (m0 >= 0) & (m1 < 0)
        if np.any(only0):
            r0 = m0[only0]
            gb = ag[only0]
            np.add.at(diag, r0, gb)
            np.add.at(rhs, r0, gb * c_o2_gdl_mol_per_m3)

        only1 = (m1 >= 0) & (m0 < 0)
        if np.any(only1):
            r1 = m1[only1]
            gb = ag[only1]
            np.add.at(diag, r1, gb)
            np.add.at(rhs, r1, gb * c_o2_gdl_mol_per_m3)

        idx_diag = np.arange(n_int, dtype=np.int64)
        rows.append(idx_diag)
        cols.append(idx_diag)
        vals.append(np.maximum(diag, 1e-30))

        mat = csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_int, n_int),
        )
        c_int = np.asarray(spsolve(mat, rhs), dtype=float)
        if not np.all(np.isfinite(c_int)):
            raise SolverConvergenceError("Non-finite solution in PNM reactive O2 solve.")
        if float(np.min(c_int)) < -1e-9 * max(c_o2_gdl_mol_per_m3, 1.0):
            raise SolverConvergenceError(
                f"PNM reactive O2 solve produced negative concentration: {float(np.min(c_int)):.3e}."
            )
        c_o2[int_nodes] = np.maximum(c_int, 0.0)

    r_o2_int = k_rxn_pore_m3_per_s[interior] * c_o2[interior]
    r_o2_sup = k_rxn_pore_m3_per_s[supply] * c_o2[supply]
    r_o2_tot = float(np.sum(r_o2_int) + np.sum(r_o2_sup))

    s0 = supply[a0] & (~supply[a1])
    s1 = supply[a1] & (~supply[a0])
    j_diff_gdl = float(
        np.sum(ag[s0] * (c_o2[a0[s0]] - c_o2[a1[s0]]))
        + np.sum(ag[s1] * (c_o2[a1[s1]] - c_o2[a0[s1]]))
    )
    j_tot_gdl = j_diff_gdl + float(np.sum(r_o2_sup))
    rel_res = abs(j_tot_gdl - r_o2_tot) / max(abs(j_tot_gdl), abs(r_o2_tot), 1e-30)

    slab_area = float(network.domain_size_m[0] * network.domain_size_m[1])
    i_app = r_o2_tot * (4.0 * FARADAY) / slab_area
    return i_app, rel_res, c_o2


@dataclass
class _PicardSubstepResult:
    """Side-effect-free result of one candidate in-step Picard substep."""

    converged: bool
    overflow_event_triggered: bool
    x_end: np.ndarray
    z_end: np.ndarray
    q_step: np.ndarray
    diag_end: dict[str, Any]
    p_used: np.ndarray
    p_end: np.ndarray
    pic_res: float
    n_iters: int
    n_micro_updates: int
    d_glob: float
    i_mic: float
    o2_res: float
    gt_unfrozen: float
    error: Exception | None = None


class OnlineMacroMicroCoupler:
    """In-time-step two-way online coupler orchestrating ``MacroSolver`` and ``PorousNetwork``."""

    def __init__(
        self,
        macro_model: MacroModel,
        network: PorousNetwork,
        *,
        coupling_config: OnlineCouplingConfig | None = None,
        solver_options: SolverOptions | None = None,
    ) -> None:
        self.model = macro_model
        self.network = network
        self.config = coupling_config if coupling_config is not None else OnlineCouplingConfig()
        self.solver_options = solver_options if solver_options is not None else SolverOptions()

        self.slice_map = build_spatial_slice_map(
            macro_model.stack, network, couple_mpl=self.config.couple_mpl
        )
        self._build_ext_param_spec()
        self.solver = MacroSolver(
            self.model,
            options=self.solver_options,
            ext_param_spec=self.ext_param_spec,
        )

        # Deterministic freeze priority ordering per slice (eliminates freezing hysteresis jitter)
        rng = np.random.default_rng(self.config.freeze_priority_seed)
        tie_noise = rng.uniform(0.0, 1e-15, size=network.n_pores)
        # Largest pores invade & freeze first (hydrophobic Washburn + Gibbs-Thomson T_f(r))
        priority_score = network.pore_radius + tie_noise
        self._slice_sorted_pores: tuple[np.ndarray, ...] = tuple(
            p_idx[np.argsort(-priority_score[p_idx])] for p_idx in self.slice_map.slice_pore_indices
        )

        # Per-pore Gibbs-Thomson freezing temperature [K]
        if self.config.use_gibbs_thomson:
            self._t_freeze_pore = np.asarray(
                freeze_temperature_gibbs_thomson(
                    network.pore_radius,
                    network.pore_props["contact_angle_rad"],
                ),
                dtype=float,
            )
        else:
            self._t_freeze_pore = np.full(network.n_pores, T_MELT_WATER, dtype=float)

        # Precompute throat-to-slice z-overlap weights for exact Dirichlet energy partitioning
        self._throat_slice_weights = self._build_throat_slice_weights()
        self._last_gt_unfrozen_fraction: float = 0.0
        self._last_projection_initial_mass_kg: float = 0.0
        self._last_projection_mass_rel_residual: float = 0.0
        self._run_eval_count: int = 0
        self._last_refine_iters: int = 0
        self._dry_slice_tort_ratio: np.ndarray = np.ones(self.slice_map.n_slices, dtype=float)
        self._dry_diag_throat_scale: np.ndarray = np.ones(network.n_throats, dtype=float)

        # Dry reference normalization (zero-ice calibration)
        t0 = self.model.params.get_constant("macro.t_init")
        p0 = self.model.params.get_constant("macro.p_cathode")
        self._dry_pnm_d_rel = self._compute_dry_pnm_slice_diffusivity(t0, p0)
        self._dry_macro_d_rel = self._compute_dry_macro_slice_diffusivity(t0, p0)
        if self.config.zero_ice_calibration_mode == "relative_to_dry":
            slice_scale = self._dry_macro_d_rel / np.maximum(
                self._dry_pnm_d_rel, self.config.d_rel_floor
            )
            self._dry_diag_throat_scale = self._throat_slice_weights @ slice_scale
        self._last_micro_state: dict[str, Any] = {}

    def _eval_d_mol_o2(self, temperature_k: float, pressure_pa: float) -> float:
        """Evaluate O2 molecular diffusivity using the active macroscale closure."""
        return float(
            self.model.params.evaluate(
                "gas.diffusivity.o2", temperature_k, pressure_pa, self.model.params
            )
        )

    def _build_throat_slice_weights(self) -> np.ndarray:
        """Compute fractional through-plane z-overlap matrix ``W[t, k]`` with unit row sums."""
        net = self.network
        sm = self.slice_map
        n_t = net.n_throats
        n_s = sm.n_slices
        w_tk = np.zeros((n_t, n_s), dtype=float)
        if n_t == 0:
            return w_tk

        z_p = net.pore_coords[:, 2]
        conns = net.throat_conns
        z0 = np.minimum(z_p[conns[:, 0]], z_p[conns[:, 1]])
        z1 = np.maximum(z_p[conns[:, 0]], z_p[conns[:, 1]])
        z_mid = 0.5 * (z0 + z1)
        dz_raw = z1 - z0
        edges = sm.slice_z_edges_m

        for k in range(n_s):
            elo = float(edges[k])
            ehi = float(edges[k + 1])
            ov = np.maximum(np.minimum(z1, ehi) - np.maximum(z0, elo), 0.0)
            in_k = ((z_mid >= elo) & (z_mid < ehi)) if k < n_s - 1 else (z_mid >= elo)
            w_tk[:, k] = np.where(
                dz_raw > 1e-15, ov / np.maximum(dz_raw, 1e-15), in_k.astype(float)
            )

        row_sum = np.sum(w_tk, axis=1)
        zero_rows = row_sum <= 1e-12
        if np.any(zero_rows):
            nearest = np.clip(np.searchsorted(edges, z_mid[zero_rows]) - 1, 0, n_s - 1)
            w_tk[zero_rows, nearest] = 1.0
            row_sum = np.sum(w_tk, axis=1)
        w_tk /= row_sum[:, None]
        return w_tk

    def _build_ext_param_spec(self) -> None:
        coupled = self.slice_map.coupled_cell_indices
        ccl = self.slice_map.ccl_cell_indices
        fields: list[tuple[str, tuple[int, ...]]] = [
            ("d_o2_rel_mol", coupled),
            ("ecsa_c", ccl),
        ]
        if self.config.couple_vapor_diffusivity:
            fields.append(("d_v_rel_mol", coupled))
        if self.config.couple_n2_diffusivity:
            fields.append(("d_n2_rel_mol", coupled))
        self.ext_param_spec = ExternalCellFieldSpec(fields=tuple(fields))

    def _pack_ext_params(self, d_o2_rel: np.ndarray, f_ecsa: np.ndarray) -> np.ndarray:
        parts = [
            np.asarray(d_o2_rel, dtype=float),
            np.asarray(f_ecsa, dtype=float),
        ]
        if self.config.couple_vapor_diffusivity:
            parts.append(np.asarray(d_o2_rel, dtype=float))
        if self.config.couple_n2_diffusivity:
            parts.append(np.asarray(d_o2_rel, dtype=float))
        return np.concatenate(parts)

    def _unpack_ext_params(self, p_ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_s = self.slice_map.n_slices
        n_c = self.slice_map.n_ccl_slices
        return p_ext[:n_s].copy(), p_ext[n_s : n_s + n_c].copy()

    def _compute_dry_macro_slice_diffusivity(self, t0: float, p0: float) -> np.ndarray:
        """Exact dry molecular-basis relative O2 diffusivity of the uncoupled macro model."""
        p = self.model.params
        s = self.model.stack
        knudsen_mode = str(p["gas.knudsen_mode"])
        d_o2_mol = float(p.evaluate("gas.diffusivity.o2", t0, p0, p))
        out = np.zeros(self.slice_map.n_slices, dtype=float)
        for k, cid in enumerate(self.slice_map.coupled_cell_indices):
            eps_j = float(s.porosity[cid])
            r_p = float(s.r_pore_m[cid])
            fac = float(p.evaluate("gas.effective_diffusivity_factor", eps_j, 0.0, 0.0, r_p, p))
            if knudsen_mode == "bosanquet":
                d_bos = float(bosanquet_diffusivity(d_o2_mol, r_p, t0, M_O2))
                out[k] = fac * (d_bos / d_o2_mol)
            else:
                out[k] = fac
        return np.maximum(out, self.config.d_rel_floor)

    def _compute_dry_pnm_slice_diffusivity(self, t0: float, p0: float) -> np.ndarray:
        n_p = self.network.n_pores
        s_zero = np.zeros(n_p, dtype=float)
        t_arr = np.full(self.slice_map.n_slices, t0, dtype=float)
        p_arr = np.full(self.slice_map.n_slices, p0, dtype=float)
        d_raw, _, _, _, _ = self._evaluate_micro_raw(
            t_slice=t_arr,
            p_slice=p_arr,
            s_l_slice=np.zeros(self.slice_map.n_slices, dtype=float),
            s_i_slice=np.zeros(self.slice_map.n_slices, dtype=float),
            eta_ccl_slice=np.zeros(self.slice_map.n_ccl_slices, dtype=float),
            c_o2_gdl_mpl=0.0,
            s_l_pore_override=s_zero,
            s_i_pore_override=s_zero,
            solve_reactive=False,
            record_dry_tort_ratio=True,
        )
        return np.maximum(d_raw, self.config.d_rel_floor)

    def _assign_slice_saturations(
        self,
        t_slice: np.ndarray,
        s_l_slice: np.ndarray,
        s_i_slice: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically map 1D slice saturations to per-pore saturations without hysteresis.

        Raises :class:`ParameterError` on out-of-bounds macro saturations beyond a
        ``1e-6`` floating-point input sanitization tolerance (which guards BDF
        round-off noise near zero solely during micro projection and never mutates
        macroscale DAE state). When ``use_gibbs_thomson=True`` excludes small
        nanopores at warm subzero temperatures so eligible frozen void is smaller
        than ``s_i_slice``, the unfrozen ice excess is converted to supercooled
        liquid using exact water mass conservation (``rho_i / rho_l``) and recorded
        in ``self._last_gt_unfrozen_fraction``.
        """
        s_l_arr = np.asarray(s_l_slice, dtype=float)
        s_i_arr = np.asarray(s_i_slice, dtype=float)
        if not (np.all(np.isfinite(s_l_arr)) and np.all(np.isfinite(s_i_arr))):
            raise ParameterError("Slice saturations passed to micro coupler must be finite.")
        if np.any(s_l_arr < -1e-6) or np.any(s_i_arr < -1e-6):
            raise ParameterError(
                f"Negative slice saturation passed to micro coupler: "
                f"min(s_l)={float(np.min(s_l_arr)):.4e}, min(s_i)={float(np.min(s_i_arr)):.4e}."
            )
        if np.any(s_l_arr + s_i_arr > 1.0 + 1e-6):
            raise ParameterError(
                f"Slice total saturation (s_i + s_l) exceeded 1.0: "
                f"max={float(np.max(s_l_arr + s_i_arr)):.6f}."
            )
        s_l_clean = np.maximum(s_l_arr, 0.0)
        s_i_clean = np.maximum(s_i_arr, 0.0)

        n_p = self.network.n_pores
        vol = self.network.pore_volume
        s_i_pore = np.zeros(n_p, dtype=float)
        s_l_pore = np.zeros(n_p, dtype=float)
        max_gt_unfrozen = 0.0
        total_req_mass_kg = 0.0
        total_act_mass_kg = 0.0

        for k in range(self.slice_map.n_slices):
            ordered = self._slice_sorted_pores[k]
            v_slice = float(np.sum(vol[ordered]))
            if v_slice <= 0.0:
                continue

            tk = float(t_slice[k])
            rho_l = float(water_density_liquid_constant(tk))
            rho_i = float(water_density_ice_constant(tk))
            total_req_mass_kg += v_slice * (
                rho_l * float(s_l_clean[k]) + rho_i * float(s_i_clean[k])
            )

            # 1. Assign ice strictly to pores below their Gibbs-Thomson freezing temperature
            target_vi = float(s_i_clean[k]) * v_slice
            rem_vi = target_vi
            if rem_vi > 1e-30:
                for pid in ordered:
                    if rem_vi <= 1e-30:
                        break
                    if self.config.use_gibbs_thomson and tk >= float(self._t_freeze_pore[pid]):
                        continue
                    vp = float(vol[pid])
                    if rem_vi >= vp:
                        s_i_pore[pid] = 1.0
                        rem_vi -= vp
                    else:
                        s_i_pore[pid] = rem_vi / vp
                        rem_vi = 0.0

            # Conserve exact water mass when Gibbs-Thomson keeps nanopores supercooled
            rem_vl_from_ice = 0.0
            if rem_vi > 1e-30:
                max_gt_unfrozen = max(max_gt_unfrozen, rem_vi / v_slice)
                rem_vl_from_ice = rem_vi * (rho_i / rho_l)

            # 2. Assign liquid water (+ mass-equivalent GT-unfrozen liquid) into remaining void
            target_vl = float(s_l_clean[k]) * v_slice + rem_vl_from_ice
            rem_vl = target_vl
            if rem_vl > 1e-30:
                for pid in ordered:
                    if rem_vl <= 1e-30:
                        break
                    avail = max(1.0 - float(s_i_pore[pid]), 0.0)
                    if avail <= 1e-12:
                        continue
                    vp_avail = avail * float(vol[pid])
                    if rem_vl >= vp_avail:
                        s_l_pore[pid] = avail
                        rem_vl -= vp_avail
                    else:
                        s_l_pore[pid] = rem_vl / float(vol[pid])
                        rem_vl = 0.0
            if rem_vl > 1e-5 * v_slice:
                raise ParameterError(
                    f"Slice {k} pore void could not accommodate requested liquid+ice volume "
                    f"(unplaced fraction={rem_vl / v_slice:.4e})."
                )

            total_act_mass_kg += float(
                np.sum(vol[ordered] * (rho_l * s_l_pore[ordered] + rho_i * s_i_pore[ordered]))
            )

        self._last_gt_unfrozen_fraction = max_gt_unfrozen
        self._last_projection_initial_mass_kg = total_req_mass_kg
        self._last_projection_mass_rel_residual = (
            abs(total_act_mass_kg - total_req_mass_kg) / total_req_mass_kg
            if total_req_mass_kg > 1e-30
            else 0.0
        )
        return s_l_pore, s_i_pore

    def _evaluate_micro_raw(
        self,
        *,
        t_slice: np.ndarray,
        p_slice: np.ndarray,
        s_l_slice: np.ndarray,
        s_i_slice: np.ndarray,
        eta_ccl_slice: np.ndarray,
        c_o2_gdl_mpl: float,
        s_l_pore_override: np.ndarray | None = None,
        s_i_pore_override: np.ndarray | None = None,
        solve_reactive: bool = True,
        record_dry_tort_ratio: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Run PNM topology + diffusion (+ optional reactive) evaluation.

        When ``config.localize_cl_slices`` is ``True`` (and no explicit pore override
        is provided), each cathode CL slice ``k`` is evaluated on an internally uniform
        CL saturation state ``(s_i[k], s_l[k])`` replicated across all CL slices while
        preserving temperature, pressure, dry baseline, Pt weighting, and online MPL
        feedback. On spatially uniform CL states this mode agrees bit-for-bit with
        full 3D through-plane coupling, isolating nonlocal shadowing cleanly.

        Returns ``(d_o2_rel_raw, f_ecsa_raw, d_global_rel, i_micro_app, o2_rel_res)``.
        """
        if (
            self.config.localize_cl_slices
            and s_l_pore_override is None
            and s_i_pore_override is None
        ):
            sm = self.slice_map
            n_ccl = sm.n_ccl_slices
            d_loc = np.zeros(sm.n_slices, dtype=float)
            f_loc = np.zeros(n_ccl, dtype=float)
            max_gt = 0.0
            for k in range(n_ccl):
                s_l_rep = np.asarray(s_l_slice, dtype=float).copy()
                s_i_rep = np.asarray(s_i_slice, dtype=float).copy()
                s_l_rep[:n_ccl] = float(s_l_slice[k])
                s_i_rep[:n_ccl] = float(s_i_slice[k])
                d_k, f_k, _, _, _ = self._evaluate_micro_raw_single(
                    t_slice=t_slice,
                    p_slice=p_slice,
                    s_l_slice=s_l_rep,
                    s_i_slice=s_i_rep,
                    eta_ccl_slice=eta_ccl_slice,
                    c_o2_gdl_mpl=c_o2_gdl_mpl,
                    solve_reactive=False,
                    record_dry_tort_ratio=False,
                )
                d_loc[k] = float(d_k[k])
                f_loc[k] = float(f_k[k])
                max_gt = max(max_gt, self._last_gt_unfrozen_fraction)

            # Evaluate actual full state once for MPL slices, diagnostics, and snapshot state
            d_act, _, d_glob, i_micro, o2_res = self._evaluate_micro_raw_single(
                t_slice=t_slice,
                p_slice=p_slice,
                s_l_slice=s_l_slice,
                s_i_slice=s_i_slice,
                eta_ccl_slice=eta_ccl_slice,
                c_o2_gdl_mpl=c_o2_gdl_mpl,
                solve_reactive=solve_reactive,
                record_dry_tort_ratio=record_dry_tort_ratio,
            )
            if sm.n_slices > n_ccl:
                d_loc[n_ccl:] = d_act[n_ccl:]
            self._last_gt_unfrozen_fraction = max(max_gt, self._last_gt_unfrozen_fraction)
            return d_loc, f_loc, d_glob, i_micro, o2_res

        return self._evaluate_micro_raw_single(
            t_slice=t_slice,
            p_slice=p_slice,
            s_l_slice=s_l_slice,
            s_i_slice=s_i_slice,
            eta_ccl_slice=eta_ccl_slice,
            c_o2_gdl_mpl=c_o2_gdl_mpl,
            s_l_pore_override=s_l_pore_override,
            s_i_pore_override=s_i_pore_override,
            solve_reactive=solve_reactive,
            record_dry_tort_ratio=record_dry_tort_ratio,
        )

    def _evaluate_micro_raw_single(
        self,
        *,
        t_slice: np.ndarray,
        p_slice: np.ndarray,
        s_l_slice: np.ndarray,
        s_i_slice: np.ndarray,
        eta_ccl_slice: np.ndarray,
        c_o2_gdl_mpl: float,
        s_l_pore_override: np.ndarray | None = None,
        s_i_pore_override: np.ndarray | None = None,
        solve_reactive: bool = True,
        record_dry_tort_ratio: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Run one PNM topology + diffusion (+ optional reactive) evaluation.

        Returns ``(d_o2_rel_raw, f_ecsa_raw, d_global_rel, i_micro_app, o2_rel_res)``.
        """
        cfg = self.config
        net = self.network
        sm = self.slice_map

        if s_l_pore_override is not None and s_i_pore_override is not None:
            s_l_pore = s_l_pore_override
            s_i_pore = s_i_pore_override
            self._last_projection_initial_mass_kg = 0.0
            self._last_projection_mass_rel_residual = 0.0
        else:
            s_l_pore, s_i_pore = self._assign_slice_saturations(t_slice, s_l_slice, s_i_slice)

        t_mean = float(np.mean(t_slice))
        p_mean = float(np.mean(p_slice))
        d_mol = self._eval_d_mol_o2(t_mean, p_mean)

        r_eff, t_open = evaluate_ice_growth_rule(
            net, s_i_pore, s_l_pore, rule=cfg.ice_growth_rule, r_mol_m=R_MOL_O2_M
        )
        g_o2 = evaluate_throat_conductance(
            net,
            r_eff,
            t_open,
            temperature_k=t_mean,
            pressure_pa=p_mean,
            conductance_model=cfg.conductance_model,
            d_mol_o2_fn=self._eval_d_mol_o2,
        )
        tpb_kwargs: dict[str, float] | None = (
            {"beta_ice": cfg.tpb_beta_ice, "beta_liquid": cfg.tpb_beta_liquid}
            if cfg.tpb_model == "volume_saturation"
            else None
        )
        perc = prune_dead_clusters(
            net,
            g_o2,
            s_i_pore,
            s_l_pore,
            supply_label="gdl",
            target_label="membrane",
            r_mol_m=R_MOL_O2_M,
            tpb_model=cfg.tpb_model,
            tpb_kwargs=tpb_kwargs,
        )
        accessible = perc.pore_state == PORE_ACCESSIBLE

        # 1. Per-slice cathode CL active-site availability f_ecsa[k]
        pt_area = net.pore_props["pt_area_m2"]
        f_ecsa_raw = np.zeros(sm.n_ccl_slices, dtype=float)
        for k in range(sm.n_ccl_slices):
            p_idx = sm.slice_pore_indices[k]
            w_pt = pt_area[p_idx]
            tot_pt = float(np.sum(w_pt))
            if tot_pt > 0.0:
                f_ecsa_raw[k] = float(np.sum(w_pt * perc.pore_pt_activity[p_idx]) / tot_pt)
            else:
                f_ecsa_raw[k] = 0.0

        # 2. Global PNM through-plane diffusivity & exact Dirichlet energy slice decomposition
        slab_area = float(net.domain_size_m[0] * net.domain_size_m[1])
        lz_tot = float(sm.slice_z_edges_m[-1] - sm.slice_z_edges_m[0])
        c_norm, j_unit = _solve_network_diffusion_profile(net, g_o2, accessible)
        d_global_rel = (j_unit * lz_tot) / (slab_area * max(d_mol, 1e-30))

        # Cut-plane harmonic diffusivity per slice (used as fallback when spanning is severed)
        conns = net.throat_conns
        acc_t = accessible[conns[:, 0]] & accessible[conns[:, 1]] & (g_o2 > 0.0)
        z_p = net.pore_coords[:, 2]
        dz_t = np.abs(z_p[conns[:, 1]] - z_p[conns[:, 0]])
        d_cut = np.zeros(sm.n_slices, dtype=float)
        for k in range(sm.n_slices):
            p_idx = sm.slice_pore_indices[k]
            if not np.any(accessible[p_idx]):
                d_cut[k] = 0.0
                continue
            plane_ds: list[float] = []
            for t_cut in sm.slice_cutplane_throats[k]:
                open_cut = t_cut[acc_t[t_cut]]
                if open_cut.size == 0:
                    plane_ds.append(0.0)
                else:
                    d_plane = float(np.sum(g_o2[open_cut] * dz_t[open_cut])) / (
                        slab_area * max(d_mol, 1e-30)
                    )
                    plane_ds.append(d_plane)
            if any(dp <= 0.0 for dp in plane_ds):
                d_cut[k] = 0.0
            else:
                d_cut[k] = len(plane_ds) / sum(1.0 / dp for dp in plane_ds)

        if j_unit > 1e-30 and d_global_rel > 0.0:
            # Exact Dirichlet dissipation identity: sum_k R_k == 1 / J_unit, so the series
            # resistance of the 1D macro slices equals the exact 3D Laplacian network resistance
            # and dangling dead-end branches contribute zero dissipation.
            p_t = np.where(acc_t, g_o2 * (c_norm[conns[:, 0]] - c_norm[conns[:, 1]]) ** 2, 0.0)
            p_slice = self._throat_slice_weights.T @ p_t
            d_o2_rel_raw = np.zeros(sm.n_slices, dtype=float)
            for k in range(sm.n_slices):
                if not np.any(accessible[sm.slice_pore_indices[k]]) or d_cut[k] <= 0.0:
                    d_o2_rel_raw[k] = 0.0
                elif p_slice[k] > 1e-60:
                    r_k = float(p_slice[k]) / (j_unit * j_unit)
                    d_o2_rel_raw[k] = float(sm.slice_thickness_m[k]) / (
                        slab_area * max(d_mol, 1e-30) * r_k
                    )
                else:
                    d_o2_rel_raw[k] = d_cut[k] * float(self._dry_slice_tort_ratio[k])
            if record_dry_tort_ratio:
                self._dry_slice_tort_ratio = np.where(
                    d_cut > 1e-30,
                    d_o2_rel_raw / np.maximum(d_cut, 1e-30),
                    1.0,
                )
        else:
            # Global through-plane percolation severed (e.g. membrane-side CL slice plugged or
            # interfacial ice wall): disconnected slices are 0; still-accessible GDL-connected
            # slices retain dry-tortuosity-calibrated local diffusivity.
            d_o2_rel_raw = d_cut * self._dry_slice_tort_ratio

        # 3. Optional steady reactive O2 solve for micro-macro current diagnostics
        i_micro = 0.0
        o2_res = 0.0
        c_o2_rxn = np.zeros(net.n_pores, dtype=float)
        if solve_reactive and cfg.solve_reactive_o2_diagnostic and c_o2_gdl_mpl > 0.0:
            k_rxn = np.zeros(net.n_pores, dtype=float)
            for k in range(sm.n_ccl_slices):
                p_idx = sm.slice_pore_indices[k]
                eta_k = float(eta_ccl_slice[k])
                tk = float(t_slice[k])
                # Volumetric cathode ORR rate at unit O2 concentration [A/m^3 per (mol/m^3)]
                j_unit_c = abs(float(self.model.evaluate_kinetics("cathode", 1.0, eta_k, tk, 1.0)))
                # Convert volumetric rate to per-pore O2 consumption conductance [m^3/s]
                v_slice_bulk = slab_area * float(sm.slice_thickness_m[k])
                tot_pt_k = float(np.sum(pt_area[p_idx]))
                if tot_pt_k > 0.0:
                    w_pt = (pt_area[p_idx] * perc.pore_pt_activity[p_idx]) / tot_pt_k
                    k_rxn[p_idx] = (j_unit_c * v_slice_bulk / (4.0 * FARADAY)) * w_pt
            # Align diagnostic throat conductance with active zero-ice calibration basis
            g_o2_diag = (
                g_o2 * self._dry_diag_throat_scale
                if cfg.zero_ice_calibration_mode == "relative_to_dry"
                else g_o2
            )
            i_micro, o2_res, c_o2_rxn = _solve_reactive_o2_diagnostic(
                net, g_o2_diag, accessible, perc.pore_pt_activity, c_o2_gdl_mpl, k_rxn
            )

        self._last_micro_state = {
            "s_l_pore": s_l_pore,
            "s_i_pore": s_i_pore,
            "r_eff": r_eff,
            "t_open": t_open,
            "g_o2": g_o2,
            "perc": perc,
            "d_mol": d_mol,
            "d_global_rel": d_global_rel,
            "c_o2_pore": c_o2_rxn,
            "c_o2_gdl": c_o2_gdl_mpl,
            "t_mean": t_mean,
            "o2_res": o2_res,
        }
        return d_o2_rel_raw, f_ecsa_raw, d_global_rel, i_micro, o2_res

    def capture_micro_snapshot(self, time_s: float, diag: dict[str, Any]) -> DynamicSnapshot:
        """Capture a 3D :class:`DynamicSnapshot` of the current online-coupled microstate."""
        # Re-evaluate microstate cleanly at the exact accepted macro diagnostics
        # without incrementing solver coupling evaluation telemetry.
        self._evaluate_micro_feedback_core(diag)
        st = self._last_micro_state
        net = self.network
        sm = self.slice_map
        vol = net.pore_volume
        t_mean = float(st["t_mean"])
        s_i_pore = np.asarray(st["s_i_pore"], dtype=float).copy()
        s_l_pore = np.asarray(st["s_l_pore"], dtype=float).copy()
        c_o2_pore = np.asarray(st["c_o2_pore"], dtype=float).copy()
        c_o2_gdl = float(st["c_o2_gdl"])
        d_mol = float(st["d_mol"])
        d_glob = float(st["d_global_rel"])
        perc = st["perc"]

        rho_l = float(water_density_liquid_constant(t_mean))
        rho_i = float(water_density_ice_constant(t_mean))
        lam_pore = np.zeros(net.n_pores, dtype=float)
        for k, cid in enumerate(sm.coupled_cell_indices):
            lam_pore[sm.slice_pore_indices[k]] = float(diag["lam"][cid])

        frz = FreezingResult(
            s_i_pore=s_i_pore,
            s_l_pore=s_l_pore,
            initial_mass_kg=float(self._last_projection_initial_mass_kg),
            final_pore_mass_kg=float(np.sum(vol * (rho_l * s_l_pore + rho_i * s_i_pore))),
            vented_mass_kg=0.0,
            mass_rel_residual=float(self._last_projection_mass_rel_residual),
            displaced_liquid_volume_m3=0.0,
            n_pores_expanded=0,
        )
        eps_open = float(
            np.sum(vol * np.maximum(1.0 - s_i_pore - s_l_pore, 0.0))
            / max(net.bulk_volume_m3, 1e-30)
        )
        tau = eps_open / d_glob if d_glob > 0.0 else float("inf")
        tr = GasTransportResult(
            direction="z",
            d_eff_m2_per_s=d_glob * d_mol,
            d_mol_m2_per_s=d_mol,
            relative_diffusivity=d_glob,
            tortuosity=tau,
            inlet_flux_mol_per_s=0.0,
            outlet_flux_mol_per_s=0.0,
            flux_conservation_rel_residual=float(st["o2_res"]),
            c_o2_pore=c_o2_pore / max(c_o2_gdl, 1e-30),
            percolation=perc,
            throat_conductance=np.asarray(st["g_o2"], dtype=float).copy(),
            r_throat_eff=np.asarray(st["r_eff"], dtype=float).copy(),
            throat_open=np.asarray(st["t_open"], dtype=bool).copy(),
        )
        return DynamicSnapshot(
            time_s=float(time_s),
            temperature_k=t_mean,
            c_o2_gdl_mol_per_m3=c_o2_gdl,
            s_i_pore=s_i_pore,
            s_l_pore=s_l_pore,
            lambda_pore=lam_pore,
            c_v_pore=np.zeros(net.n_pores, dtype=float),
            c_o2_pore=c_o2_pore,
            freezing=frz,
            transport=tr,
        )

    def _evaluate_micro_feedback_core(
        self,
        diag: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Internal microscale feedback evaluator without telemetry counting."""
        sm = self.slice_map
        cfg = self.config
        idx_all = np.asarray(sm.coupled_cell_indices, dtype=np.int64)
        idx_ccl = np.asarray(sm.ccl_cell_indices, dtype=np.int64)

        t_slice = diag["T"][idx_all]
        if self.model.gas_transport_mode == "darcy_pressure":
            p_slice = diag["P_gas"][idx_all]
        else:
            p_slice = np.full(
                idx_all.size,
                self.model.params.get_constant("macro.p_cathode"),
                dtype=float,
            )
        s_l_slice = diag["s_l"][idx_all]
        s_i_slice = diag["s_i"][idx_all]
        eta_ccl = diag["eta_cell"][idx_ccl]
        # Outer cathode boundary concentration at GDL/MPL (or MPL/CL) interface
        c_o2_bdry = float(diag["c_o2"][int(sm.coupled_cell_indices[-1])])

        d_raw, f_raw, d_glob, i_micro, o2_res = self._evaluate_micro_raw(
            t_slice=t_slice,
            p_slice=p_slice,
            s_l_slice=s_l_slice,
            s_i_slice=s_i_slice,
            eta_ccl_slice=eta_ccl,
            c_o2_gdl_mpl=c_o2_bdry,
            solve_reactive=True,
        )

        if cfg.zero_ice_calibration_mode == "relative_to_dry":
            ratio = d_raw / self._dry_pnm_d_rel
            d_o2_rel = np.maximum(self._dry_macro_d_rel * ratio, cfg.d_rel_floor)
        else:
            d_o2_rel = np.maximum(d_raw, cfg.d_rel_floor)

        f_ecsa = np.clip(f_raw, cfg.ecsa_floor, 1.0)
        return d_o2_rel, f_ecsa, d_glob, i_micro, o2_res

    def evaluate_micro_feedback(
        self,
        diag: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Compute calibrated ``(d_o2_rel, f_ecsa)`` feedback from macro diagnostics."""
        self._run_eval_count += 1
        return self._evaluate_micro_feedback_core(diag)

    def _solve_picard_substep(
        self,
        t_start: float,
        dt_sub: float,
        x_start: np.ndarray,
        z_start_base: np.ndarray,
        diag_start: dict[str, Any],
        p_init: np.ndarray,
        p_at_z_start: np.ndarray,
        *,
        max_iter: int | None = None,
        picard_tol: float | None = None,
    ) -> _PicardSubstepResult:
        """Solve one candidate in-step Picard fixed-point substep without side effects."""
        cfg = self.config
        idx_all = np.asarray(self.slice_map.coupled_cell_indices, dtype=np.int64)
        n_max = cfg.picard_max_iter if max_iter is None else max_iter
        tol = cfg.picard_tol if picard_tol is None else picard_tol

        p_iter = p_init.copy()
        p_step_used = p_init.copy()
        z_start = z_start_base
        step_failed = False
        picard_converged = False
        overflow_event_triggered = False
        fail_exc: Exception | None = None
        n_iters = 0
        n_updates = 0
        last_pic_res = float("inf")
        trial_d_glob = 0.0
        trial_i_mic = 0.0
        trial_o2_res = 0.0
        trial_gt_unfrozen = 0.0
        x_next = x_start
        z_next = z_start_base
        q_step = np.zeros(12, dtype=float)
        diag_next = diag_start

        prev_pic_res = float("inf")
        prev_d_star: np.ndarray | None = None
        prev_f_star: np.ndarray | None = None

        for it in range(n_max):
            n_iters = it + 1
            try:
                if it > 0 or not np.allclose(p_iter, p_at_z_start):
                    z_start = self.solver.reinitialize_algebraic(
                        x_start, z_start_base, ext_params=p_iter, t_s=t_start
                    )
                else:
                    z_start = z_start_base
                x_trial, z_trial, q_trial, diag_trial = self.solver.step_once(
                    t_start, dt_sub, x_start, z_start, ext_params=p_iter
                )
                if not (
                    np.isfinite(diag_trial["voltage_v"])
                    and np.isfinite(diag_trial["max_total_sat"])
                ):
                    raise SolverConvergenceError(
                        f"Non-finite diagnostics at t={t_start + dt_sub:.6g}s."
                    )
            except (
                RuntimeError,
                ValueError,
                ArithmeticError,
                SolverConvergenceError,
                ParameterError,
            ) as exc:
                step_failed = True
                fail_exc = exc
                break

            # Layered overflow protection: if a trial step crosses s_i + s_l > 1,
            # let terminal pore-blockage / pore-overflow events refine cleanly or
            # back off dt instead of crashing the simulation with ParameterError.
            slice_tot_sat = diag_trial["s_i"][idx_all] + diag_trial["s_l"][idx_all]
            if bool(np.any(slice_tot_sat > 1.0 + 1e-6)) or bool(
                np.any(diag_trial["s_i"][idx_all] < -1e-6)
                or np.any(diag_trial["s_l"][idx_all] < -1e-6)
            ):
                try:
                    trial_triggered = [
                        ev
                        for ev in self.model.events
                        if ev.terminal
                        and _eval_event_indicator(
                            ev, diag_trial, context=f"at trial t={t_start + dt_sub:.6f} s"
                        )
                        <= 0.0
                        and (
                            _eval_event_indicator(ev, diag_start, context=f"at t={t_start:.6f} s")
                            > 0.0
                            or t_start == 0.0
                        )
                    ]
                except SolverConvergenceError as exc:
                    step_failed = True
                    fail_exc = exc
                    break
                if (
                    dt_sub > self.solver_options.dt_min_s * 1.01
                    and float(np.max(slice_tot_sat)) > 1.0 + 1e-4
                ):
                    step_failed = True
                    fail_exc = ParameterError(
                        f"Trial step overshot pore saturation limit "
                        f"(max s_i+s_l={float(np.max(slice_tot_sat)):.6f})."
                    )
                    break
                if trial_triggered:
                    x_next, z_next, q_step, diag_next = x_trial, z_trial, q_trial, diag_trial
                    p_step_used = p_iter.copy()
                    overflow_event_triggered = True
                    break

            try:
                d_star, f_star, d_g_tr, i_m_tr, o2_r_tr = self.evaluate_micro_feedback(diag_trial)
            except (
                RuntimeError,
                ValueError,
                ArithmeticError,
                SolverConvergenceError,
                ParameterError,
            ) as exc:
                step_failed = True
                fail_exc = exc
                break

            n_updates += 1
            trial_d_glob = d_g_tr
            trial_i_mic = i_m_tr
            trial_o2_res = o2_r_tr
            trial_gt_unfrozen = self._last_gt_unfrozen_fraction

            d_cur, f_cur = self._unpack_ext_params(p_iter)
            res_d = float(
                np.max(
                    np.abs(d_star - d_cur) / np.maximum(np.maximum(d_star, d_cur), cfg.d_rel_floor)
                )
            )
            res_f = float(
                np.max(
                    np.abs(f_star - f_cur) / np.maximum(np.maximum(f_star, f_cur), cfg.ecsa_floor)
                )
            )
            pic_res = max(res_d, res_f)
            last_pic_res = pic_res

            # Target-stability adaptive relaxation:
            # - After a discrete throat-plugging step jump, G(p) = (d*, f*) is
            #   nearly stationary (delta_G << pic_res), so taking alpha = 1.0
            #   lands directly on the post-jump fixed point in 2-3 iterations
            #   instead of crawling geometrically at relax_alpha^k.
            # - Keep damping (relax_alpha) on the first probe of a large jump
            #   or whenever G(p) itself moves significantly / oscillates.
            if prev_d_star is not None and prev_f_star is not None:
                dg_d = float(
                    np.max(
                        np.abs(d_star - prev_d_star)
                        / np.maximum(np.maximum(d_star, prev_d_star), cfg.d_rel_floor)
                    )
                )
                dg_f = float(
                    np.max(
                        np.abs(f_star - prev_f_star)
                        / np.maximum(np.maximum(f_star, prev_f_star), cfg.ecsa_floor)
                    )
                )
                target_drift = max(dg_d, dg_f)
                if target_drift <= 0.25 * pic_res or (
                    pic_res < 0.08 and pic_res < 0.8 * prev_pic_res
                ):
                    alpha_eff = 1.0
                else:
                    alpha_eff = cfg.relax_alpha
            else:
                alpha_eff = 1.0 if pic_res < 0.08 else cfg.relax_alpha

            prev_pic_res = pic_res
            prev_d_star = d_star
            prev_f_star = f_star

            d_upd = alpha_eff * d_star + (1.0 - alpha_eff) * d_cur
            f_upd = alpha_eff * f_star + (1.0 - alpha_eff) * f_cur
            p_next = self._pack_ext_params(d_upd, f_upd)

            x_next, z_next, q_step, diag_next = x_trial, z_trial, q_trial, diag_trial
            p_step_used = p_iter.copy()
            p_iter = p_next
            if pic_res <= tol:
                picard_converged = True
                break

        if picard_converged and not step_failed:
            # Synchronize algebraic potentials with the converged end-of-step parameters
            # before committing or checking terminal events.
            try:
                z_sync = self.solver.reinitialize_algebraic(
                    x_next, z_next, ext_params=p_iter, t_s=t_start + dt_sub
                )
                diag_sync = self.solver.eval_diagnostics(
                    t_start + dt_sub, x_next, z_sync, ext_params=p_iter
                )
                z_next = z_sync
                diag_next = diag_sync
            except (
                RuntimeError,
                ValueError,
                ArithmeticError,
                SolverConvergenceError,
                ParameterError,
            ) as exc:
                picard_converged = False
                fail_exc = exc

        return _PicardSubstepResult(
            converged=picard_converged and not step_failed,
            overflow_event_triggered=overflow_event_triggered and not step_failed,
            x_end=x_next,
            z_end=z_next,
            q_step=q_step,
            diag_end=diag_next,
            p_used=p_step_used,
            p_end=p_iter,
            pic_res=last_pic_res,
            n_iters=n_iters,
            n_micro_updates=n_updates,
            d_glob=trial_d_glob,
            i_mic=trial_i_mic,
            o2_res=trial_o2_res,
            gt_unfrozen=trial_gt_unfrozen,
            error=fail_exc,
        )

    def _refine_coupled_event(
        self,
        t_lo: float,
        x_lo: np.ndarray,
        z_lo: np.ndarray,
        diag_lo: dict[str, Any],
        dt_full: float,
        event: EventSpec,
        p_lo_init: np.ndarray,
        full_sub: _PicardSubstepResult,
    ) -> tuple[float, _PicardSubstepResult, int, int]:
        """Jointly refine event time and in-step Picard fixed point in ``(t_lo, t_lo + dt_full]``.

        Every bisection midpoint re-solves the coupled Picard fixed point from the fixed
        left state ``(x_lo, z_lo)`` so the accepted terminal state simultaneously satisfies
        the event crossing bracket and ``picard_tol``. Raises :class:`SolverConvergenceError`
        if any candidate midpoint or the final upper bracket fails to converge.
        """
        a = 0.0
        b = dt_full
        best_sub = full_sub
        p_lo = p_lo_init.copy()
        p_hi = full_sub.p_end.copy() if full_sub.converged else p_lo_init.copy()
        total_iters = 0
        total_updates = 0
        self._last_refine_iters = 0
        retry_max_iter = max(self.config.picard_max_iter * 2, 12)

        try:
            for _ in range(self.solver_options.event_refine_iters):
                mid = 0.5 * (a + b)
                if mid <= 1e-12:
                    break
                p_guess = p_hi if best_sub.converged else p_lo
                sub = self._solve_picard_substep(
                    t_lo,
                    mid,
                    x_lo,
                    z_lo,
                    diag_lo,
                    p_guess,
                    p_lo_init,
                )
                total_iters += sub.n_iters
                total_updates += sub.n_micro_updates
                if not sub.converged and not sub.overflow_event_triggered:
                    # Retry from left-endpoint feedback with expanded iteration budget
                    sub = self._solve_picard_substep(
                        t_lo,
                        mid,
                        x_lo,
                        z_lo,
                        diag_lo,
                        p_lo_init,
                        p_lo_init,
                        max_iter=retry_max_iter,
                    )
                    total_iters += sub.n_iters
                    total_updates += sub.n_micro_updates
                if not sub.converged and not sub.overflow_event_triggered:
                    raise SolverConvergenceError(
                        f"Coupled event refinement failed for '{event.name}' at "
                        f"t={t_lo + mid:.6f} s within ({t_lo + a:.6f}, {t_lo + b:.6f}] s: "
                        f"{sub.error or f'Picard residual={sub.pic_res:.3e}'}"
                    )
                g_mid = _eval_event_indicator(
                    event,
                    sub.diag_end,
                    context=f"during coupled event refinement at t={t_lo + mid:.6f} s",
                )
                if g_mid <= 0.0:
                    b = mid
                    best_sub = sub
                    if sub.converged:
                        p_hi = sub.p_end.copy()
                else:
                    a = mid
                    if sub.converged:
                        p_lo = sub.p_end.copy()

            if not best_sub.converged:
                # Final polish attempt at the narrowed upper bracket b
                polish = self._solve_picard_substep(
                    t_lo,
                    b,
                    x_lo,
                    z_lo,
                    diag_lo,
                    p_lo,
                    p_lo_init,
                    max_iter=retry_max_iter,
                )
                total_iters += polish.n_iters
                total_updates += polish.n_micro_updates
                g_polish = _eval_event_indicator(
                    event,
                    polish.diag_end,
                    context=f"at coupled event upper bracket t={t_lo + b:.6f} s",
                )
                if polish.converged and g_polish <= 0.0:
                    best_sub = polish
                else:
                    raise SolverConvergenceError(
                        f"Coupled event upper bracket for '{event.name}' at t={t_lo + b:.6f} s "
                        f"did not satisfy Picard convergence (res={polish.pic_res:.3e})."
                    )

            # Ensure terminal snapshot/replay consistency on the committed state
            d_chk, f_chk, d_g_chk, i_m_chk, o2_r_chk = self.evaluate_micro_feedback(
                best_sub.diag_end
            )
            total_updates += 1
            d_end, f_end = self._unpack_ext_params(best_sub.p_end)
            replay_d = float(
                np.max(
                    np.abs(d_chk - d_end)
                    / np.maximum(np.maximum(d_chk, d_end), self.config.d_rel_floor)
                )
            )
            replay_f = float(
                np.max(
                    np.abs(f_chk - f_end)
                    / np.maximum(np.maximum(f_chk, f_end), self.config.ecsa_floor)
                )
            )
            replay_res = max(replay_d, replay_f)
            if replay_res > self.config.picard_tol:
                raise SolverConvergenceError(
                    f"Terminal coupled replay residual {replay_res:.3e} exceeded "
                    f"picard_tol={self.config.picard_tol:.3e} for '{event.name}' at t={t_lo + b:.6f} s."
                )
            best_sub.pic_res = max(best_sub.pic_res, replay_res)
            best_sub.d_glob = d_g_chk
            best_sub.i_mic = i_m_chk
            best_sub.o2_res = o2_r_chk
            return t_lo + b, best_sub, total_iters, total_updates
        finally:
            self._last_refine_iters = total_iters

    def run(
        self,
        t_end_s: float,
        *,
        x0: np.ndarray | None = None,
    ) -> OnlineCoupledResult:
        """Integrate the online two-way coupled micro-macro cold-start system to ``t_end_s``."""
        t_wall0 = time.perf_counter()
        if t_end_s <= 0.0:
            raise ParameterError(f"t_end_s must be positive, got {t_end_s}.")

        cfg = self.config
        sm = self.slice_map
        idx_all = np.asarray(sm.coupled_cell_indices, dtype=np.int64)
        self._run_eval_count = 0

        x_curr = (
            self.model.initial_differential_state()
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )
        t_curr = 0.0
        quad_cum = np.zeros(12, dtype=float)
        inv0 = self.model.stored_inventories(x_curr)

        # Initial dry/t=0 micro feedback and consistent algebraic initialization
        d0_rel = (
            self._dry_macro_d_rel.copy()
            if cfg.zero_ice_calibration_mode == "relative_to_dry"
            else self._dry_pnm_d_rel.copy()
        )
        f0_ecsa = np.ones(sm.n_ccl_slices, dtype=float)
        p_ext = self._pack_ext_params(d0_rel, f0_ecsa)
        z_curr = self.solver.initialize_algebraic(x_curr, ext_params=p_ext, t_s=0.0)
        diag0 = self.solver.eval_diagnostics(0.0, x_curr, z_curr, ext_params=p_ext)

        # Evaluate initial micro state at actual diag0 (captures any non-zero initial ice/liquid)
        d_init_star, f_init_star, d_glob0, i_mic0, o2_res0 = self.evaluate_micro_feedback(diag0)
        p_ext = self._pack_ext_params(d_init_star, f_init_star)
        z_curr = self.solver.reinitialize_algebraic(x_curr, z_curr, ext_params=p_ext, t_s=0.0)
        diag0 = self.solver.eval_diagnostics(0.0, x_curr, z_curr, ext_params=p_ext)

        times: list[float] = [0.0]
        x_hist: list[np.ndarray] = [x_curr.copy()]
        z_hist: list[np.ndarray] = [z_curr.copy()]
        diag_hist: list[dict[str, Any]] = [diag0]
        d_hist: list[np.ndarray] = [d_init_star.copy()]
        f_hist: list[np.ndarray] = [f_init_star.copy()]
        d_glob_hist: list[float] = [d_glob0]
        i_mic_hist: list[float] = [i_mic0]
        picard_iters_hist: list[int] = [0]
        snapshots: dict[float, DynamicSnapshot] = {}
        pending_snaps: list[float] = (
            sorted({float(ts) for ts in cfg.snapshot_times_s if ts >= 0.0})
            if cfg.snapshot_times_s is not None
            else []
        )
        if pending_snaps and pending_snaps[0] <= 1e-12:
            snapshots[0.0] = self.capture_micro_snapshot(0.0, diag0)
            pending_snaps.pop(0)

        n_picard_total = 0
        n_picard_backoffs = 0
        n_step_backoffs = 0
        n_failed_refinements = 0
        n_failed_refinement_updates = 0
        max_picard_res = 0.0
        max_o2_res = o2_res0
        max_gt_unfrozen = self._last_gt_unfrozen_fraction

        last_s_i = diag0["s_i"][idx_all].copy()
        last_t = diag0["T"][idx_all].copy()
        last_d_glob = d_glob0
        last_i_mic = i_mic0

        # Check if any terminal event or domain guard is already violated at t = 0
        termination: TerminationInfo | None = None
        try:
            initial_triggered: list[EventSpec] = []
            for ev in self.model.events:
                if not ev.terminal:
                    continue
                if _eval_event_indicator(ev, diag0, context="at initial state t=0.0 s") <= 0.0:
                    initial_triggered.append(ev)
            if initial_triggered:
                first_ev = initial_triggered[0]
                termination = TerminationInfo(
                    status=f"event:{first_ev.name}",
                    classification=first_ev.classification,
                    event_name=first_ev.name,
                    time_s=0.0,
                    message=f"{first_ev.description} (already satisfied at initial state t = 0 s).",
                )
        except SolverConvergenceError as exc:
            termination = TerminationInfo(
                status="numerical_failure",
                classification="numerical",
                event_name=None,
                time_s=0.0,
                message=str(exc),
            )

        proto_knots: list[float] = (
            sorted(
                {
                    float(tk)
                    for tk in self.model.protocol.times_s
                    if 0.0 < float(tk) < t_end_s - 1e-12
                }
            )
            if isinstance(self.model.protocol, PiecewiseProfile)
            else []
        )
        knot_idx = 0

        dt = min(cfg.dt_step_s, t_end_s)

        while termination is None and t_curr < t_end_s - 1e-12:
            while knot_idx < len(proto_knots) and proto_knots[knot_idx] <= t_curr + 1e-12:
                knot_idx += 1
            step_dt = min(dt, t_end_s - t_curr)
            if knot_idx < len(proto_knots):
                step_dt = min(step_dt, proto_knots[knot_idx] - t_curr)
            picard_sub: _PicardSubstepResult | None = None

            if cfg.coupling_mode == "explicit_event":
                try:
                    x_next, z_next, q_step, diag_next = self.solver.step_once(
                        t_curr, step_dt, x_curr, z_curr, ext_params=p_ext
                    )
                    if not (
                        np.isfinite(diag_next["voltage_v"])
                        and np.isfinite(diag_next["max_total_sat"])
                    ):
                        raise SolverConvergenceError(
                            f"Non-finite diagnostics at t={t_curr + step_dt:.6g}s."
                        )
                except (
                    RuntimeError,
                    ValueError,
                    ArithmeticError,
                    SolverConvergenceError,
                    ParameterError,
                ) as exc:
                    if step_dt > self.solver_options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                        n_step_backoffs += 1
                        continue
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=(
                            f"Online coupled IDAS step failed at t={t_curr:.4f}s "
                            f"(dt={step_dt:.4g}s): {exc}"
                        ),
                    )
                    break

                p_step_used = p_ext
                step_picard_iters = 0
            else:
                picard_sub = self._solve_picard_substep(
                    t_curr,
                    step_dt,
                    x_curr,
                    z_curr,
                    diag_hist[-1],
                    p_ext,
                    p_ext,
                )
                step_picard_iters = picard_sub.n_iters
                n_picard_total += picard_sub.n_iters

                if not picard_sub.converged and not picard_sub.overflow_event_triggered:
                    if step_dt > self.solver_options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                        n_picard_backoffs += 1
                        n_step_backoffs += 1
                        continue
                    reason = (
                        f"Online Picard step failed at t={t_curr:.4f}s "
                        f"(dt={step_dt:.4g}s): {picard_sub.error}"
                        if picard_sub.error is not None
                        else (
                            f"Online Picard failed to converge within {cfg.picard_max_iter} "
                            f"iterations at t={t_curr:.4f}s (dt={step_dt:.4g}s, "
                            f"residual={picard_sub.pic_res:.3e} > tol={cfg.picard_tol:.3e})."
                        )
                    )
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=reason,
                    )
                    break

                x_next = picard_sub.x_end
                z_next = picard_sub.z_end
                q_step = picard_sub.q_step
                diag_next = picard_sub.diag_end
                p_step_used = picard_sub.p_used

            # Check terminal events against previous accepted step (with finiteness guard)
            triggered: list[EventSpec] = []
            try:
                for ev in self.model.events:
                    if not ev.terminal:
                        continue
                    g_prev = _eval_event_indicator(
                        ev, diag_hist[-1], context=f"at t={t_curr:.6f} s"
                    )
                    g_next = _eval_event_indicator(
                        ev, diag_next, context=f"at t={t_curr + step_dt:.6f} s"
                    )
                    if g_next <= 0.0 and (g_prev > 0.0 or t_curr == 0.0):
                        triggered.append(ev)
            except SolverConvergenceError as exc:
                if step_dt > self.solver_options.dt_min_s * 1.01:
                    dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                    n_step_backoffs += 1
                    if cfg.coupling_mode == "picard_tight":
                        n_picard_backoffs += 1
                    continue
                termination = TerminationInfo(
                    status="numerical_failure",
                    classification="numerical",
                    event_name=None,
                    time_s=t_curr,
                    message=str(exc),
                )
                break

            if triggered:
                if cfg.coupling_mode == "picard_tight":
                    assert picard_sub is not None
                    coupled_candidates: list[
                        tuple[float, EventSpec, _PicardSubstepResult, int]
                    ] = []
                    failed_events: list[tuple[EventSpec, Exception]] = []
                    for ev in triggered:
                        evals_before = self._run_eval_count
                        try:
                            t_cand, sub_cand, ref_iters, _ = self._refine_coupled_event(
                                t_curr,
                                x_curr,
                                z_curr,
                                diag_hist[-1],
                                step_dt,
                                ev,
                                p_ext,
                                picard_sub,
                            )
                            n_picard_total += ref_iters
                            coupled_candidates.append(
                                (t_cand, ev, sub_cand, self._run_eval_count - evals_before)
                            )
                        except (
                            RuntimeError,
                            ValueError,
                            ArithmeticError,
                            SolverConvergenceError,
                            ParameterError,
                        ) as exc:
                            n_picard_total += self._last_refine_iters
                            n_failed_refinements += 1
                            n_failed_refinement_updates += self._run_eval_count - evals_before
                            failed_events.append((ev, exc))

                    if failed_events:
                        if step_dt > self.solver_options.dt_min_s * 1.01:
                            dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                            n_picard_backoffs += 1
                            n_step_backoffs += 1
                            continue
                        failed_names = ", ".join(ev.name for ev, _ in failed_events)
                        termination = TerminationInfo(
                            status="numerical_failure",
                            classification="numerical",
                            event_name=None,
                            time_s=t_curr,
                            message=(
                                f"Coupled event refinement failed for [{failed_names}] in "
                                f"({t_curr:.6f}, {t_curr + step_dt:.6f}] s: {failed_events[0][1]}"
                            ),
                        )
                        break

                    t_ev, best_ev, best_sub, best_evals = min(
                        coupled_candidates, key=lambda item: item[0]
                    )
                    try:
                        for ev in self.model.events:
                            if ev.terminal:
                                _eval_event_indicator(
                                    ev,
                                    best_sub.diag_end,
                                    context=f"at refined terminal state t={t_ev:.6f} s",
                                )
                    except SolverConvergenceError as exc:
                        n_failed_refinements += 1
                        n_failed_refinement_updates += best_evals
                        if step_dt > self.solver_options.dt_min_s * 1.01:
                            dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                            n_picard_backoffs += 1
                            n_step_backoffs += 1
                            continue
                        termination = TerminationInfo(
                            status="numerical_failure",
                            classification="numerical",
                            event_name=None,
                            time_s=t_curr,
                            message=str(exc),
                        )
                        break

                    t_curr = t_ev
                    x_curr = best_sub.x_end
                    z_curr = best_sub.z_end
                    quad_cum = quad_cum + best_sub.q_step
                    p_ext = best_sub.p_end
                    max_picard_res = max(max_picard_res, best_sub.pic_res)
                    max_o2_res = max(max_o2_res, best_sub.o2_res)
                    max_gt_unfrozen = max(max_gt_unfrozen, best_sub.gt_unfrozen)
                    last_d_glob = best_sub.d_glob
                    last_i_mic = best_sub.i_mic
                    d_ev, f_ev = self._unpack_ext_params(p_ext)
                    times.append(t_curr)
                    x_hist.append(x_curr.copy())
                    z_hist.append(z_curr.copy())
                    diag_hist.append(best_sub.diag_end)
                    d_hist.append(d_ev)
                    f_hist.append(f_ev)
                    d_glob_hist.append(last_d_glob)
                    i_mic_hist.append(last_i_mic)
                    picard_iters_hist.append(step_picard_iters)
                    termination = TerminationInfo(
                        status=f"event:{best_ev.name}",
                        classification=best_ev.classification,
                        event_name=best_ev.name,
                        time_s=t_curr,
                        message=best_ev.description,
                    )
                    break

                # Explicit event-triggered mode: refine with the step's frozen lagged parameters,
                # still enforcing strict non-silent failure and earliest-event ordering.
                explicit_candidates: list[
                    tuple[
                        float,
                        EventSpec,
                        tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]],
                    ]
                ] = []
                failed_explicit: list[tuple[EventSpec, Exception]] = []
                for ev in triggered:
                    try:
                        bundle = self.solver.refine_event(
                            t_curr, x_curr, z_curr, step_dt, ev, ext_params=p_step_used
                        )
                        explicit_candidates.append((bundle[0], ev, bundle))
                    except (
                        RuntimeError,
                        ValueError,
                        ArithmeticError,
                        SolverConvergenceError,
                        ParameterError,
                    ) as exc:
                        n_failed_refinements += 1
                        failed_explicit.append((ev, exc))

                if failed_explicit:
                    if step_dt > self.solver_options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                        n_step_backoffs += 1
                        continue
                    failed_names = ", ".join(ev.name for ev, _ in failed_explicit)
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=(
                            f"Online explicit event refinement failed for [{failed_names}] in "
                            f"({t_curr:.6f}, {t_curr + step_dt:.6f}] s: {failed_explicit[0][1]}"
                        ),
                    )
                    break

                _, best_ev, best_bundle = min(explicit_candidates, key=lambda item: item[0])
                t_ev, x_ev, z_ev, q_ev, diag_ev = best_bundle
                try:
                    for ev in self.model.events:
                        if ev.terminal:
                            _eval_event_indicator(
                                ev,
                                diag_ev,
                                context=f"at refined terminal state t={t_ev:.6f} s",
                            )
                except SolverConvergenceError as exc:
                    n_failed_refinements += 1
                    if step_dt > self.solver_options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                        n_step_backoffs += 1
                        continue
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=str(exc),
                    )
                    break

                t_curr = t_ev
                x_curr = x_ev
                z_curr = z_ev
                quad_cum = quad_cum + q_ev
                d_ev, f_ev = self._unpack_ext_params(p_step_used)
                times.append(t_curr)
                x_hist.append(x_curr.copy())
                z_hist.append(z_curr.copy())
                diag_hist.append(diag_ev)
                d_hist.append(d_ev)
                f_hist.append(f_ev)
                d_glob_hist.append(last_d_glob)
                i_mic_hist.append(last_i_mic)
                picard_iters_hist.append(step_picard_iters)
                termination = TerminationInfo(
                    status=f"event:{best_ev.name}",
                    classification=best_ev.classification,
                    event_name=best_ev.name,
                    time_s=t_curr,
                    message=best_ev.description,
                )
                break

            # Prepare post-step micro/algebraic sync before committing the step so any
            # mid-run failure preserves exact conservation of all prior accepted steps
            if cfg.coupling_mode == "explicit_event":
                cur_si = diag_next["s_i"][idx_all]
                cur_t = diag_next["T"][idx_all]
                ds_ice = float(np.max(np.abs(cur_si - last_s_i)))
                dt_temp = float(np.max(np.abs(cur_t - last_t)))
                p_next_ext = p_ext
                z_next_sync = z_next
                diag_next_sync = diag_next
                updated_explicit = False
                post_sync_triggered: list[EventSpec] = []
                if ds_ice >= cfg.ice_trigger_tol or dt_temp >= cfg.temp_trigger_tol_k:
                    try:
                        d_star, f_star, d_g_up, i_m_up, o2_r_up = self.evaluate_micro_feedback(
                            diag_next
                        )
                        d_old, f_old = self._unpack_ext_params(p_ext)
                        d_new = cfg.relax_alpha * d_star + (1.0 - cfg.relax_alpha) * d_old
                        f_new = cfg.relax_alpha * f_star + (1.0 - cfg.relax_alpha) * f_old
                        p_next_ext = self._pack_ext_params(d_new, f_new)
                        z_next_sync = self.solver.reinitialize_algebraic(
                            x_next, z_next, ext_params=p_next_ext, t_s=t_curr + step_dt
                        )
                        diag_next_sync = self.solver.eval_diagnostics(
                            t_curr + step_dt, x_next, z_next_sync, ext_params=p_next_ext
                        )
                        if not (
                            np.isfinite(diag_next_sync["voltage_v"])
                            and np.isfinite(diag_next_sync["max_total_sat"])
                        ):
                            raise SolverConvergenceError(
                                f"Non-finite post-sync diagnostics at t={t_curr + step_dt:.6g}s."
                            )
                        for ev in self.model.events:
                            if not ev.terminal:
                                continue
                            g_pre = _eval_event_indicator(
                                ev,
                                diag_next,
                                context=f"pre-sync at t={t_curr + step_dt:.6f} s",
                            )
                            g_sync = _eval_event_indicator(
                                ev,
                                diag_next_sync,
                                context=f"post-sync at t={t_curr + step_dt:.6f} s",
                            )
                            if g_sync <= 0.0 and (g_pre > 0.0 or t_curr == 0.0):
                                post_sync_triggered.append(ev)
                        updated_explicit = True
                    except (
                        RuntimeError,
                        ValueError,
                        ArithmeticError,
                        SolverConvergenceError,
                        ParameterError,
                    ) as exc:
                        if step_dt > self.solver_options.dt_min_s * 1.01:
                            dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                            n_step_backoffs += 1
                            continue
                        termination = TerminationInfo(
                            status="numerical_failure",
                            classification="numerical",
                            event_name=None,
                            time_s=t_curr,
                            message=(
                                f"Online explicit micro/algebraic sync failed at "
                                f"t={t_curr + step_dt:.4f}s (dt={step_dt:.4g}s): {exc}"
                            ),
                        )
                        break

                t_curr += step_dt
                x_curr = x_next
                z_curr = z_next_sync
                quad_cum = quad_cum + q_step
                diag_next = diag_next_sync
                if updated_explicit:
                    max_o2_res = max(max_o2_res, o2_r_up)
                    max_gt_unfrozen = max(max_gt_unfrozen, self._last_gt_unfrozen_fraction)
                    last_d_glob = d_g_up
                    last_i_mic = i_m_up
                    p_ext = p_next_ext
                    last_s_i = cur_si.copy()
                    last_t = cur_t.copy()

                if post_sync_triggered:
                    best_ev = post_sync_triggered[0]
                    d_rec, f_rec = self._unpack_ext_params(p_ext)
                    times.append(t_curr)
                    x_hist.append(x_curr.copy())
                    z_hist.append(z_curr.copy())
                    diag_hist.append(diag_next)
                    d_hist.append(d_rec)
                    f_hist.append(f_rec)
                    d_glob_hist.append(last_d_glob)
                    i_mic_hist.append(last_i_mic)
                    picard_iters_hist.append(step_picard_iters)
                    termination = TerminationInfo(
                        status=f"event:{best_ev.name}",
                        classification=best_ev.classification,
                        event_name=best_ev.name,
                        time_s=t_curr,
                        message=(
                            f"{best_ev.description} "
                            "(triggered upon post-step micro-macro algebraic sync)."
                        ),
                    )
                    break
            else:
                assert picard_sub is not None
                t_curr += step_dt
                x_curr = picard_sub.x_end
                z_curr = picard_sub.z_end
                quad_cum = quad_cum + picard_sub.q_step
                diag_next = picard_sub.diag_end
                p_ext = picard_sub.p_end
                max_picard_res = max(max_picard_res, picard_sub.pic_res)
                max_o2_res = max(max_o2_res, picard_sub.o2_res)
                max_gt_unfrozen = max(max_gt_unfrozen, picard_sub.gt_unfrozen)
                last_d_glob = picard_sub.d_glob
                last_i_mic = picard_sub.i_mic

            d_rec, f_rec = self._unpack_ext_params(p_ext)
            times.append(t_curr)
            x_hist.append(x_curr.copy())
            z_hist.append(z_curr.copy())
            diag_hist.append(diag_next)
            d_hist.append(d_rec)
            f_hist.append(f_rec)
            d_glob_hist.append(last_d_glob)
            i_mic_hist.append(last_i_mic)
            picard_iters_hist.append(step_picard_iters)

            while pending_snaps and t_curr >= pending_snaps[0] - 1e-9:
                snapshots[float(t_curr)] = self.capture_micro_snapshot(t_curr, diag_next)
                pending_snaps.pop(0)

            # Recover step size gently after any transient backoff
            if dt < cfg.dt_step_s:
                dt = min(dt * 1.4, cfg.dt_step_s)

        if termination is None:
            termination = TerminationInfo(
                status="completed",
                classification="physical",
                event_name=None,
                time_s=t_curr,
                message=f"Completed online coupled integration to t = {t_curr:.2f} s.",
            )

        # Ensure terminal physical state is captured when snapshots were requested
        if (
            cfg.snapshot_times_s is not None
            and termination.classification == "physical"
            and float(t_curr) not in snapshots
        ):
            snapshots[float(t_curr)] = self.capture_micro_snapshot(t_curr, diag_hist[-1])

        wall_s = time.perf_counter() - t_wall0
        n_micro_updates = self._run_eval_count
        net_meta_serializable = {
            str(k): v
            for k, v in self.network.metadata.items()
            if isinstance(v, (str, int, float, bool, list, tuple, dict)) or v is None
        }
        macro_res = self.solver.assemble_result(
            times=times,
            x_hist=x_hist,
            z_hist=z_hist,
            diag_hist=diag_hist,
            inv0=inv0,
            quad_cum=quad_cum,
            termination=termination,
            wall_s=wall_s,
            seed=self.network.seed,
            extra_closures={
                "online_coupling": cfg.to_dict(),
                "n_micro_updates": n_micro_updates,
                "n_picard_iters_total": n_picard_total,
                "n_picard_backoffs": n_picard_backoffs,
                "n_step_backoffs": n_step_backoffs,
                "n_failed_refinements": n_failed_refinements,
                "n_failed_refinement_updates": n_failed_refinement_updates,
                "max_gt_unfrozen_fraction": max_gt_unfrozen,
                "micro_seed": self.network.seed,
                "micro_geometry_hash": self.network.geometry_hash(),
                "micro_n_pores": self.network.n_pores,
                "micro_n_throats": self.network.n_throats,
                "micro_region_names": list(self.network.region_names),
                "micro_porosity": float(self.network.porosity),
                "micro_domain_size_m": [float(d) for d in self.network.domain_size_m],
                "micro_periodic_xy": bool(self.network.periodic_xy),
                "micro_metadata": net_meta_serializable,
            },
            model_protocol_override=f"{self.model.preset.model_protocol}+online-pnm-{cfg.coupling_mode}",
        )

        # Guarantee finite coupling telemetry
        if not math.isfinite(max_picard_res):
            raise SolverConvergenceError("Non-finite Picard residual detected.")

        return OnlineCoupledResult(
            macro_result=macro_res,
            network=self.network,
            coupling_config=cfg,
            slice_map=sm,
            d_o2_rel_history=np.vstack(d_hist),
            f_ecsa_history=np.vstack(f_hist),
            micro_d_global_history=np.asarray(d_glob_hist, dtype=float),
            micro_reactive_current_history=np.asarray(i_mic_hist, dtype=float),
            micro_o2_max_rel_residual=max_o2_res,
            n_micro_updates=n_micro_updates,
            n_picard_iters_total=n_picard_total,
            max_picard_residual=max_picard_res,
            picard_iters_per_step=np.asarray(picard_iters_hist, dtype=int),
            snapshots=snapshots,
            wall_time_s=wall_s,
            n_picard_backoffs=n_picard_backoffs,
            n_step_backoffs=n_step_backoffs,
            n_failed_refinements=n_failed_refinements,
            n_failed_refinement_updates=n_failed_refinement_updates,
            max_gt_unfrozen_fraction=max_gt_unfrozen,
        )


def run_online_coupled_cold_start(
    preset: str | Preset,
    network: PorousNetwork,
    *,
    t_end_s: float = 60.0,
    overrides: dict[str, Any] | None = None,
    stack: LayerStack | None = None,
    protocol: OperatingProtocol | None = None,
    coupling_config: OnlineCouplingConfig | None = None,
    solver_options: SolverOptions | None = None,
) -> OnlineCoupledResult:
    """Convenience entry point to run an online two-way coupled micro-macro cold start."""
    model = MacroModel(
        preset,
        overrides=overrides,
        stack=stack,
        protocol=protocol if protocol is not None else ConstantCurrent(1000.0),
    )
    coupler = OnlineMacroMicroCoupler(
        model,
        network,
        coupling_config=coupling_config,
        solver_options=solver_options,
    )
    return coupler.run(t_end_s=t_end_s)
