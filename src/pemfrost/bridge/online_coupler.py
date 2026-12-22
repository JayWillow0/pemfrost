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
from pemfrost.macro.protocols import ConstantCurrent, OperatingProtocol
from pemfrost.macro.solver import ExternalCellFieldSpec, MacroSolver, SolverOptions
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
    d_o2_power_law,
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
        return len(self.coupled_cell_indices)

    @property
    def n_ccl_slices(self) -> int:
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
                # Guarantee non-empty slice by assigning nearest region pore to slice center
                zmid = 0.5 * (zlo + zhi)
                nearest = int(reg_pores[int(np.argmin(np.abs(z_reg - zmid)))])
                sel = np.asarray([nearest], dtype=np.int64)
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
    if use_mpl:
        mpl_mask = network.region_mask("MPL")
        # Interface z coordinate separating CL and MPL in the micro network
        z_cl_max = float(np.max(z_p[cl_mask]))
        z_mpl_min = float(np.min(z_p[mpl_mask]))
        z_iface = 0.5 * (z_cl_max + z_mpl_min)
        z_top = float(network.domain_size_m[2])
        _partition_region(ccl_idx, cl_mask, 0.0, z_iface, is_cl=True)
        _partition_region(cmpl_idx, mpl_mask, z_iface, z_top, is_cl=False)
    else:
        z_cl_top = float(np.max(z_p[cl_mask])) if has_micro_mpl else float(network.domain_size_m[2])
        _partition_region(ccl_idx, cl_mask, 0.0, z_cl_top, is_cl=True)

    z_edges = np.asarray(z_edges_list, dtype=float)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    z_thick = np.maximum(z_edges[1:] - z_edges[:-1], 1e-12)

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
        c_o2[int_nodes] = np.maximum(np.asarray(spsolve(mat, rhs), dtype=float), 0.0)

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

        # Dry reference normalization (zero-ice calibration)
        t0 = self.model.params.get_constant("macro.t_init")
        p0 = self.model.params.get_constant("macro.p_cathode")
        self._dry_pnm_d_rel = self._compute_dry_pnm_slice_diffusivity(t0, p0)
        self._dry_macro_d_rel = self._compute_dry_macro_slice_diffusivity(t0, p0)
        self._last_micro_state: dict[str, Any] = {}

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
        )
        return np.maximum(d_raw, self.config.d_rel_floor)

    def _assign_slice_saturations(
        self,
        t_slice: np.ndarray,
        s_l_slice: np.ndarray,
        s_i_slice: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministically map 1D slice saturations to per-pore saturations without hysteresis."""
        n_p = self.network.n_pores
        vol = self.network.pore_volume
        s_i_pore = np.zeros(n_p, dtype=float)
        s_l_pore = np.zeros(n_p, dtype=float)

        for k in range(self.slice_map.n_slices):
            ordered = self._slice_sorted_pores[k]
            v_slice = float(np.sum(vol[ordered]))
            if v_slice <= 0.0:
                continue

            # 1. Assign ice strictly to pores below their Gibbs-Thomson freezing temperature
            target_vi = float(np.clip(s_i_slice[k], 0.0, 1.0)) * v_slice
            rem_vi = target_vi
            if rem_vi > 1e-30:
                tk = float(t_slice[k])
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

            # 2. Assign liquid water into remaining unfrozen void in deterministic priority order
            target_vl = float(np.clip(s_l_slice[k], 0.0, 1.0)) * v_slice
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
        else:
            s_l_pore, s_i_pore = self._assign_slice_saturations(t_slice, s_l_slice, s_i_slice)

        t_mean = float(np.mean(t_slice))
        p_mean = float(np.mean(p_slice))
        d_mol = float(d_o2_power_law(t_mean, p_mean))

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

        # 2. Global PNM through-plane diffusivity (full coupled CL+MPL network)
        slab_area = float(net.domain_size_m[0] * net.domain_size_m[1])
        lz_tot = float(sm.slice_z_edges_m[-1] - sm.slice_z_edges_m[0])
        _, j_unit = _solve_network_diffusion_profile(net, g_o2, accessible)
        d_global_rel = (j_unit * lz_tot) / (slab_area * max(d_mol, 1e-30))

        # Per-slice accessible harmonic cut-plane diffusivity (strictly monotone under
        # monotonic freezing and immediately drops to 0 when global GDL percolation is cut)
        conns = net.throat_conns
        acc_t = accessible[conns[:, 0]] & accessible[conns[:, 1]] & (g_o2 > 0.0)
        z_p = net.pore_coords[:, 2]
        dz_t = np.abs(z_p[conns[:, 1]] - z_p[conns[:, 0]])
        d_o2_rel_raw = np.zeros(sm.n_slices, dtype=float)
        for k in range(sm.n_slices):
            p_idx = sm.slice_pore_indices[k]
            if not np.any(accessible[p_idx]):
                d_o2_rel_raw[k] = 0.0
                continue
            plane_ds: list[float] = []
            for t_cut in sm.slice_cutplane_throats[k]:
                open_cut = t_cut[acc_t[t_cut]]
                if open_cut.size == 0:
                    plane_ds.append(0.0)
                else:
                    # Each crossing throat contributes g_t * |dz_t| / A_slab to local D_eff
                    d_plane = float(np.sum(g_o2[open_cut] * dz_t[open_cut])) / (
                        slab_area * max(d_mol, 1e-30)
                    )
                    plane_ds.append(d_plane)
            if any(dp <= 0.0 for dp in plane_ds):
                d_o2_rel_raw[k] = 0.0
            else:
                # Series harmonic mean across the 3 internal cut-planes captures local bottlenecks
                d_o2_rel_raw[k] = len(plane_ds) / sum(1.0 / dp for dp in plane_ds)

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
                j_unit_c = abs(float(self.model._eval_kinetics("cathode", 1.0, eta_k, tk, 1.0)))
                # Convert volumetric rate to per-pore O2 consumption conductance [m^3/s]
                v_slice_bulk = slab_area * float(sm.slice_thickness_m[k])
                tot_pt_k = float(np.sum(pt_area[p_idx]))
                if tot_pt_k > 0.0:
                    w_pt = (pt_area[p_idx] * perc.pore_pt_activity[p_idx]) / tot_pt_k
                    k_rxn[p_idx] = (j_unit_c * v_slice_bulk / (4.0 * FARADAY)) * w_pt
            i_micro, o2_res, c_o2_rxn = _solve_reactive_o2_diagnostic(
                net, g_o2, accessible, perc.pore_pt_activity, c_o2_gdl_mpl, k_rxn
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
        self.evaluate_micro_feedback(diag)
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
            initial_mass_kg=0.0,
            final_pore_mass_kg=float(np.sum(vol * (rho_l * s_l_pore + rho_i * s_i_pore))),
            vented_mass_kg=0.0,
            mass_rel_residual=0.0,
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

    def evaluate_micro_feedback(
        self,
        diag: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Compute calibrated ``(d_o2_rel, f_ecsa)`` feedback from macro diagnostics."""
        sm = self.slice_map
        cfg = self.config
        idx_all = np.asarray(sm.coupled_cell_indices, dtype=np.int64)
        idx_ccl = np.asarray(sm.ccl_cell_indices, dtype=np.int64)

        t_slice = diag["T"][idx_all]
        p_slice = diag["P_gas"][idx_all]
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

        n_micro_updates = 1
        n_picard_total = 0
        max_picard_res = 0.0
        max_o2_res = o2_res0

        last_s_i = diag0["s_i"][idx_all].copy()
        last_t = diag0["T"][idx_all].copy()
        last_d_glob = d_glob0
        last_i_mic = i_mic0

        dt = min(cfg.dt_step_s, t_end_s)
        termination: TerminationInfo | None = None

        while t_curr < t_end_s - 1e-12:
            step_dt = min(dt, t_end_s - t_curr)

            if cfg.coupling_mode == "explicit_event":
                try:
                    x_next, z_next, q_step, diag_next = self.solver.step_once(
                        t_curr, step_dt, x_curr, z_curr, ext_params=p_ext
                    )
                except Exception as exc:
                    if step_dt > self.solver_options.dt_min_s * 2.0:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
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
                # True in-time-step Picard fixed-point iteration from (x_curr, z_curr)
                p_iter = p_ext.copy()
                z_start = z_curr
                step_failed = False
                fail_exc: Exception | None = None
                step_picard_iters = 0
                x_next = x_curr
                z_next = z_curr
                q_step = np.zeros(12, dtype=float)
                diag_next = diag_hist[-1]

                prev_pic_res = float("inf")
                for it in range(cfg.picard_max_iter):
                    step_picard_iters = it + 1
                    n_picard_total += 1
                    try:
                        if it > 0:
                            z_start = self.solver.reinitialize_algebraic(
                                x_curr, z_curr, ext_params=p_iter, t_s=t_curr
                            )
                        x_trial, z_trial, q_trial, diag_trial = self.solver.step_once(
                            t_curr, step_dt, x_curr, z_start, ext_params=p_iter
                        )
                    except Exception as exc:
                        step_failed = True
                        fail_exc = exc
                        break

                    d_star, f_star, d_g_tr, i_m_tr, o2_r_tr = self.evaluate_micro_feedback(
                        diag_trial
                    )
                    n_micro_updates += 1
                    max_o2_res = max(max_o2_res, o2_r_tr)
                    last_d_glob = d_g_tr
                    last_i_mic = i_m_tr

                    d_cur, f_cur = self._unpack_ext_params(p_iter)
                    res_d = float(
                        np.max(
                            np.abs(d_star - d_cur)
                            / np.maximum(np.maximum(d_star, d_cur), cfg.d_rel_floor)
                        )
                    )
                    res_f = float(
                        np.max(
                            np.abs(f_star - f_cur)
                            / np.maximum(np.maximum(f_star, f_cur), cfg.ecsa_floor)
                        )
                    )
                    pic_res = max(res_d, res_f)
                    max_picard_res = max(max_picard_res, pic_res)

                    # Adaptive damping: full step on smooth contractive updates;
                    # damp with relax_alpha near sharp percolation cliffs or non-monotone steps
                    alpha_eff = (
                        1.0
                        if (pic_res < 0.08 and pic_res < 0.8 * prev_pic_res)
                        else cfg.relax_alpha
                    )
                    prev_pic_res = pic_res

                    d_upd = alpha_eff * d_star + (1.0 - alpha_eff) * d_cur
                    f_upd = alpha_eff * f_star + (1.0 - alpha_eff) * f_cur
                    p_next = self._pack_ext_params(d_upd, f_upd)

                    x_next, z_next, q_step, diag_next = x_trial, z_trial, q_trial, diag_trial
                    p_step_used = p_iter
                    p_iter = p_next
                    if pic_res <= cfg.picard_tol:
                        break

                if step_failed:
                    if step_dt > self.solver_options.dt_min_s * 2.0:
                        dt = max(step_dt * 0.5, self.solver_options.dt_min_s)
                        continue
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=(
                            f"Online Picard step failed at t={t_curr:.4f}s "
                            f"(dt={step_dt:.4g}s): {fail_exc}"
                        ),
                    )
                    break

                p_ext = p_iter

            # Check terminal events against previous accepted step
            triggered: list[EventSpec] = []
            for ev in self.model.events:
                if not ev.terminal:
                    continue
                g_prev = ev.indicator(diag_hist[-1])
                g_next = ev.indicator(diag_next)
                if g_next <= 0.0 and (g_prev > 0.0 or t_curr == 0.0):
                    triggered.append(ev)

            if triggered:
                z_ev_start = (
                    self.solver.reinitialize_algebraic(
                        x_curr, z_curr, ext_params=p_step_used, t_s=t_curr
                    )
                    if not np.allclose(p_step_used, p_ext)
                    else z_curr
                )
                best_t = t_curr + step_dt + 1.0
                best_ev = triggered[0]
                best_bundle = (t_curr + step_dt, x_next, z_next, q_step, diag_next)
                for ev in triggered:
                    bundle = self.solver.refine_event(
                        t_curr, x_curr, z_ev_start, step_dt, ev, ext_params=p_step_used
                    )
                    if bundle[0] < best_t:
                        best_t = bundle[0]
                        best_ev = ev
                        best_bundle = bundle
                t_ev, x_ev, z_ev, q_ev, diag_ev = best_bundle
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

            # Accept time step
            t_curr += step_dt
            x_curr = x_next
            z_curr = z_next
            quad_cum = quad_cum + q_step

            # For explicit_event mode: check event trigger & relax update + re-sync algebraic z
            if cfg.coupling_mode == "explicit_event":
                cur_si = diag_next["s_i"][idx_all]
                cur_t = diag_next["T"][idx_all]
                ds_ice = float(np.max(np.abs(cur_si - last_s_i)))
                dt_temp = float(np.max(np.abs(cur_t - last_t)))
                if ds_ice >= cfg.ice_trigger_tol or dt_temp >= cfg.temp_trigger_tol_k:
                    d_star, f_star, d_g_up, i_m_up, o2_r_up = self.evaluate_micro_feedback(
                        diag_next
                    )
                    n_micro_updates += 1
                    max_o2_res = max(max_o2_res, o2_r_up)
                    last_d_glob = d_g_up
                    last_i_mic = i_m_up
                    d_old, f_old = self._unpack_ext_params(p_ext)
                    d_new = cfg.relax_alpha * d_star + (1.0 - cfg.relax_alpha) * d_old
                    f_new = cfg.relax_alpha * f_star + (1.0 - cfg.relax_alpha) * f_old
                    p_ext = self._pack_ext_params(d_new, f_new)
                    z_curr = self.solver.reinitialize_algebraic(
                        x_curr, z_curr, ext_params=p_ext, t_s=t_curr
                    )
                    diag_next = self.solver.eval_diagnostics(
                        t_curr, x_curr, z_curr, ext_params=p_ext
                    )
                    last_s_i = cur_si.copy()
                    last_t = cur_t.copy()
            else:
                # Re-sync algebraic z to converged p_ext at the end of the Picard step
                z_curr = self.solver.reinitialize_algebraic(
                    x_curr, z_curr, ext_params=p_ext, t_s=t_curr
                )
                diag_next = self.solver.eval_diagnostics(t_curr, x_curr, z_curr, ext_params=p_ext)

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
        macro_res = self.solver.assemble_result(
            times=times,
            x_hist=x_hist,
            z_hist=z_hist,
            diag_hist=diag_hist,
            inv0=inv0,
            quad_cum=quad_cum,
            termination=termination,
            wall_s=wall_s,
            extra_closures={
                "online_coupling": cfg.to_dict(),
                "n_micro_updates": n_micro_updates,
                "n_picard_iters_total": n_picard_total,
                "micro_n_pores": self.network.n_pores,
                "micro_n_throats": self.network.n_throats,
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
