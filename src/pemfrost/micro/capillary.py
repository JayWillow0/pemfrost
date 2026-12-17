"""Capillary entry pressure models and quasi-static invasion percolation."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from pemfrost.core.exceptions import ParameterError
from pemfrost.core.registry import get_correlation, register_correlation
from pemfrost.micro.network import PorousNetwork
from pemfrost.physics.transport import water_surface_tension_huo, water_viscosity_vft

CapillaryEntryCallable = Callable[[PorousNetwork, float], np.ndarray]


@register_correlation("micro.capillary_entry", "washburn")
def capillary_entry_washburn(
    network: PorousNetwork,
    temperature_k: float = 263.15,
    *,
    sigma_n_per_m: float | None = None,
) -> np.ndarray:
    """Cylindrical Washburn throat capillary entry pressure [Pa].

    Equation
    --------
    .. math::
        p_{c,\\text{entry},t} = -\\frac{2\\,\\sigma(T)\\cos\\theta_t}{r_t}

    Positive for hydrophobic throats (:math:`\\theta_t > \\pi/2`), negative for
    hydrophilic throats (:math:`\\theta_t < \\pi/2`, spontaneous imbibition).
    """
    sigma = (
        float(water_surface_tension_huo(temperature_k))
        if sigma_n_per_m is None
        else float(sigma_n_per_m)
    )
    theta = network.throat_props["contact_angle_rad"]
    return -2.0 * sigma * np.cos(theta) / network.throat_radius


@register_correlation("micro.capillary_entry", "purcell_toroidal")
def capillary_entry_purcell(
    network: PorousNetwork,
    temperature_k: float = 263.15,
    *,
    sigma_n_per_m: float | None = None,
    toroid_ratio: float = 0.25,
) -> np.ndarray:
    """Shape-corrected Purcell toroidal capillary entry pressure [Pa] for fibrous/granular pores."""
    sigma = (
        float(water_surface_tension_huo(temperature_k))
        if sigma_n_per_m is None
        else float(sigma_n_per_m)
    )
    theta = network.throat_props["contact_angle_rad"]
    r_tor = toroid_ratio * network.throat_radius
    # Maximum meniscus curvature inside converging-diverging toroidal throat
    alpha = np.clip(theta - np.pi / 2.0, -np.pi / 2.0 + 1e-4, np.pi / 2.0 - 1e-4)
    denom = network.throat_radius + r_tor * (1.0 - np.cos(alpha))
    return -2.0 * sigma * np.cos(theta) / np.maximum(denom, 1e-12)


def resolve_capillary_entry(
    network: PorousNetwork,
    temperature_k: float = 263.15,
    entry_model: str | CapillaryEntryCallable = "washburn",
) -> np.ndarray:
    """Evaluate throat capillary entry pressures [Pa] from named model or custom callable."""
    if callable(entry_model):
        pc = np.asarray(entry_model(network, temperature_k), dtype=float)
    else:
        fn = get_correlation("micro.capillary_entry", entry_model)
        pc = np.asarray(fn(network, temperature_k), dtype=float)
    if pc.shape != (network.n_throats,) or not np.all(np.isfinite(pc)):
        raise ParameterError(
            "Capillary entry pressure model must return finite array of shape (Nt,)."
        )
    return pc


@dataclass
class InvasionPercolationResult:
    """Outputs of a Mode A quasi-static capillary invasion percolation simulation."""

    network: PorousNetwork
    invasion_order: np.ndarray  # (n_inv,) pore indices in invasion sequence
    pore_entry_pc_pa: np.ndarray  # (Np,) capillary pressure at invasion [Pa] (inf if uninvaded)
    saturation_curve: np.ndarray  # (n_inv,) cumulative global liquid volume saturation
    cl_saturation_curve: np.ndarray  # (n_inv,) cumulative CL-region liquid volume saturation
    pc_curve_pa: np.ndarray  # (n_inv,) non-decreasing applied capillary pressure envelope [Pa]
    throat_entry_pc_pa: np.ndarray  # (Nt,) raw throat capillary entry pressures [Pa]
    mpl_breakthrough_pc_pa: float | None
    gdl_breakthrough_pc_pa: float | None
    seed_mask: np.ndarray

    def saturation_field_at(
        self,
        target_saturation: float,
        *,
        region: str | None = None,
    ) -> np.ndarray:
        """Return per-pore liquid saturation ``s_l`` achieving ``target_saturation`` exactly.

        Fills pores in exact capillary invasion order; the frontier pore is
        partially filled so the volume-weighted saturation matches
        ``target_saturation`` (up to the maximum reachable invaded volume).
        """
        if not (0.0 <= target_saturation <= 1.0):
            raise ParameterError(f"target_saturation must be in [0, 1], got {target_saturation}.")
        s_l = np.zeros(self.network.n_pores, dtype=float)
        if target_saturation <= 0.0 or self.invasion_order.size == 0:
            return s_l

        vol = self.network.pore_volume
        if region is not None:
            reg_mask = self.network.region_mask(region)
            target_vol = target_saturation * float(np.sum(vol[reg_mask]))
            acc_vol = 0.0
            for p in self.invasion_order:
                if not reg_mask[p]:
                    s_l[p] = 1.0
                    continue
                vp = float(vol[p])
                if acc_vol + vp <= target_vol:
                    s_l[p] = 1.0
                    acc_vol += vp
                else:
                    s_l[p] = max(0.0, min(1.0, (target_vol - acc_vol) / vp))
                    break
            return s_l

        target_vol = target_saturation * self.network.total_pore_volume_m3
        acc_vol = 0.0
        for p in self.invasion_order:
            vp = float(vol[p])
            if acc_vol + vp <= target_vol:
                s_l[p] = 1.0
                acc_vol += vp
            else:
                s_l[p] = max(0.0, min(1.0, (target_vol - acc_vol) / vp))
                break
        return s_l


def build_adjacency_lists(network: PorousNetwork) -> list[list[tuple[int, int]]]:
    """Return adjacency list ``adj[p] = [(neighbor_pore, throat_idx), ...]``."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(network.n_pores)]
    conns = network.throat_conns
    for t_idx in range(network.n_throats):
        p0 = int(conns[t_idx, 0])
        p1 = int(conns[t_idx, 1])
        adj[p0].append((p1, t_idx))
        adj[p1].append((p0, t_idx))
    return adj


def run_invasion_percolation(
    network: PorousNetwork,
    *,
    temperature_k: float = 263.15,
    inlet_label: str = "membrane",
    inlet_mask: np.ndarray | None = None,
    entry_model: str | CapillaryEntryCallable = "washburn",
    blocked_throats: np.ndarray | None = None,
) -> InvasionPercolationResult:
    """Run quasi-static capillary invasion percolation via a min-heap priority queue.

    Advances liquid invasion from ``inlet_mask`` (default: membrane-side CL
    boundary pores) across internal CL and CL–MPL throats strictly in order of
    minimum capillary entry pressure :math:`p_{c,\\text{entry}}`.

    Parameters
    ----------
    network : PorousNetwork
        Target pure-SI T2 pore network.
    temperature_k : float, optional
        Temperature [K] used for liquid surface tension. Defaults to ``263.15`` K.
    inlet_label : str, optional
        Key in ``network.boundary_labels`` used as invasion source if
        ``inlet_mask`` is ``None``. Defaults to ``"membrane"``.
    inlet_mask : np.ndarray, optional
        Explicit boolean mask of source pores (overrides ``inlet_label``).
    entry_model : str or callable, optional
        Capillary entry pressure model name or callable. Defaults to ``"washburn"``.
    blocked_throats : np.ndarray, optional
        Boolean array of shape ``(Nt,)`` marking pre-blocked throats.
    """
    n_p = network.n_pores
    if inlet_mask is None:
        if inlet_label not in network.boundary_labels:
            raise ParameterError(f"Unknown inlet_label '{inlet_label}'.")
        seed_mask = np.asarray(network.boundary_labels[inlet_label], dtype=bool).copy()
    else:
        seed_mask = np.asarray(inlet_mask, dtype=bool).copy()
        if seed_mask.shape != (n_p,):
            raise ParameterError("inlet_mask must have shape (Np,).")
    if not np.any(seed_mask):
        raise ParameterError("Invasion percolation requires at least one seed pore.")

    throat_pc = resolve_capillary_entry(
        network, temperature_k=temperature_k, entry_model=entry_model
    )
    blocked = (
        np.zeros(network.n_throats, dtype=bool)
        if blocked_throats is None
        else np.asarray(blocked_throats, dtype=bool)
    )
    adj = build_adjacency_lists(network)

    invaded = np.zeros(n_p, dtype=bool)
    pore_entry_pc = np.full(n_p, np.inf, dtype=float)
    order: list[int] = []
    pc_env: list[float] = []

    has_mpl = "MPL" in network.region_names
    mpl_mask = network.region_mask("MPL") if has_mpl else np.zeros(n_p, dtype=bool)
    cl_mask = (
        network.region_mask("CL") if "CL" in network.region_names else np.ones(n_p, dtype=bool)
    )
    gdl_mask = network.boundary_labels.get("gdl", np.zeros(n_p, dtype=bool))

    mpl_bt_pc: float | None = None
    gdl_bt_pc: float | None = None

    # Initialize seed pores (order by smallest incident throat entry pressure)
    heap: list[tuple[float, int, int]] = []
    seed_indices = np.flatnonzero(seed_mask)
    min_seed_pc = float(np.min(throat_pc)) if network.n_throats > 0 else 0.0
    applied_pc = min_seed_pc

    for p in seed_indices:
        pi = int(p)
        invaded[pi] = True
        pore_entry_pc[pi] = applied_pc
        order.append(pi)
        pc_env.append(applied_pc)
        for nb, t_idx in adj[pi]:
            if not blocked[t_idx] and not invaded[nb]:
                heapq.heappush(heap, (float(throat_pc[t_idx]), t_idx, nb))

    # Advance front by minimum throat entry pressure
    while heap:
        pc_t, _t_idx, p_next = heapq.heappop(heap)
        if invaded[p_next]:
            continue
        invaded[p_next] = True
        if pc_t > applied_pc:
            applied_pc = pc_t
        pore_entry_pc[p_next] = applied_pc
        order.append(p_next)
        pc_env.append(applied_pc)

        if mpl_bt_pc is None and mpl_mask[p_next]:
            mpl_bt_pc = applied_pc
        if gdl_bt_pc is None and gdl_mask[p_next]:
            gdl_bt_pc = applied_pc

        for nb, t_nb in adj[p_next]:
            if not blocked[t_nb] and not invaded[nb]:
                heapq.heappush(heap, (float(throat_pc[t_nb]), t_nb, nb))

    order_arr = np.asarray(order, dtype=np.int64)
    pc_arr = np.asarray(pc_env, dtype=float)
    cum_vol = np.cumsum(network.pore_volume[order_arr])
    sat_curve = cum_vol / network.total_pore_volume_m3

    cl_vol_total = float(np.sum(network.pore_volume[cl_mask]))
    if cl_vol_total > 0.0:
        cl_vol_steps = np.where(cl_mask[order_arr], network.pore_volume[order_arr], 0.0)
        cl_sat_curve = np.cumsum(cl_vol_steps) / cl_vol_total
    else:
        cl_sat_curve = np.zeros_like(sat_curve)

    return InvasionPercolationResult(
        network=network,
        invasion_order=order_arr,
        pore_entry_pc_pa=pore_entry_pc,
        saturation_curve=sat_curve,
        cl_saturation_curve=cl_sat_curve,
        pc_curve_pa=pc_arr,
        throat_entry_pc_pa=throat_pc,
        mpl_breakthrough_pc_pa=mpl_bt_pc,
        gdl_breakthrough_pc_pa=gdl_bt_pc,
        seed_mask=seed_mask,
    )


def _solve_hydraulic_spanning_flow(
    network: PorousNetwork,
    g_hyd: np.ndarray,
    active_pores: np.ndarray,
    inlet_label: str,
    outlet_label: str,
) -> float:
    """Solve unit-pressure-drop steady Hagen–Poiseuille flow across spanning active pores [m^3/(Pa*s)]."""
    n_p = network.n_pores
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    t_open = (g_hyd > 0.0) & active_pores[p0] & active_pores[p1]
    if not np.any(t_open):
        return 0.0

    op0 = p0[t_open]
    op1 = p1[t_open]
    rows = np.concatenate([op0, op1])
    cols = np.concatenate([op1, op0])
    adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n_p, n_p)).tocsr()
    _, labels = connected_components(adj, directed=False, return_labels=True)

    inlet_mask = np.asarray(network.boundary_labels[inlet_label], dtype=bool) & active_pores
    outlet_mask = np.asarray(network.boundary_labels[outlet_label], dtype=bool) & active_pores
    if not (np.any(inlet_mask) and np.any(outlet_mask)):
        return 0.0

    in_comps = set(np.unique(labels[inlet_mask]).tolist())
    out_comps = set(np.unique(labels[outlet_mask]).tolist())
    span_comps = in_comps & out_comps
    if not span_comps:
        return 0.0

    span_mask = active_pores & np.isin(labels, list(span_comps))
    in_p = span_mask & inlet_mask
    out_p = span_mask & outlet_mask & (~in_p)
    int_p = span_mask & (~in_p) & (~out_p)

    t_act = t_open & span_mask[p0] & span_mask[p1]
    ap0 = p0[t_act]
    ap1 = p1[t_act]
    ag = g_hyd[t_act]

    direct_io = (in_p[ap0] & out_p[ap1]) | (in_p[ap1] & out_p[ap0])
    q_direct = float(np.sum(ag[direct_io]))

    int_idx = np.flatnonzero(int_p)
    n_int = int(int_idx.size)
    if n_int == 0:
        return q_direct

    g2i = np.full(n_p, -1, dtype=np.int64)
    g2i[int_idx] = np.arange(n_int, dtype=np.int64)
    i0 = g2i[ap0]
    i1 = g2i[ap1]
    m0 = i0 >= 0
    m1 = i1 >= 0

    diag = np.zeros(n_int, dtype=float)
    rhs_in = np.zeros(n_int, dtype=float)
    rhs_out = np.zeros(n_int, dtype=float)
    np.add.at(diag, i0[m0], ag[m0])
    np.add.at(diag, i1[m1], ag[m1])

    both_int = m0 & m1
    r_mat = np.concatenate([i0[both_int], i1[both_int], np.arange(n_int, dtype=np.int64)])
    c_mat = np.concatenate([i1[both_int], i0[both_int], np.arange(n_int, dtype=np.int64)])
    v_mat = np.concatenate([-ag[both_int], -ag[both_int], diag])
    mat = coo_matrix((v_mat, (r_mat, c_mat)), shape=(n_int, n_int)).tocsc()

    m0_in = m0 & in_p[ap1]
    m1_in = m1 & in_p[ap0]
    np.add.at(rhs_in, i0[m0_in], ag[m0_in])
    np.add.at(rhs_in, i1[m1_in], ag[m1_in])

    m0_out = m0 & out_p[ap1]
    m1_out = m1 & out_p[ap0]
    np.add.at(rhs_out, i0[m0_out], ag[m0_out])
    np.add.at(rhs_out, i1[m1_out], ag[m1_out])

    inv_sqrt_d = 1.0 / np.sqrt(diag)
    scale_op = diags(inv_sqrt_d, format="csc")
    lu = splu((scale_op @ mat @ scale_op).tocsc())
    p_int = inv_sqrt_d * lu.solve(inv_sqrt_d * rhs_in)
    u_int = inv_sqrt_d * lu.solve(inv_sqrt_d * rhs_out)

    q_in = float(np.dot(rhs_in, u_int)) + q_direct
    q_out = float(np.dot(rhs_out, p_int)) + q_direct
    return max(0.0, 0.5 * (q_in + q_out))


def compute_liquid_relative_permeability(
    network: PorousNetwork,
    invasion: InvasionPercolationResult,
    sat_grid: np.ndarray,
    *,
    inlet_label: str = "membrane",
    outlet_label: str = "gdl",
    temperature_k: float = 263.15,
) -> np.ndarray:
    """Compute PNM Hagen–Poiseuille liquid relative permeability ``k_rl(s_l)`` along invasion sequence.

    At each saturation knot ``s`` in ``sat_grid``, evaluates the steady-state
    liquid flow across the spanning cluster of liquid-invaded pores using
    cylindrical Poiseuille throat conductances
    :math:`g_{l,t} = \\frac{\\pi r_t^4}{8\\mu_l(T) L_t}` and normalizes by the
    fully liquid-saturated single-phase flow :math:`Q_{\\text{sat}}`.
    """
    s_arr = np.asarray(sat_grid, dtype=float)
    mu_l = float(water_viscosity_vft(temperature_k))
    area_mult = network.throat_props.get("area_multiplier")
    scale = np.ones(network.n_throats, dtype=float) if area_mult is None else area_mult
    g_sat = scale * math.pi * (network.throat_radius**4) / (8.0 * mu_l * network.throat_length)

    all_open = np.ones(network.n_pores, dtype=bool)
    q_sat = _solve_hydraulic_spanning_flow(network, g_sat, all_open, inlet_label, outlet_label)
    if q_sat <= 1e-30:
        return np.zeros_like(s_arr, dtype=float)

    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    k_rl = np.zeros_like(s_arr, dtype=float)
    for idx, s_val in enumerate(s_arr):
        s_clamped = float(np.clip(s_val, 0.0, 1.0))
        if s_clamped <= 1e-12:
            k_rl[idx] = 0.0
        elif s_clamped >= 1.0 - 1e-9:
            k_rl[idx] = 1.0
        else:
            s_l_pore = invasion.saturation_field_at(s_clamped)
            liq_mask = s_l_pore > 1e-6
            # Active liquid throat conductance weighted by minimum endpoint fill
            s_throat = np.minimum(s_l_pore[p0], s_l_pore[p1])
            g_curr = np.where(liq_mask[p0] & liq_mask[p1], g_sat * s_throat, 0.0)
            q_curr = _solve_hydraulic_spanning_flow(
                network, g_curr, liq_mask, inlet_label, outlet_label
            )
            k_rl[idx] = float(np.clip(q_curr / q_sat, 0.0, 1.0))
    return k_rl
