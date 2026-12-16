"""Capillary entry pressure models and quasi-static invasion percolation."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pemfrost.core.exceptions import ParameterError
from pemfrost.core.registry import get_correlation, register_correlation
from pemfrost.micro.network import PorousNetwork
from pemfrost.physics.transport import water_surface_tension_huo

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
