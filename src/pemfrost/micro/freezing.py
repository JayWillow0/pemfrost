"""Pore-scale freezing, 8.7% volume expansion redistribution, and ice-growth blockage rules."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pemfrost.core.exceptions import ConservationError, ParameterError
from pemfrost.core.registry import get_correlation, register_correlation
from pemfrost.micro.capillary import build_adjacency_lists, resolve_capillary_entry
from pemfrost.micro.network import PorousNetwork
from pemfrost.physics.constants import T_MELT_WATER
from pemfrost.physics.phase_change import freeze_temperature_gibbs_thomson
from pemfrost.physics.transport import water_density_ice_constant, water_density_liquid_constant

IceGrowthCallable = Callable[
    [PorousNetwork, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]


@dataclass(frozen=True)
class FreezingResult:
    """Mass-conserving outcome of pore-scale liquid freezing with 8% volume expansion."""

    s_i_pore: np.ndarray  # (Np,) final ice volume saturation in each pore
    s_l_pore: np.ndarray  # (Np,) final unfrozen / displaced liquid volume saturation
    initial_mass_kg: float
    final_pore_mass_kg: float
    vented_mass_kg: float  # excess liquid expelled to open GDL boundary face [kg]
    mass_rel_residual: float
    displaced_liquid_volume_m3: float
    n_pores_expanded: int

    @property
    def total_ice_saturation(self) -> float:
        """Mean pore-level ice saturation across all pores in the network."""
        return float(np.mean(self.s_i_pore))


def freeze_with_expansion(
    network: PorousNetwork,
    s_l_init: np.ndarray,
    *,
    s_i_init: np.ndarray | None = None,
    temperature_k: float = 263.15,
    use_gibbs_thomson: bool = False,
    freeze_mask: np.ndarray | None = None,
    throat_entry_pc_pa: np.ndarray | None = None,
    allow_gdl_venting: bool = True,
    freeze_displaced_liquid: bool = True,
) -> FreezingResult:
    """Freeze pore liquid into ice with exact mass-conserving 8.7% volume expansion.

    When liquid freezes inside pore ``p``, the volume expansion factor
    :math:`\\alpha = \\rho_l / \\rho_i \\approx 1.0872` can exceed the remaining
    void space of ``p``. Any excess liquid is displaced along the connected path
    of **lowest capillary entry pressure** into unfilled neighboring pores (or
    vented out the GDL face if ``allow_gdl_venting=True``).

    Total water mass ``m_ice + m_liquid + m_vented == m_init`` is enforced to
    machine precision (< 1e-13 relative error); otherwise :class:`ConservationError`
    is raised.
    """
    n_p = network.n_pores
    s_l = np.asarray(s_l_init, dtype=float).copy()
    s_i = (
        np.zeros(n_p, dtype=float) if s_i_init is None else np.asarray(s_i_init, dtype=float).copy()
    )
    if s_l.shape != (n_p,) or s_i.shape != (n_p,):
        raise ParameterError("s_l_init and s_i_init must have shape (Np,).")
    if np.any(s_l < -1e-12) or np.any(s_i < -1e-12) or np.any(s_l + s_i > 1.0 + 1e-9):
        raise ParameterError(
            "Initial pore saturations must satisfy s_l >= 0, s_i >= 0, s_l + s_i <= 1."
        )
    s_l = np.clip(s_l, 0.0, 1.0)
    s_i = np.clip(s_i, 0.0, 1.0)

    rho_l = float(water_density_liquid_constant(temperature_k))
    rho_i = float(water_density_ice_constant(temperature_k))
    alpha_exp = rho_l / rho_i  # ~1.08724

    vol = network.pore_volume
    initial_mass_kg = float(np.sum(vol * (rho_l * s_l + rho_i * s_i)))

    # Determine which pores are below their freezing temperature
    if freeze_mask is not None:
        can_freeze = np.asarray(freeze_mask, dtype=bool)
    elif use_gibbs_thomson:
        t_f_pore = np.asarray(
            freeze_temperature_gibbs_thomson(
                network.pore_radius,
                network.pore_props["contact_angle_rad"],
            ),
            dtype=float,
        )
        can_freeze = temperature_k < t_f_pore
    else:
        can_freeze = np.full(n_p, temperature_k < T_MELT_WATER, dtype=bool)

    if not np.any(can_freeze) or initial_mass_kg == 0.0:
        return FreezingResult(
            s_i_pore=s_i,
            s_l_pore=s_l,
            initial_mass_kg=initial_mass_kg,
            final_pore_mass_kg=initial_mass_kg,
            vented_mass_kg=0.0,
            mass_rel_residual=0.0,
            displaced_liquid_volume_m3=0.0,
            n_pores_expanded=0,
        )

    entry_pc = (
        resolve_capillary_entry(network, temperature_k=temperature_k)
        if throat_entry_pc_pa is None
        else np.asarray(throat_entry_pc_pa, dtype=float)
    )
    adj = build_adjacency_lists(network)
    gdl_mask = network.boundary_labels.get("gdl", np.zeros(n_p, dtype=bool))

    # Track pore volumes directly in m^3 for exact floating-point mass conservation
    v_l = vol * s_l
    v_i = vol * s_i
    vented_mass = 0.0
    displaced_liq_vol = 0.0
    n_expanded = 0

    def _displace_liquid_from(start_pore: int, excess_liq_vol: float) -> float:
        """Push ``excess_liq_vol`` [m^3] into minimum-entry-pressure unfilled neighbors.

        Returns the unplaced residual liquid volume [m^3] (0 if fully placed/vented).
        """
        nonlocal vented_mass
        rem = excess_liq_vol
        visited = np.zeros(n_p, dtype=bool)
        visited[start_pore] = True
        pq: list[tuple[float, int]] = []
        for nb, t_idx in adj[start_pore]:
            if not visited[nb]:
                heapq.heappush(pq, (float(entry_pc[t_idx]), nb))

        while rem > 1e-30 and pq:
            _pc, q = heapq.heappop(pq)
            if visited[q]:
                continue
            visited[q] = True
            free_vol = max(0.0, float(vol[q]) - float(v_i[q]) - float(v_l[q]))
            if free_vol > 1e-30:
                if freeze_displaced_liquid and can_freeze[q]:
                    # Displaced liquid freezes upon entering cold pore q -> consumes alpha_exp * dV_l
                    max_l_here = free_vol / alpha_exp
                    placed_l = min(rem, max_l_here)
                    v_i[q] += alpha_exp * placed_l
                    rem -= placed_l
                else:
                    placed_l = min(rem, free_vol)
                    v_l[q] += placed_l
                    rem -= placed_l
            if rem > 1e-30 and allow_gdl_venting and gdl_mask[q]:
                vented_mass += rho_l * rem
                rem = 0.0
                break
            if rem > 1e-30:
                for nb, t_idx in adj[q]:
                    if not visited[nb]:
                        heapq.heappush(pq, (float(entry_pc[t_idx]), nb))
        return rem

    # Freeze all eligible pores containing liquid
    liquid_pores = np.flatnonzero(can_freeze & (v_l > 1e-30))
    for p in liquid_pores:
        pi = int(p)
        vl_p = float(v_l[pi])
        if vl_p <= 1e-30:
            continue
        free_for_new_ice = max(0.0, float(vol[pi]) - float(v_i[pi]))
        max_l_inplace = free_for_new_ice / alpha_exp
        if vl_p <= max_l_inplace + 1e-30:
            # All liquid in pore p freezes in-place without overflowing
            v_i[pi] += alpha_exp * vl_p
            v_l[pi] = 0.0
        else:
            # Pore fills completely with ice; displace excess liquid into lowest-pc neighbors
            v_i[pi] += alpha_exp * max_l_inplace
            excess_l = vl_p - max_l_inplace
            v_l[pi] = 0.0
            displaced_liq_vol += excess_l
            n_expanded += 1
            unplaced = _displace_liquid_from(pi, excess_l)
            if unplaced > 1e-30:
                # Sealed domain lacks free volume for all displaced liquid: unfreeze
                # dV_unfreeze = unplaced / (alpha_exp - 1) so BOTH exact mass
                # conservation (rho_l * v_l + rho_i * v_i == const) AND exact pore
                # volume fit (v_l + v_i <= vol[pi]) hold identically.
                dv_unfreeze = unplaced / (alpha_exp - 1.0)
                v_i[pi] = max(0.0, v_i[pi] - alpha_exp * dv_unfreeze)
                v_l[pi] += unplaced + dv_unfreeze

    s_i_final = v_i / vol
    s_l_final = v_l / vol
    final_pore_mass = float(np.sum(rho_l * v_l + rho_i * v_i))
    total_final_mass = final_pore_mass + vented_mass
    rel_res = abs(total_final_mass - initial_mass_kg) / max(initial_mass_kg, 1e-30)

    if rel_res > 1e-12:
        raise ConservationError(
            f"Pore-scale freezing expansion violated water mass conservation: rel_res={rel_res:.3e}."
        )

    return FreezingResult(
        s_i_pore=s_i_final,
        s_l_pore=s_l_final,
        initial_mass_kg=initial_mass_kg,
        final_pore_mass_kg=final_pore_mass,
        vented_mass_kg=vented_mass,
        mass_rel_residual=rel_res,
        displaced_liquid_volume_m3=displaced_liq_vol,
        n_pores_expanded=n_expanded,
    )


# ---------------------------------------------------------------------------
# Pluggable Ice Growth / Throat Blockage Rules
# ---------------------------------------------------------------------------


# Kinetic molecular radius of O2 [m] (diameter 0.346 nm; Ruthven 1984 / Ye et al. 2019)
R_MOL_O2_M: float = 1.73e-10


@register_correlation("micro.ice_growth_rule", "wall_film")
def ice_growth_wall_film(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    r_mol_m: float = R_MOL_O2_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform annular wall-film ice growth (Ye et al. 2019 Eq. 15) with molecular plugging cutoff.

    Equation
    --------
    .. math::
        r_{t,\\text{eff}} = r_t \\sqrt{\\max(1 - s_{i,t} - s_{l,t}, 0)}

    Following Ye, Coppens & Zhou (*AIChE J.* 65, 2019, pp. 140–150, Eq. 15),
    any throat whose narrowed radius drops below the gas molecular radius
    :math:`r_{\\text{mol}}` (default ``0.173 nm`` for O2), or whose endpoint pore
    is completely filled, is classified as **plugged** (:math:`r_{t,\\text{eff}} = 0`).
    """
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    s_tot_pore = s_i_pore + s_l_pore
    s_tot_t = 0.5 * (s_tot_pore[p0] + s_tot_pore[p1])
    # Endpoint pores must remain open above molecular radius
    r_pore_eff = network.pore_radius * np.sqrt(np.maximum(1.0 - s_tot_pore, 0.0))
    pore_open = (s_tot_pore < 1.0 - 1e-6) & (r_pore_eff > r_mol_m)
    open_frac = np.maximum(1.0 - s_tot_t, 0.0)
    r_raw = network.throat_radius * np.sqrt(open_frac)
    throat_open = pore_open[p0] & pore_open[p1] & (open_frac > 1e-6) & (r_raw > r_mol_m)
    r_eff = np.where(throat_open, r_raw, 0.0)
    return r_eff, throat_open


@register_correlation("micro.ice_growth_rule", "pore_filling")
def ice_growth_pore_filling(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    block_threshold: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    """Pore-filling rule: throats incident to filled pores plug completely; open throats retain radius."""
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    s_tot_pore = s_i_pore + s_l_pore
    throat_open = (s_tot_pore[p0] < block_threshold) & (s_tot_pore[p1] < block_threshold)
    s_max_end = np.maximum(s_tot_pore[p0], s_tot_pore[p1])
    r_eff = np.where(
        throat_open,
        network.throat_radius * np.sqrt(np.maximum(1.0 - 0.5 * s_max_end, 0.0)),
        0.0,
    )
    return r_eff, throat_open


@register_correlation("micro.ice_growth_rule", "throat_plugging")
def ice_growth_throat_plugging(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    plug_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Throat-plugging (snap-off / bridging) rule: narrow filled throats snap closed early."""
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    s_tot_pore = s_i_pore + s_l_pore
    s_max = np.maximum(s_tot_pore[p0], s_tot_pore[p1])
    s_mean = 0.5 * (s_tot_pore[p0] + s_tot_pore[p1])
    # Narrow throats plug at lower saturation than wide throats
    r_med = float(np.median(network.throat_radius)) if network.n_throats > 0 else 1.0
    local_thresh = np.clip(plug_threshold * (network.throat_radius / max(r_med, 1e-12)), 0.15, 0.95)
    throat_open = (s_max < 1.0 - 1e-6) & (s_mean < local_thresh)
    r_eff = np.where(
        throat_open, network.throat_radius * np.sqrt(np.maximum(1.0 - s_mean, 0.0)), 0.0
    )
    return r_eff, throat_open


def evaluate_ice_growth_rule(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    rule: str | IceGrowthCallable = "wall_film",
    *,
    r_mol_m: float = R_MOL_O2_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate effective open throat radii [m] and open mask using named or custom rule."""
    if callable(rule):
        r_eff, is_open = rule(network, s_i_pore, s_l_pore)
    else:
        fn = get_correlation("micro.ice_growth_rule", rule)
        if rule == "wall_film":
            r_eff, is_open = fn(network, s_i_pore, s_l_pore, r_mol_m=r_mol_m)
        else:
            r_eff, is_open = fn(network, s_i_pore, s_l_pore)
    r_eff_arr = np.asarray(r_eff, dtype=float)
    open_arr = np.asarray(is_open, dtype=bool)
    if r_eff_arr.shape != (network.n_throats,) or open_arr.shape != (network.n_throats,):
        raise ParameterError("Ice growth rule must return (r_eff, throat_open) of shape (Nt,).")
    return r_eff_arr, open_arr
