"""Dead-cluster percolation pruning, Bosanquet O2 transport, and 3-mechanism Pt deactivation.

Integrates:
1. Mandatory dead-cluster pruning via ``scipy.sparse.csgraph.connected_components``
   guaranteeing non-singular SPD gas Laplacians.
2. Three-state pore accessibility classification (``ACCESSIBLE=0``, ``PLUGGED=1``,
   ``INACCESSIBLE=2``) following Ye, Coppens & Zhou (*AIChE J.* 65, 2019, 140–150, Fig. 2c & Fig. 5).
3. Throat gas conductance with Bosanquet (molecular + Knudsen) and optional
   Renkin–Satterfield / Rao–Coppens restricted configurational hindrance
   :math:`(1 - r_{\\text{mol}}/r_{\\text{eff}})^4`.
4. Exact 4-part Pt catalyst deactivation breakdown separating:
   active accessible Pt, surface site coverage, direct pore plugging, and
   percolation-induced inaccessibility (summing identically to 1.0).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from pemfrost.core.exceptions import ConservationError, ParameterError
from pemfrost.core.registry import get_correlation, register_correlation
from pemfrost.micro.freezing import R_MOL_O2_M, IceGrowthCallable, evaluate_ice_growth_rule
from pemfrost.micro.network import PorousNetwork
from pemfrost.physics.constants import M_O2, P_ATM
from pemfrost.physics.transport import (
    bosanquet_diffusivity,
    d_o2_power_law,
    water_density_ice_constant,
)

# Pore accessibility state codes (Ye et al. 2019 Fig. 2c & Fig. 5)
PORE_ACCESSIBLE: int = 0
PORE_PLUGGED: int = 1
PORE_INACCESSIBLE: int = 2

Direction = Literal["z", "x", "y"]
ConductanceCallable = Callable[[PorousNetwork, np.ndarray, np.ndarray, float, float], np.ndarray]
SiteDeactivationCallable = Callable[[PorousNetwork, np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Throat gas conductance (Bosanquet & Restricted Configurational Bosanquet)
# ---------------------------------------------------------------------------


@register_correlation("micro.throat_gas_conductance", "bosanquet")
def throat_conductance_bosanquet(
    network: PorousNetwork,
    r_throat_eff: np.ndarray,
    throat_open: np.ndarray,
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    *,
    molar_mass_kg_per_mol: float = M_O2,
    d_mol_o2_fn: Callable[[float, float], float] | None = None,
) -> np.ndarray:
    """Cylindrical throat Bosanquet O2 diffusive conductance [m^3/s].

    Applies the coarse-grained pore-bundle area renormalization
    :math:`B_t = \\sqrt{m_a^{2/3} m_b^{2/3}}` stored in ``throat_props["area_multiplier"]``
    (default 1.0 when absent) so homogenized diffusivity is invariant to computational
    pore count at fixed domain volume and porosity.
    """
    d_mol = (
        float(d_o2_power_law(temperature_k, pressure_pa))
        if d_mol_o2_fn is None
        else float(d_mol_o2_fn(temperature_k, pressure_pa))
    )
    g_t = np.zeros(network.n_throats, dtype=float)
    area_mult = network.throat_props.get("area_multiplier")
    mask = throat_open & (r_throat_eff > 0.0)
    if np.any(mask):
        r_m = r_throat_eff[mask]
        d_eff = np.asarray(
            bosanquet_diffusivity(d_mol, r_m, temperature_k, molar_mass_kg_per_mol),
            dtype=float,
        )
        scale = 1.0 if area_mult is None else area_mult[mask]
        g_t[mask] = scale * math.pi * (r_m**2) * d_eff / network.throat_length[mask]
    return g_t


@register_correlation("micro.throat_gas_conductance", "bosanquet_restricted")
def throat_conductance_bosanquet_restricted(
    network: PorousNetwork,
    r_throat_eff: np.ndarray,
    throat_open: np.ndarray,
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    *,
    molar_mass_kg_per_mol: float = M_O2,
    r_mol_m: float = R_MOL_O2_M,
    d_mol_o2_fn: Callable[[float, float], float] | None = None,
) -> np.ndarray:
    """Bosanquet conductance with Renkin–Satterfield / Ye–Coppens configurational hindrance [m^3/s].

    Equation
    --------
    .. math::
        g_t = B_t \\frac{\\pi r_{t,\\text{eff}}^2}{L_t}
        \\left(1 - \\frac{r_{\\text{mol}}}{r_{t,\\text{eff}}}\\right)^4
        \\frac{D_{\\text{mol}} D_{\\text{Kn}}(r_{t,\\text{eff}})}{D_{\\text{mol}} + D_{\\text{Kn}}(r_{t,\\text{eff}})}

    where :math:`B_t = \\sqrt{m_a^{2/3} m_b^{2/3}}` is the 3D scale-invariant pore-bundle
    area multiplier (default 1.0 when ``throat_props["area_multiplier"]`` is absent).

    Note on literature correction: Ye et al. (*AIChE J.* 65,
    2019, Eq. 7) misprinted the steric hindrance ratio as ``(1 - r/r_0)^4``
    (which vanishes for a fresh pore ``r = r_0``); the physically consistent
    Renkin–Satterfield / Rao–Coppens (2012, *Chem. Eng. Sci.* 83:66–76) form
    ``(1 - r_mol / r_eff)^4`` is used here so fresh pores approach 1 and
    conductance vanishes smoothly at the molecular plugging cutoff ``r_eff = r_mol``.
    """
    d_mol = (
        float(d_o2_power_law(temperature_k, pressure_pa))
        if d_mol_o2_fn is None
        else float(d_mol_o2_fn(temperature_k, pressure_pa))
    )
    g_t = np.zeros(network.n_throats, dtype=float)
    area_mult = network.throat_props.get("area_multiplier")
    mask = throat_open & (r_throat_eff > r_mol_m)
    if np.any(mask):
        r_m = r_throat_eff[mask]
        hindrance = (1.0 - r_mol_m / r_m) ** 4
        d_eff = hindrance * np.asarray(
            bosanquet_diffusivity(d_mol, r_m, temperature_k, molar_mass_kg_per_mol),
            dtype=float,
        )
        scale = 1.0 if area_mult is None else area_mult[mask]
        g_t[mask] = scale * math.pi * (r_m**2) * d_eff / network.throat_length[mask]
    return g_t


def evaluate_throat_conductance(
    network: PorousNetwork,
    r_throat_eff: np.ndarray,
    throat_open: np.ndarray,
    *,
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    conductance_model: str | ConductanceCallable = "bosanquet_restricted",
    d_mol_o2_fn: Callable[[float, float], float] | None = None,
) -> np.ndarray:
    """Evaluate throat O2 diffusive conductances [m^3/s] via named model or callable."""
    if callable(conductance_model):
        g = np.asarray(
            conductance_model(network, r_throat_eff, throat_open, temperature_k, pressure_pa),
            dtype=float,
        )
    else:
        fn = get_correlation("micro.throat_gas_conductance", conductance_model)
        if d_mol_o2_fn is not None and conductance_model in ("bosanquet", "bosanquet_restricted"):
            g = np.asarray(
                fn(
                    network,
                    r_throat_eff,
                    throat_open,
                    temperature_k,
                    pressure_pa,
                    d_mol_o2_fn=d_mol_o2_fn,
                ),
                dtype=float,
            )
        else:
            g = np.asarray(
                fn(network, r_throat_eff, throat_open, temperature_k, pressure_pa),
                dtype=float,
            )
    if g.shape != (network.n_throats,) or np.any(g < 0.0) or not np.all(np.isfinite(g)):
        raise ParameterError(
            "Throat conductance model must return finite non-negative (Nt,) array."
        )
    return g


# ---------------------------------------------------------------------------
# Pt Active-Site Surface Deactivation Models (Ye et al. 2019 Eq. 12 adapted to CL ice)
# ---------------------------------------------------------------------------


@register_correlation("micro.tpb_deactivation", "areal_loading")
def pt_activity_areal_loading(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    c_ice_crit_kg_per_m2: float = 4.0e-6,
    liquid_penalty: float = 0.0,
) -> np.ndarray:
    """Local Pt active-site activity via areal ice loading (Ye et al. 2019 Eq. 12 adapted to ice).

    From uniform annular coverage :math:`r = \\sqrt{r_0^2 - 2 C_{\\text{ice}} r_0 / \\rho_i}`,
    the local areal ice mass loading on the pore wall is
    :math:`C_{\\text{ice},p} = \\frac{1}{2}\\rho_i r_{0,p} s_{i,p}` [kg/m^2],
    and local surface activity is :math:`a_p = \\max(1 - C_{\\text{ice},p} / C_{\\text{ice,crit}}, 0)`.
    Default ``c_ice_crit_kg_per_m2 = 4.0e-6`` kg/m^2 corresponds to an effective
    blocking ice film thickness of ~4.4 nm on Pt/ionomer sites.
    """
    rho_i = float(water_density_ice_constant(263.15))
    c_ice = 0.5 * rho_i * network.pore_radius * np.clip(s_i_pore, 0.0, 1.0)
    a_ice = np.clip(1.0 - c_ice / max(c_ice_crit_kg_per_m2, 1e-18), 0.0, 1.0)
    if liquid_penalty > 0.0:
        a_liq = np.clip(1.0 - liquid_penalty * np.clip(s_l_pore, 0.0, 1.0), 0.0, 1.0)
        return a_ice * a_liq
    return a_ice


@register_correlation("micro.tpb_deactivation", "film_thickness")
def pt_activity_film_thickness(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    delta_crit_m: float = 5.0e-9,
) -> np.ndarray:
    """Local Pt active-site activity based on annular ice film thickness ``r_0 - r_eff``."""
    r_eff = network.pore_radius * np.sqrt(np.maximum(1.0 - np.clip(s_i_pore, 0.0, 1.0), 0.0))
    delta_ice = network.pore_radius - r_eff
    return np.clip(1.0 - delta_ice / max(delta_crit_m, 1e-15), 0.0, 1.0)


@register_correlation("micro.tpb_deactivation", "volume_saturation")
def pt_activity_volume_saturation(
    network: PorousNetwork,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    beta_ice: float = 1.5,
    beta_liquid: float = 0.0,
) -> np.ndarray:
    """Power-law Pt active-site coverage factor :math:`(1 - s_i)^{\\beta_i}(1 - s_l)^{\\beta_l}`.

    Default ``beta_ice = 1.5`` captures local catalyst-layer pore-cavity ice coverage
    consistent with PEMFC cold-start models (Jiao & Li 2009; Huo et al. 2019),
    while allowing custom exponents ``beta_ice >= 0`` and ``beta_liquid >= 0``.
    """
    if beta_ice < 0.0 or beta_liquid < 0.0:
        raise ParameterError(
            f"Power-law deactivation exponents must be non-negative, got beta_ice={beta_ice}, beta_liquid={beta_liquid}."
        )
    a_i = np.power(np.clip(1.0 - s_i_pore, 0.0, 1.0), beta_ice)
    if beta_liquid > 0.0:
        a_l = np.power(np.clip(1.0 - s_l_pore, 0.0, 1.0), beta_liquid)
        return a_i * a_l
    return a_i


# ---------------------------------------------------------------------------
# Mandatory Dead-Cluster Percolation Pruning & 3-State Classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PercolationClassification:
    """Three-state pore accessibility & Pt deactivation decomposition (Ye et al. 2019 Fig. 2c)."""

    pore_state: np.ndarray  # (Np,) int: 0=ACCESSIBLE, 1=PLUGGED, 2=INACCESSIBLE
    accessible_mask: np.ndarray  # (Np,) bool: open and connected to gas supply boundary
    spanning_mask: np.ndarray  # (Np,) bool: connected to BOTH supply and target boundaries
    percolating_gas_fraction: float  # open & accessible pore volume / total pore volume
    trapped_gas_fraction: float  # open & inaccessible pore volume / total pore volume
    plugged_pore_fraction: float  # plugged pore volume / total pore volume
    spans_domain: bool
    # Four-term Pt catalyst deactivation decomposition (sums identically to 1.0 when Pt > 0)
    active_pt_ratio: float
    pt_loss_site_coverage: float
    pt_loss_plugged: float
    pt_loss_inaccessible: float
    pore_pt_activity: np.ndarray  # (Np,) effective Pt activity in [0, 1]


def prune_dead_clusters(
    network: PorousNetwork,
    throat_conductance: np.ndarray,
    s_i_pore: np.ndarray,
    s_l_pore: np.ndarray,
    *,
    supply_label: str = "gdl",
    target_label: str = "membrane",
    r_mol_m: float = R_MOL_O2_M,
    tpb_model: str | SiteDeactivationCallable = "volume_saturation",
    tpb_kwargs: Mapping[str, Any] | None = None,
) -> PercolationClassification:
    """Identify accessible, plugged, and isolated-inaccessible pores via connected components.

    Mandatory singularity guard before every sparse gas transport solve.
    Implements the three-way pore state classification and three-mechanism
    catalyst deactivation decomposition of Ye et al. (*AIChE J.* 65, 2019, 140–150).
    """
    n_p = network.n_pores
    s_tot = s_i_pore + s_l_pore
    r_pore_eff = network.pore_radius * np.sqrt(np.maximum(1.0 - s_tot, 0.0))
    pore_is_open = (s_tot < 1.0 - 1e-6) & (r_pore_eff > r_mol_m)

    open_throats = (
        (throat_conductance > 0.0)
        & pore_is_open[network.throat_conns[:, 0]]
        & pore_is_open[network.throat_conns[:, 1]]
    )

    # Build sparse undirected adjacency matrix of open gas throats
    if np.any(open_throats):
        p0 = network.throat_conns[open_throats, 0]
        p1 = network.throat_conns[open_throats, 1]
        rows = np.concatenate([p0, p1])
        cols = np.concatenate([p1, p0])
        data = np.ones(rows.size, dtype=np.int8)
        adj = coo_matrix((data, (rows, cols)), shape=(n_p, n_p)).tocsr()
    else:
        adj = csr_matrix((n_p, n_p), dtype=np.int8)

    _, labels = connected_components(adj, directed=False, return_labels=True)

    supply_mask = np.asarray(network.boundary_labels[supply_label], dtype=bool) & pore_is_open
    target_mask = np.asarray(network.boundary_labels[target_label], dtype=bool) & pore_is_open

    supply_comp = set(np.unique(labels[supply_mask]).tolist()) if np.any(supply_mask) else set()
    target_comp = set(np.unique(labels[target_mask]).tolist()) if np.any(target_mask) else set()
    spanning_comp = supply_comp & target_comp

    accessible_mask = (
        pore_is_open & np.isin(labels, list(supply_comp))
        if supply_comp
        else np.zeros(n_p, dtype=bool)
    )
    spanning_mask = (
        pore_is_open & np.isin(labels, list(spanning_comp))
        if spanning_comp
        else np.zeros(n_p, dtype=bool)
    )

    pore_state = np.full(n_p, PORE_INACCESSIBLE, dtype=np.int8)
    pore_state[~pore_is_open] = PORE_PLUGGED
    pore_state[accessible_mask] = PORE_ACCESSIBLE

    vol = network.pore_volume
    v_tot = network.total_pore_volume_m3
    v_acc = float(np.sum(vol[accessible_mask] * np.maximum(1.0 - s_tot[accessible_mask], 0.0)))
    inacc_mask = pore_state == PORE_INACCESSIBLE
    v_trap = float(np.sum(vol[inacc_mask] * np.maximum(1.0 - s_tot[inacc_mask], 0.0)))
    v_plug = float(np.sum(vol[pore_state == PORE_PLUGGED]))

    # Local Pt site activity (Mechanism a: surface coverage)
    extra_kwargs = dict(tpb_kwargs) if tpb_kwargs else {}
    if callable(tpb_model):
        local_site_act = np.asarray(
            tpb_model(network, s_i_pore, s_l_pore, **extra_kwargs), dtype=float
        )
    else:
        fn = get_correlation("micro.tpb_deactivation", tpb_model)
        local_site_act = np.asarray(fn(network, s_i_pore, s_l_pore, **extra_kwargs), dtype=float)
    local_site_act = np.clip(local_site_act, 0.0, 1.0)

    # Combine all three mechanisms: site coverage + pore plugging + percolation inaccessibility
    pt_area = network.pore_props["pt_area_m2"]
    pt_total = float(np.sum(pt_area))
    eff_pt_act = np.where(accessible_mask, local_site_act, 0.0)

    if pt_total > 0.0:
        active_pt_ratio = float(np.sum(pt_area * eff_pt_act)) / pt_total
        pt_loss_site_cov = (
            float(np.sum(pt_area[accessible_mask] * (1.0 - local_site_act[accessible_mask])))
            / pt_total
        )
        pt_loss_plugged = float(np.sum(pt_area[pore_state == PORE_PLUGGED])) / pt_total
        pt_loss_inacc = float(np.sum(pt_area[pore_state == PORE_INACCESSIBLE])) / pt_total
    else:
        active_pt_ratio = 0.0
        pt_loss_site_cov = 0.0
        pt_loss_plugged = 0.0
        pt_loss_inacc = 0.0

    return PercolationClassification(
        pore_state=pore_state,
        accessible_mask=accessible_mask,
        spanning_mask=spanning_mask,
        percolating_gas_fraction=v_acc / v_tot,
        trapped_gas_fraction=v_trap / v_tot,
        plugged_pore_fraction=v_plug / v_tot,
        spans_domain=len(spanning_comp) > 0,
        active_pt_ratio=active_pt_ratio,
        pt_loss_site_coverage=pt_loss_site_cov,
        pt_loss_plugged=pt_loss_plugged,
        pt_loss_inaccessible=pt_loss_inacc,
        pore_pt_activity=eff_pt_act,
    )


# ---------------------------------------------------------------------------
# Directional Effective O2 Diffusivity Solver (SPD Pruned Laplacian)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GasTransportResult:
    """Effective O2 diffusion and percolation metrics along one direction."""

    direction: Direction
    d_eff_m2_per_s: float
    d_mol_m2_per_s: float
    relative_diffusivity: float  # D_eff / D_mol
    tortuosity: float  # eps_open * D_mol / D_eff (inf if non-percolating)
    inlet_flux_mol_per_s: float
    outlet_flux_mol_per_s: float
    flux_conservation_rel_residual: float
    c_o2_pore: np.ndarray  # (Np,) normalized O2 concentration (NaN in non-spanning pores)
    percolation: PercolationClassification
    throat_conductance: np.ndarray  # (Nt,) [m^3/s]
    r_throat_eff: np.ndarray  # (Nt,) [m]
    throat_open: np.ndarray  # (Nt,) bool


def _direction_faces_and_geometry(
    network: PorousNetwork, direction: Direction
) -> tuple[str, str, float, float]:
    lx, ly, lz = network.domain_size_m
    if direction == "z":
        return "gdl", "membrane", lz, lx * ly
    if direction == "x":
        return "x_min", "x_max", lx, ly * lz
    if direction == "y":
        return "y_min", "y_max", ly, lx * lz
    raise ParameterError(f"Direction must be 'z', 'x', or 'y', got '{direction}'.")


def compute_effective_o2_diffusivity(
    network: PorousNetwork,
    s_i_pore: np.ndarray | None = None,
    s_l_pore: np.ndarray | None = None,
    *,
    direction: Direction = "z",
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    ice_growth_rule: str | IceGrowthCallable = "wall_film",
    conductance_model: str | ConductanceCallable = "bosanquet_restricted",
    tpb_model: str | SiteDeactivationCallable = "volume_saturation",
    tpb_kwargs: Mapping[str, Any] | None = None,
    r_mol_m: float = R_MOL_O2_M,
    d_mol_o2_fn: Callable[[float, float], float] | None = None,
) -> GasTransportResult:
    """Solve steady-state O2 diffusion on the pruned percolating subgraph.

    Applies Dirichlet ``c = 1`` on the supply face and ``c = 0`` on the opposite
    face across the spanning open cluster, verifying discrete species flux
    conservation ``|J_in - J_out| / J_in < 1e-10``.
    """
    n_p = network.n_pores
    s_i = np.zeros(n_p, dtype=float) if s_i_pore is None else np.asarray(s_i_pore, dtype=float)
    s_l = np.zeros(n_p, dtype=float) if s_l_pore is None else np.asarray(s_l_pore, dtype=float)

    d_mol = (
        float(d_o2_power_law(temperature_k, pressure_pa))
        if d_mol_o2_fn is None
        else float(d_mol_o2_fn(temperature_k, pressure_pa))
    )
    r_eff, throat_open = evaluate_ice_growth_rule(
        network, s_i, s_l, rule=ice_growth_rule, r_mol_m=r_mol_m
    )
    g_t = evaluate_throat_conductance(
        network,
        r_eff,
        throat_open,
        temperature_k=temperature_k,
        pressure_pa=pressure_pa,
        conductance_model=conductance_model,
        d_mol_o2_fn=d_mol_o2_fn,
    )

    inlet_label, outlet_label, length_m, area_m2 = _direction_faces_and_geometry(network, direction)
    perc = prune_dead_clusters(
        network,
        g_t,
        s_i,
        s_l,
        supply_label=inlet_label,
        target_label=outlet_label,
        r_mol_m=r_mol_m,
        tpb_model=tpb_model,
        tpb_kwargs=tpb_kwargs,
    )

    c_field = np.full(n_p, np.nan, dtype=float)
    if not perc.spans_domain:
        return GasTransportResult(
            direction=direction,
            d_eff_m2_per_s=0.0,
            d_mol_m2_per_s=d_mol,
            relative_diffusivity=0.0,
            tortuosity=float("inf"),
            inlet_flux_mol_per_s=0.0,
            outlet_flux_mol_per_s=0.0,
            flux_conservation_rel_residual=0.0,
            c_o2_pore=c_field,
            percolation=perc,
            throat_conductance=g_t,
            r_throat_eff=r_eff,
            throat_open=throat_open,
        )

    # Identify Dirichlet boundary pores and interior unknown pores inside the spanning cluster
    inlet_pores = perc.spanning_mask & network.boundary_labels[inlet_label]
    outlet_pores = perc.spanning_mask & network.boundary_labels[outlet_label] & (~inlet_pores)
    interior_pores = perc.spanning_mask & (~inlet_pores) & (~outlet_pores)

    # Active throats inside the spanning cluster
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    t_active = (g_t > 0.0) & perc.spanning_mask[p0] & perc.spanning_mask[p1]
    ap0 = p0[t_active]
    ap1 = p1[t_active]
    ag = g_t[t_active]

    c_field[inlet_pores] = 1.0
    c_field[outlet_pores] = 0.0

    # Direct inlet-to-outlet throats (if any exist without an interior node)
    direct_io = (inlet_pores[ap0] & outlet_pores[ap1]) | (inlet_pores[ap1] & outlet_pores[ap0])
    j_direct = float(np.sum(ag[direct_io]))

    int_idx = np.flatnonzero(interior_pores)
    n_int = int(int_idx.size)
    if n_int > 0:
        global_to_int = np.full(n_p, -1, dtype=np.int64)
        global_to_int[int_idx] = np.arange(n_int, dtype=np.int64)

        i0 = global_to_int[ap0]
        i1 = global_to_int[ap1]

        # Diagonal accumulation for every active throat incident to an interior pore
        diag = np.zeros(n_int, dtype=float)
        rhs_in = np.zeros(n_int, dtype=float)
        rhs_out = np.zeros(n_int, dtype=float)

        m0_int = i0 >= 0
        m1_int = i1 >= 0
        np.add.at(diag, i0[m0_int], ag[m0_int])
        np.add.at(diag, i1[m1_int], ag[m1_int])

        # Off-diagonal entries for interior-interior throats
        both_int = m0_int & m1_int
        r_off = np.concatenate([i0[both_int], i1[both_int], np.arange(n_int, dtype=np.int64)])
        c_off = np.concatenate([i1[both_int], i0[both_int], np.arange(n_int, dtype=np.int64)])
        v_off = np.concatenate([-ag[both_int], -ag[both_int], diag])
        mat = coo_matrix((v_off, (r_off, c_off)), shape=(n_int, n_int)).tocsc()

        # RHS for c (c_inlet=1, c_outlet=0) and dual u = 1 - c (u_inlet=0, u_outlet=1)
        m0_from_inlet = m0_int & inlet_pores[ap1]
        m1_from_inlet = m1_int & inlet_pores[ap0]
        np.add.at(rhs_in, i0[m0_from_inlet], ag[m0_from_inlet])
        np.add.at(rhs_in, i1[m1_from_inlet], ag[m1_from_inlet])

        m0_from_outlet = m0_int & outlet_pores[ap1]
        m1_from_outlet = m1_int & outlet_pores[ap0]
        np.add.at(rhs_out, i0[m0_from_outlet], ag[m0_from_outlet])
        np.add.at(rhs_out, i1[m1_from_outlet], ag[m1_from_outlet])

        # Symmetric Jacobi scaling D^{-1/2} A D^{-1/2} + LU + iterative refinement
        # eliminates high-contrast conductance ill-conditioning near percolation thresholds.
        inv_sqrt_d = 1.0 / np.sqrt(diag)
        scale_op = diags(inv_sqrt_d, format="csc")
        mat_scaled = (scale_op @ mat @ scale_op).tocsc()
        lu = splu(mat_scaled)

        def _solve_refined(rhs_vec: np.ndarray) -> np.ndarray:
            x = inv_sqrt_d * lu.solve(inv_sqrt_d * rhs_vec)
            rhs_norm = max(float(np.linalg.norm(rhs_vec)), 1e-30)
            for _ in range(2):
                res = rhs_vec - mat @ x
                if float(np.linalg.norm(res)) <= 1e-15 * rhs_norm:
                    break
                x = x + inv_sqrt_d * lu.solve(inv_sqrt_d * res)
            return np.asarray(x, dtype=float)

        c_int = _solve_refined(rhs_in)
        u_int = _solve_refined(rhs_out)
        if not (np.all(np.isfinite(c_int)) and np.all(np.isfinite(u_int))):
            raise ConservationError(
                "Pruned gas Laplacian solve produced non-finite concentrations."
            )
        if float(np.max(np.abs((c_int + u_int) - 1.0))) > 1e-6:
            raise ConservationError(
                "Pruned gas Laplacian dual-solution consistency check failed (c + u != 1)."
            )
        c_field[int_idx] = c_int

        # Cancellation-free discrete molar fluxes:
        # J_in = sum g * (1 - c_p) = rhs_in . u_int + j_direct
        # J_out = sum g * (c_p - 0) = rhs_out . c_int + j_direct
        j_in = float(np.dot(rhs_in, u_int)) + j_direct
        j_out = float(np.dot(rhs_out, c_int)) + j_direct
    else:
        j_in = j_direct
        j_out = j_direct

    flux_rel_res = abs(j_in - j_out) / max(abs(j_in), abs(j_out), 1e-30)
    if flux_rel_res > 1e-9:
        raise ConservationError(
            f"O2 network flux conservation violated: J_in={j_in:.4e}, J_out={j_out:.4e}, rel={flux_rel_res:.3e}."
        )

    # Effective diffusivity D_eff = J * L / (A * delta_c) with delta_c = 1.0
    d_eff = max(0.0, 0.5 * (j_in + j_out) * length_m / area_m2)
    rel_d = d_eff / d_mol
    eps_open = network.porosity * perc.percolating_gas_fraction
    tort = (eps_open * d_mol / d_eff) if d_eff > 1e-30 else float("inf")

    return GasTransportResult(
        direction=direction,
        d_eff_m2_per_s=d_eff,
        d_mol_m2_per_s=d_mol,
        relative_diffusivity=rel_d,
        tortuosity=tort,
        inlet_flux_mol_per_s=j_in,
        outlet_flux_mol_per_s=j_out,
        flux_conservation_rel_residual=flux_rel_res,
        c_o2_pore=c_field,
        percolation=perc,
        throat_conductance=g_t,
        r_throat_eff=r_eff,
        throat_open=throat_open,
    )
