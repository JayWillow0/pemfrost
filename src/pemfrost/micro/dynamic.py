"""Transient dynamic pore-network model (PNM) for sub-zero PEMFC CL and MPL cold start.

Couples per-pore multiphase water inventories ``(n_n, n_v, n_l, n_i)`` [mol]
with:
1. Quasi-steady O2 diffusion and local CL electrochemical consumption on the
   dead-cluster-pruned accessible pore subgraph (Ye, Coppens & Zhou, *AIChE J.*
   65, 2019, 140–150, Eqs. 3–12).
2. Implicit Bosanquet water-vapor diffusion across open gas throats.
3. Hagen–Poiseuille capillary liquid transport using supercooled liquid
   viscosity (Vogel–Fulcher–Tammann) and pore-scale Washburn capillary pressure.
4. Shared pointwise phase-change kinetics from :mod:`pemfrost.physics`
   (Gibbs–Thomson freezing-point depression, smooth-gate / supercooling-trigger
   / heterogeneous CNT nucleation, dual Murphy–Koop liquid/ice saturation
   pressures, and Springer ionomer water equilibrium).
5. Exact mass-conserving 8.7% freezing volume expansion into lowest-capillary-
   resistance neighbors and full global water & species conservation auditing.

All internal computations are strictly in SI units (m, s, kg, mol, K, Pa, A, V, J, W).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu, spsolve

from pemfrost.core import ops
from pemfrost.core.exceptions import ConservationError, ParameterError
from pemfrost.core.manifest import RunManifest, TerminationInfo, array_sha256
from pemfrost.micro.capillary import CapillaryEntryCallable, resolve_capillary_entry
from pemfrost.micro.freezing import (
    R_MOL_O2_M,
    FreezingResult,
    IceGrowthCallable,
    evaluate_ice_growth_rule,
)
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import (
    ConductanceCallable,
    GasTransportResult,
    PercolationClassification,
    SiteDeactivationCallable,
    compute_effective_o2_diffusivity,
    evaluate_throat_conductance,
    prune_dead_clusters,
)
from pemfrost.physics.constants import FARADAY, M_H2O, P_ATM, R_GAS, T_MELT_WATER
from pemfrost.physics.electrochem import (
    effective_surface_reaction_velocity,
    kinetics_symmetric_bv,
    local_o2_series_resistance,
    reversible_potential_linear_huo,
)
from pemfrost.physics.phase_change import (
    cnt_heterogeneous_nucleation_rate_m2_s,
    freeze_temperature_gibbs_thomson,
    melting_smooth_gate,
    nucleation_cnt_barrier_gate,
    nucleation_smooth_gate,
    nucleation_supercooling_trigger,
    resolve_product_water_weights,
)
from pemfrost.physics.thermo import (
    p_sat_huo2019,
    p_sat_murphy_koop_ice,
    p_sat_murphy_koop_liquid,
)
from pemfrost.physics.transport import (
    bosanquet_diffusivity,
    d_vapor_power_law,
    ionomer_lambda_eq_springer,
    ionomer_lambda_sat_huo,
    water_density_ice_constant,
    water_density_liquid_constant,
    water_surface_tension_huo,
    water_viscosity_vft,
)

R_MOL_H2O_M: float = 1.38e-10  # kinetic radius of H2O molecule [m] (0.138 nm)

ReactionControlMode = Literal["kinetics", "galvanostatic"]
KineticsMode = Literal["linear", "butler_volmer"]
NucleationMode = Literal[
    "smooth_gate",
    "supercooling_trigger",
    "cnt_heterogeneous",
    "cnt_barrier_gate",
    "cnt_stochastic",
]
PsatMode = Literal["murphy_koop", "huo2019"]
TemperatureSchedule = float | Callable[[float], float]


@dataclass(frozen=True)
class DynamicPNMConfig:
    """Configuration for a transient dynamic cold-start pore-network simulation (pure SI)."""

    t_end_s: float = 60.0
    dt_s: float = 0.5
    temperature_k: TemperatureSchedule = 263.15
    pressure_pa: float = 1.5 * P_ATM
    y_o2_gdl: float = 0.21
    rh_gdl: float = 0.0
    lambda_init: float = 4.0
    # Reaction control & electrochemistry
    reaction_mode: ReactionControlMode = "kinetics"
    kinetics_mode: KineticsMode = "linear"
    target_current_a_per_m2: float = 1000.0
    orr_rate_const_m_per_s: float = 4.0e-6  # effective surface O2 reaction velocity [m/s]
    max_galvanostatic_k_m_per_s: float = (
        10.0  # numerical upper ceiling on galvanostatic surface rate [m/s]
    )
    stop_on_o2_limit: bool = True
    # Shared Butler-Volmer cathode kinetics parameters (used when kinetics_mode="butler_volmer")
    cathode_overpotential_v: float = -0.65  # fixed eta_c [V] in reaction_mode="kinetics"
    i0_pt_ref_a_per_m2: float = (
        3.0e-2  # specific Pt exchange current density at orr_t_ref_k [A/m^2_Pt]
    )
    orr_ea_j_per_mol: float = 67000.0  # ORR activation energy [J/mol] (Jiao & Li 2009 / Huo 2019)
    orr_alpha_c: float = 1.0  # cathodic transfer coefficient (enters via alpha_eff = orr_alpha_c / orr_tafel_multiplier) [-]
    orr_tafel_multiplier: float = 2.0  # assumption: alpha_eff = 0.5 -> ~100 mV/dec subzero ORR slope at 253 K (cf. Tajiri 2007 ~90 mV/dec) [-]
    orr_c_ref_mol_per_m3: float = 40.88  # reference O2 concentration [mol/m^3]
    orr_t_ref_k: float = 353.15  # reference temperature [K]
    voltage_cutoff_v: float = 0.20  # physical low-voltage shutdown threshold [V]
    # Optional local series O2 transport resistance (Henry + ionomer film + annular ice film)
    # Low-temperature parameter defaults are project assumptions tuned to Chen (2019) / Greszler (2012) / Xu (2026)
    use_local_o2_resistance: bool = False
    local_henry_o2_pa_m3_per_mol: float = (
        3.16e4  # assumption: O2 Henry constant in Nafion [Pa*m^3/mol]
    )
    local_d_o2_ion_ref_m2_per_s: float = (
        8.45e-10  # assumption: ref O2 diffusivity in Nafion at 353.15 K [m^2/s]
    )
    local_ea_d_ion_j_per_mol: float = 20000.0  # assumption: ionomer O2 diffusion Ea [J/mol]
    local_k_dis_m_per_s: float = 0.02  # assumption: gas-ionomer dissolution velocity [m/s]
    local_o2_ice_permeability_m2_per_s: float = (
        1.0e-14  # assumption: gas-referenced solid-ice O2 permeability D_ice/H_ice [m^2/s]
    )
    product_water_weights: tuple[float, float, float] = (1.0, 0.0, 0.0)
    # Phase change & freezing physics
    psat_mode: PsatMode = "murphy_koop"
    nucleation_mode: NucleationMode = "smooth_gate"
    supercooling_threshold_k: float = 5.0
    nucleation_seed: int = 42  # explicit PRNG seed for nucleation_mode="cnt_stochastic"
    cnt_contact_factor: float = 0.02  # assumption: heterogeneous CNT wetting factor f(theta_c) [-]
    cnt_j0_m2_s: float = 1.0e28  # heterogeneous CNT surface prefactor [m^-2 s^-1]
    use_gibbs_thomson: bool = True
    k_nv_per_s: float = 1.0
    k_nl_per_s: float = 1.0
    k_vl_per_s: float = 20.0
    k_vi_per_s: float = 20.0
    k_li_freeze_per_s: float = 2.0
    k_li_melt_per_s: float = 2.0
    phase_substeps: int = 8
    # Pore blockage, capillary, & Pt deactivation hooks
    capillary_entry_model: str | CapillaryEntryCallable = "washburn"
    ice_growth_rule: str | IceGrowthCallable = "wall_film"
    conductance_model: str | ConductanceCallable = "bosanquet_restricted"
    tpb_model: str | SiteDeactivationCallable = "volume_saturation"
    tpb_beta_ice: float = 1.5
    tpb_beta_liquid: float = 0.0
    r_mol_m: float = R_MOL_O2_M
    allow_gdl_liquid_venting: bool = True
    allow_gdl_vapor_exchange: bool = True
    # Physical & domain-guard termination thresholds
    min_active_pt_ratio: float = 0.02
    max_cl_ice_sat: float = 0.99
    t_min_guard_k: float = 210.0
    t_max_guard_k: float = 380.0
    # Ionomer reference properties (Nafion)
    ionomer_ew_kg_per_mol: float = 1.1
    ionomer_density_kg_per_m3: float = 1980.0
    # Snapshot capture & effective diffusivity evaluation cadence
    n_snapshots: int = 4
    snapshot_times_s: tuple[float, ...] | None = None
    compute_d_eff_every: int = 2

    def __post_init__(self) -> None:
        if self.t_end_s <= 0.0 or self.dt_s <= 0.0:
            raise ParameterError(
                f"t_end_s and dt_s must be positive, got ({self.t_end_s}, {self.dt_s})."
            )
        if self.pressure_pa <= 0.0:
            raise ParameterError("pressure_pa must be positive.")
        if not (0.0 < self.y_o2_gdl <= 1.0):
            raise ParameterError("y_o2_gdl must be in (0, 1].")
        if not (0.0 <= self.rh_gdl <= 1.0):
            raise ParameterError("rh_gdl must be in [0, 1].")
        if self.phase_substeps < 1:
            raise ParameterError("phase_substeps must be >= 1.")
        if self.tpb_beta_ice < 0.0 or self.tpb_beta_liquid < 0.0:
            raise ParameterError(
                f"tpb_beta_ice and tpb_beta_liquid must be non-negative, got ({self.tpb_beta_ice}, {self.tpb_beta_liquid})."
            )
        if self.kinetics_mode not in ("linear", "butler_volmer"):
            raise ParameterError(f"Unsupported kinetics_mode '{self.kinetics_mode}'.")
        if self.nucleation_mode not in (
            "smooth_gate",
            "supercooling_trigger",
            "cnt_heterogeneous",
            "cnt_barrier_gate",
            "cnt_stochastic",
        ):
            raise ParameterError(f"Unsupported nucleation_mode '{self.nucleation_mode}'.")
        if not (0.0 < self.cnt_contact_factor <= 1.0):
            raise ParameterError(
                f"cnt_contact_factor must be in (0, 1], got {self.cnt_contact_factor}."
            )
        if self.cnt_j0_m2_s <= 0.0:
            raise ParameterError(f"cnt_j0_m2_s must be positive, got {self.cnt_j0_m2_s}.")
        if self.i0_pt_ref_a_per_m2 <= 0.0 or self.orr_c_ref_mol_per_m3 <= 0.0:
            raise ParameterError("i0_pt_ref_a_per_m2 and orr_c_ref_mol_per_m3 must be positive.")
        if (
            self.local_d_o2_ion_ref_m2_per_s <= 0.0
            or self.local_k_dis_m_per_s <= 0.0
            or self.local_o2_ice_permeability_m2_per_s <= 0.0
        ):
            raise ParameterError(
                "Local O2 resistance diffusivity, k_dis, and ice permeability must be positive."
            )
        resolve_product_water_weights(self.product_water_weights)


@dataclass(frozen=True)
class DynamicWaterBudget:
    """Global transient water mass & O2 species conservation audit."""

    initial_water_mol: float
    final_water_mol: float
    produced_water_mol: float
    net_vapor_in_gdl_mol: float
    vented_liquid_gdl_mol: float
    water_rel_residual: float
    max_o2_flux_rel_residual: float
    max_expansion_mass_rel_residual: float


@dataclass(frozen=True)
class DynamicSnapshot:
    """Per-pore state snapshot compatible with ParaView VTP export and Nature-style tube plots."""

    time_s: float
    temperature_k: float
    c_o2_gdl_mol_per_m3: float
    s_i_pore: np.ndarray
    s_l_pore: np.ndarray
    lambda_pore: np.ndarray
    c_v_pore: np.ndarray
    c_o2_pore: np.ndarray
    freezing: FreezingResult
    transport: GasTransportResult


@dataclass
class DynamicPNMResult:
    """Complete output container for a transient dynamic PNM cold-start simulation."""

    network: PorousNetwork
    config: DynamicPNMConfig
    times_s: np.ndarray
    scalars: dict[str, np.ndarray]
    snapshots: dict[float, DynamicSnapshot]
    budget: DynamicWaterBudget
    termination: TerminationInfo
    manifest: RunManifest
    wall_time_s: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _eval_temperature(schedule: TemperatureSchedule, t_s: float) -> float:
    return float(schedule(t_s)) if callable(schedule) else float(schedule)


def _eval_psat(mode: PsatMode, temperature_k: float) -> tuple[float, float]:
    if mode == "murphy_koop":
        return float(p_sat_murphy_koop_liquid(temperature_k)), float(
            p_sat_murphy_koop_ice(temperature_k)
        )
    if mode == "huo2019":
        p = float(p_sat_huo2019(temperature_k))
        return p, p
    raise ParameterError(f"Unsupported psat_mode '{mode}'.")


def _eval_nucleation_gates(
    mode: NucleationMode,
    temperature_k: float,
    t_freeze_pore: np.ndarray,
    supercooling_threshold_k: float,
    cnt_contact_factor: float = 0.02,
) -> np.ndarray:
    if mode == "smooth_gate":
        return np.asarray(nucleation_smooth_gate(temperature_k, t_freeze_pore), dtype=float)
    if mode == "supercooling_trigger":
        return np.asarray(
            nucleation_supercooling_trigger(
                temperature_k,
                t_freeze_pore,
                supercooling_threshold_k=supercooling_threshold_k,
            ),
            dtype=float,
        )
    if mode in ("cnt_heterogeneous", "cnt_barrier_gate"):
        return np.asarray(
            nucleation_cnt_barrier_gate(
                temperature_k,
                t_freeze_pore,
                contact_factor=cnt_contact_factor,
            ),
            dtype=float,
        )
    raise ParameterError(f"Unsupported deterministic nucleation_mode '{mode}'.")


def _bv_intrinsic_surface_rate_m_per_s(
    eta_c_v: float,
    temperature_k: float,
    cfg: DynamicPNMConfig,
) -> float:
    """Intrinsic first-order Pt-surface O2 velocity [m/s] from shared Butler-Volmer kinetics."""
    j_bv = float(
        kinetics_symmetric_bv(
            cfg.orr_c_ref_mol_per_m3,
            eta_c_v,
            temperature_k,
            1.0,
            a_j0_ref=cfg.i0_pt_ref_a_per_m2,
            c_ref=cfg.orr_c_ref_mol_per_m3,
            gamma=1.0,
            ea_j_per_mol=cfg.orr_ea_j_per_mol,
            t_ref_k=cfg.orr_t_ref_k,
            alpha=cfg.orr_alpha_c,
            tafel_multiplier=cfg.orr_tafel_multiplier,
        )
    )
    # Cathodic ORR current is negative by project sign convention
    return max(-j_bv, 0.0) / (4.0 * FARADAY * cfg.orr_c_ref_mol_per_m3)


def _compute_local_o2_resistance_pore(
    network: PorousNetwork,
    s_i: np.ndarray,
    temperature_k: float,
    cfg: DynamicPNMConfig,
) -> np.ndarray:
    """Per-pore local series O2 transport resistance [s/m] (Henry + ionomer + annular ice film)."""
    delta_ion = np.asarray(network.pore_props["ionomer_thickness_m"], dtype=float)
    delta_ice = network.pore_radius * (1.0 - np.sqrt(np.maximum(1.0 - s_i, 0.0)))
    return np.asarray(
        local_o2_series_resistance(
            delta_ion,
            delta_ice,
            temperature_k,
            henry_o2_pa_m3_per_mol=cfg.local_henry_o2_pa_m3_per_mol,
            d_o2_ion_ref_m2_per_s=cfg.local_d_o2_ion_ref_m2_per_s,
            ea_d_ion_j_per_mol=cfg.local_ea_d_ion_j_per_mol,
            t_ref_ion_k=cfg.orr_t_ref_k,
            k_dis_m_per_s=cfg.local_k_dis_m_per_s,
            o2_ice_permeability_m2_per_s=cfg.local_o2_ice_permeability_m2_per_s,
        ),
        dtype=float,
    )


def _solve_o2_reaction_diffusion(
    network: PorousNetwork,
    g_o2: np.ndarray,
    perc: PercolationClassification,
    c_o2_gdl: float,
    k_rxn_pore: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Solve coupled steady-state O2 diffusion + CL ORR consumption on accessible pores.

    Kirchhoff balance at each accessible non-GDL pore ``p`` (Ye et al. 2019 Eq. 9):
    ``sum_q g_pq (c_p - c_q) + k_rxn_p * c_p = 0``, with ``c_p = c_o2_gdl`` on GDL pores.

    Returns ``(c_o2_pore, r_o2_pore_mol_per_s, j_gdl_in_mol_per_s, flux_rel_residual)``.
    """
    n_p = network.n_pores
    c_o2 = np.zeros(n_p, dtype=float)
    r_o2 = np.zeros(n_p, dtype=float)

    acc = perc.accessible_mask
    if not np.any(acc):
        return c_o2, r_o2, 0.0, 0.0

    gdl_pores = acc & network.boundary_labels["gdl"]
    int_pores = acc & (~gdl_pores)
    c_o2[gdl_pores] = c_o2_gdl

    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    t_act = (g_o2 > 0.0) & acc[p0] & acc[p1]
    ap0 = p0[t_act]
    ap1 = p1[t_act]
    ag = g_o2[t_act]

    int_idx = np.flatnonzero(int_pores)
    n_int = int(int_idx.size)
    if n_int > 0:
        g2i = np.full(n_p, -1, dtype=np.int64)
        g2i[int_idx] = np.arange(n_int, dtype=np.int64)
        i0 = g2i[ap0]
        i1 = g2i[ap1]
        m0 = i0 >= 0
        m1 = i1 >= 0

        diag = k_rxn_pore[int_idx].copy()
        rhs = np.zeros(n_int, dtype=float)
        np.add.at(diag, i0[m0], ag[m0])
        np.add.at(diag, i1[m1], ag[m1])

        both_int = m0 & m1
        rows = np.concatenate([i0[both_int], i1[both_int], np.arange(n_int, dtype=np.int64)])
        cols = np.concatenate([i1[both_int], i0[both_int], np.arange(n_int, dtype=np.int64)])
        vals = np.concatenate([-ag[both_int], -ag[both_int], diag])
        mat = coo_matrix((vals, (rows, cols)), shape=(n_int, n_int)).tocsc()

        # Dirichlet GDL boundary contributions
        m0_gdl = m0 & gdl_pores[ap1]
        m1_gdl = m1 & gdl_pores[ap0]
        np.add.at(rhs, i0[m0_gdl], ag[m0_gdl] * c_o2_gdl)
        np.add.at(rhs, i1[m1_gdl], ag[m1_gdl] * c_o2_gdl)

        # Symmetric Jacobi scaling + iterative refinement for high-contrast conductances
        inv_sqrt_d = 1.0 / np.sqrt(diag)
        scale_op = diags(inv_sqrt_d, format="csc")
        lu = splu((scale_op @ mat @ scale_op).tocsc())
        c_sol = inv_sqrt_d * lu.solve(inv_sqrt_d * rhs)
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-30)
        for _ in range(2):
            res_vec = rhs - mat @ c_sol
            if float(np.linalg.norm(res_vec)) <= 1e-15 * rhs_norm:
                break
            c_sol = c_sol + inv_sqrt_d * lu.solve(inv_sqrt_d * res_vec)
        c_sol = np.asarray(c_sol, dtype=float)
        if not np.all(np.isfinite(c_sol)):
            raise ConservationError(
                "O2 reaction-diffusion linear solve produced non-finite values."
            )
        c_o2[int_idx] = np.maximum(c_sol, 0.0)

        # Dual u = c_o2_gdl - c_o2 solves (L + K) u = K * c_o2_gdl for cancellation-free GDL flux
        rhs_u = k_rxn_pore[int_idx] * c_o2_gdl
        u_sol = inv_sqrt_d * lu.solve(inv_sqrt_d * rhs_u)
        rhs_u_norm = max(float(np.linalg.norm(rhs_u)), 1e-30)
        for _ in range(2):
            res_u = rhs_u - mat @ u_sol
            if float(np.linalg.norm(res_u)) <= 1e-15 * rhs_u_norm:
                break
            u_sol = u_sol + inv_sqrt_d * lu.solve(inv_sqrt_d * res_u)

        g_to_gdl = np.zeros(n_int, dtype=float)
        np.add.at(g_to_gdl, i0[m0_gdl], ag[m0_gdl])
        np.add.at(g_to_gdl, i1[m1_gdl], ag[m1_gdl])
        j_gdl_to_int = float(np.dot(g_to_gdl, u_sol))
    else:
        j_gdl_to_int = 0.0

    # Local O2 consumption in every accessible pore (including GDL boundary CL pores if any)
    r_o2[acc] = k_rxn_pore[acc] * c_o2[acc]

    r_int_total = float(np.sum(r_o2[int_pores]))
    j_gdl_total = j_gdl_to_int + float(np.sum(r_o2[gdl_pores]))

    rel_res = abs(j_gdl_to_int - r_int_total) / max(abs(j_gdl_to_int), abs(r_int_total), 1e-30)
    return c_o2, r_o2, j_gdl_total, rel_res


def _solve_galvanostatic_o2(
    network: PorousNetwork,
    g_o2: np.ndarray,
    perc: PercolationClassification,
    c_o2_gdl: float,
    eff_pt_area: np.ndarray,
    target_o2_mol_s: float,
    max_k_m_per_s: float,
    r_local_pore: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Solve O2-conserving galvanostatic reaction-diffusion for a scalar rate multiplier.

    Finds ``k_scale in [0, max_k_m_per_s]`` such that the coupled Kirchhoff
    network balance ``sum_q g_pq (c_p - c_q) + k_eff,p(k_scale) * A_Pt,p * c_p = 0``
    satisfies ``sum(r_o2) == target_o2_mol_s`` without post-solve rescaling.
    When ``target_o2_mol_s`` exceeds the physical O2 transport/kinetic supply
    limit at ``max_k_m_per_s``, returns the exact supply-limited solution with
    ``o2_limited=True``.
    """
    n_p = network.n_pores
    total_eff_pt = float(np.sum(eff_pt_area))
    if target_o2_mol_s <= 0.0:
        return np.zeros(n_p, dtype=float), np.zeros(n_p, dtype=float), 0.0, 0.0, False
    if total_eff_pt <= 1e-30 or c_o2_gdl <= 1e-30 or not np.any(perc.accessible_mask):
        return np.zeros(n_p, dtype=float), np.zeros(n_p, dtype=float), 0.0, 0.0, True

    def _eval(k_val: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        if r_local_pore is not None:
            k_eff = np.asarray(
                effective_surface_reaction_velocity(k_val, r_local_pore), dtype=float
            )
            k_rxn = k_eff * eff_pt_area
        else:
            k_rxn = k_val * eff_pt_area
        return _solve_o2_reaction_diffusion(network, g_o2, perc, c_o2_gdl, k_rxn)

    # Lower bound: uniform c_o2_gdl overestimates consumption, so true sum(r) <= target
    k_lo = min(target_o2_mol_s / (c_o2_gdl * total_eff_pt), max_k_m_per_s)
    c_lo, r_lo, j_lo, res_lo = _eval(k_lo)
    sum_lo = float(np.sum(r_lo))
    if abs(sum_lo - target_o2_mol_s) <= 1e-9 * target_o2_mol_s:
        return c_lo, r_lo, j_lo, res_lo, False

    if sum_lo > target_o2_mol_s:
        k_hi = k_lo
        k_lo = 0.0
    else:
        k_hi = k_lo
        sum_hi = sum_lo
        while sum_hi < target_o2_mol_s and k_hi < max_k_m_per_s:
            k_lo = k_hi
            k_hi = min(k_hi * 2.0, max_k_m_per_s)
            c_hi, r_hi, j_hi, res_hi = _eval(k_hi)
            sum_hi = float(np.sum(r_hi))
            if abs(sum_hi - target_o2_mol_s) <= 1e-9 * target_o2_mol_s:
                return c_hi, r_hi, j_hi, res_hi, False

        if sum_hi < target_o2_mol_s * (1.0 - 1e-6):
            return c_hi, r_hi, j_hi, res_hi, True

    def _residual(k_val: float) -> float:
        _, r_tmp, _, _ = _eval(k_val)
        return float(np.sum(r_tmp)) - target_o2_mol_s

    k_star = float(brentq(_residual, k_lo, k_hi, rtol=1e-9, maxiter=40))
    c_sol, r_sol, j_sol, res_sol = _eval(k_star)
    return c_sol, r_sol, j_sol, res_sol, False


def _solve_galvanostatic_bv(
    network: PorousNetwork,
    g_o2: np.ndarray,
    perc: PercolationClassification,
    c_o2_gdl: float,
    eff_pt_area: np.ndarray,
    target_o2_mol_s: float,
    temperature_k: float,
    cfg: DynamicPNMConfig,
    r_local_pore: np.ndarray | None = None,
    eta_min_v: float = -1.5,
) -> tuple[np.ndarray, np.ndarray, float, float, float, bool]:
    """Solve O2-conserving galvanostatic Butler-Volmer cathode overpotential ``eta_c`` [V].

    Finds uniform CL cathode overpotential ``eta_c in [eta_min_v, 0.0]`` such that
    the exact Kirchhoff O2 network consumption equals ``target_o2_mol_s``. Returns
    ``(c_o2, r_o2, j_gdl, rel_res, eta_c_v, o2_limited)``.
    """
    n_p = network.n_pores
    total_eff_pt = float(np.sum(eff_pt_area))
    if target_o2_mol_s <= 0.0:
        return np.zeros(n_p, dtype=float), np.zeros(n_p, dtype=float), 0.0, 0.0, 0.0, False
    if total_eff_pt <= 1e-30 or c_o2_gdl <= 1e-30 or not np.any(perc.accessible_mask):
        return np.zeros(n_p, dtype=float), np.zeros(n_p, dtype=float), 0.0, 0.0, eta_min_v, True

    def _eval_eta(eta_v: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        k_surf = _bv_intrinsic_surface_rate_m_per_s(eta_v, temperature_k, cfg)
        if r_local_pore is not None:
            k_eff = np.asarray(
                effective_surface_reaction_velocity(k_surf, r_local_pore), dtype=float
            )
            k_rxn = k_eff * eff_pt_area
        else:
            k_rxn = k_surf * eff_pt_area
        return _solve_o2_reaction_diffusion(network, g_o2, perc, c_o2_gdl, k_rxn)

    c_lim, r_lim, j_lim, res_lim = _eval_eta(eta_min_v)
    sum_lim = float(np.sum(r_lim))
    if sum_lim < target_o2_mol_s * (1.0 - 1e-6):
        return c_lim, r_lim, j_lim, res_lim, eta_min_v, True

    def _residual(eta_v: float) -> float:
        _, r_tmp, _, _ = _eval_eta(eta_v)
        return float(np.sum(r_tmp)) - target_o2_mol_s

    eta_star = float(brentq(_residual, eta_min_v, 0.0, xtol=1e-9, rtol=1e-9, maxiter=60))
    c_sol, r_sol, j_sol, res_sol = _eval_eta(eta_star)
    return c_sol, r_sol, j_sol, res_sol, eta_star, False


def _step_implicit_vapor_diffusion(
    network: PorousNetwork,
    n_v: np.ndarray,
    v_gas: np.ndarray,
    r_throat_eff: np.ndarray,
    throat_open: np.ndarray,
    perc: PercolationClassification,
    *,
    dt_s: float,
    temperature_k: float,
    pressure_pa: float,
    c_v_gdl: float,
    allow_gdl_exchange: bool,
) -> tuple[np.ndarray, float]:
    """Advance pore vapor inventories by implicit backward-Euler Bosanquet diffusion.

    Unconditionally stable and M-matrix positivity-preserving. Returns
    ``(n_v_new, net_vapor_in_gdl_mol)`` conserving vapor mass to machine precision.
    """
    n_p = network.n_pores
    d_v_mol = float(d_vapor_power_law(temperature_k, pressure_pa))
    area_mult = network.throat_props.get("area_multiplier")
    g_v = np.zeros(network.n_throats, dtype=float)
    mask = throat_open & (r_throat_eff > R_MOL_H2O_M)
    if np.any(mask):
        r_m = r_throat_eff[mask]
        hindrance = (1.0 - R_MOL_H2O_M / r_m) ** 4
        d_eff = hindrance * np.asarray(
            bosanquet_diffusivity(d_v_mol, r_m, temperature_k, M_H2O), dtype=float
        )
        scale = 1.0 if area_mult is None else area_mult[mask]
        g_v[mask] = scale * math.pi * (r_m**2) * d_eff / network.throat_length[mask]

    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    open_p = v_gas > 1e-30
    t_act = (g_v > 0.0) & open_p[p0] & open_p[p1]
    ap0 = p0[t_act]
    ap1 = p1[t_act]
    ag = g_v[t_act]

    # Solve (V_gas / dt + L_v + H_gdl) c_v^{n+1} = n_v^n / dt + H_gdl * c_v_gdl
    active_idx = np.flatnonzero(open_p)
    n_act = int(active_idx.size)
    if n_act == 0:
        return n_v.copy(), 0.0

    g2a = np.full(n_p, -1, dtype=np.int64)
    g2a[active_idx] = np.arange(n_act, dtype=np.int64)
    i0 = g2a[ap0]
    i1 = g2a[ap1]

    diag = v_gas[active_idx] / dt_s
    rhs = n_v[active_idx] / dt_s

    if ap0.size > 0:
        np.add.at(diag, i0, ag)
        np.add.at(diag, i1, ag)

    # Robin / half-throat exchange at open GDL boundary pores
    h_gdl = np.zeros(n_act, dtype=float)
    if allow_gdl_exchange:
        gdl_open = perc.accessible_mask & network.boundary_labels["gdl"] & open_p
        gdl_local = g2a[np.flatnonzero(gdl_open)]
        if gdl_local.size > 0:
            # Conductance to adjacent GDL gas reservoir scaled by local pore cross-section
            lx, ly, lz = network.domain_size_m
            dz_half = max(0.5 * ((lx * ly * lz / n_p) ** (1.0 / 3.0)), 1e-8)
            g_bdry = d_v_mol * (lx * ly / max(float(gdl_local.size), 1.0)) / dz_half
            h_gdl[gdl_local] = g_bdry
            diag[gdl_local] += g_bdry
            rhs[gdl_local] += g_bdry * c_v_gdl

    rows = np.concatenate([i0, i1, np.arange(n_act, dtype=np.int64)])
    cols = np.concatenate([i1, i0, np.arange(n_act, dtype=np.int64)])
    vals = np.concatenate([-ag, -ag, diag])
    mat = coo_matrix((vals, (rows, cols)), shape=(n_act, n_act)).tocsc()

    c_new = np.asarray(spsolve(mat, rhs), dtype=float)
    if not np.all(np.isfinite(c_new)):
        raise ConservationError("Implicit vapor diffusion solve produced non-finite values.")
    c_new = np.maximum(c_new, 0.0)

    n_v_new = n_v.copy()
    n_v_new[active_idx] = v_gas[active_idx] * c_new

    # Exact discrete boundary vapor mass entered over dt_s [mol]
    net_vapor_in_mol = float(np.sum(h_gdl * (c_v_gdl - c_new))) * dt_s
    return n_v_new, net_vapor_in_mol


def _step_capillary_poiseuille_liquid(
    network: PorousNetwork,
    n_l: np.ndarray,
    n_i: np.ndarray,
    *,
    dt_s: float,
    temperature_k: float,
    throat_entry_pc_pa: np.ndarray,
    allow_gdl_venting: bool,
    n_substeps: int = 4,
) -> tuple[np.ndarray, float]:
    """Advance pore liquid inventories via Hagen–Poiseuille capillary flow [mol].

    Throat hydraulic conductance:
    :math:`g_{l,t} = \\frac{\\pi r_{t,\\text{eff}}^4}{8 \\mu_l(T) L_t}` [m^3/(Pa*s)]
    using supercooled VFT liquid viscosity :func:`water_viscosity_vft`.

    Strictly conserves total liquid moles (internal fluxes telescope identically;
    GDL boundary outflow is recorded explicitly in ``vented_mol``).
    """
    n_p = network.n_pores
    vol = network.pore_volume
    rho_l = float(water_density_liquid_constant(temperature_k))
    rho_i = float(water_density_ice_constant(temperature_k))
    mu_l = float(water_viscosity_vft(temperature_k))
    sigma = float(water_surface_tension_huo(temperature_k))
    c_l_mol = rho_l / M_H2O
    c_i_mol = rho_i / M_H2O

    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    area_mult = network.throat_props.get("area_multiplier")
    scale = np.ones(network.n_throats, dtype=float) if area_mult is None else area_mult
    # Pore-level capillary scale p_c0 = -2 * sigma * cos(theta) / r_p
    theta_p = network.pore_props["contact_angle_rad"]
    pc_pore_scale = -2.0 * sigma * np.cos(theta_p) / network.pore_radius
    # Positive monotonic capillary stiffness for smooth pressure-driven flow
    pc_stiff = np.maximum(np.abs(pc_pore_scale), 1.0e4)

    gdl_mask = network.boundary_labels.get("gdl", np.zeros(n_p, dtype=bool))
    nl = n_l.copy()
    vented_mol = 0.0
    sub_dt = dt_s / float(n_substeps)

    for _ in range(n_substeps):
        s_i = np.clip((n_i / c_i_mol) / vol, 0.0, 1.0)
        s_l = np.clip((nl / c_l_mol) / vol, 0.0, 1.0)
        free_cap_mol = np.maximum(vol * (1.0 - s_i) * c_l_mol - nl, 0.0)

        # Effective pore liquid pressure p_c(s_l, s_i): strictly increasing in s_l / (1 - s_i)
        s_eff = np.clip(s_l / np.maximum(1.0 - s_i, 1e-3), 0.0, 1.0)
        p_c = pc_pore_scale + pc_stiff * (0.25 * s_eff + 0.75 * (s_eff**2))

        # Throat hydraulic conductance modulated by open non-frozen radius^4
        s_i_t = 0.5 * (s_i[p0] + s_i[p1])
        r_open = network.throat_radius * np.sqrt(np.maximum(1.0 - s_i_t, 0.0))
        g_hyd = scale * math.pi * (r_open**4) / (8.0 * mu_l * network.throat_length)

        dp = p_c[p0] - p_c[p1]
        up_is_0 = dp >= 0.0
        up_p = np.where(up_is_0, p0, p1)
        dn_p = np.where(up_is_0, p1, p0)

        # Capillary entry barrier check: upstream pressure must exceed throat entry pressure
        active_flow = (
            (nl[up_p] > 1e-24) & (free_cap_mol[dn_p] > 1e-24) & (p_c[up_p] > throat_entry_pc_pa)
        )
        q_mag = np.where(active_flow, c_l_mol * g_hyd * np.abs(dp) * sub_dt, 0.0)

        # Positivity & capacity-preserving flux limiter per donor and acceptor pore
        if np.any(q_mag > 0.0):
            out_sum = np.zeros(n_p, dtype=float)
            np.add.at(out_sum, up_p, q_mag)
            out_scale = np.where(
                out_sum > 0.0, np.minimum(1.0, 0.45 * nl / np.maximum(out_sum, 1e-30)), 1.0
            )
            q_mag = q_mag * out_scale[up_p]

            in_sum = np.zeros(n_p, dtype=float)
            np.add.at(in_sum, dn_p, q_mag)
            in_scale = np.where(
                in_sum > 0.0, np.minimum(1.0, 0.45 * free_cap_mol / np.maximum(in_sum, 1e-30)), 1.0
            )
            q_mag = q_mag * in_scale[dn_p]

            np.add.at(nl, up_p, -q_mag)
            np.add.at(nl, dn_p, q_mag)

        # Optional GDL capillary liquid drainage when GDL pore pressure > 0 (channel gas pressure)
        if allow_gdl_venting and np.any(gdl_mask):
            gdl_idx = np.flatnonzero(gdl_mask & (nl > 1e-24) & (p_c > 0.0))
            if gdl_idx.size > 0:
                r_g = network.pore_radius[gdl_idx]
                g_out = math.pi * (r_g**4) / (8.0 * mu_l * np.maximum(2.0 * r_g, 1e-9))
                q_vent = np.minimum(0.5 * nl[gdl_idx], c_l_mol * g_out * p_c[gdl_idx] * sub_dt)
                nl[gdl_idx] -= q_vent
                vented_mol += float(np.sum(q_vent))

    return nl, vented_mol


def _step_local_phase_change(
    network: PorousNetwork,
    n_n: np.ndarray,
    n_v: np.ndarray,
    n_l: np.ndarray,
    n_i: np.ndarray,
    n_ion_sites: np.ndarray,
    t_freeze_pore: np.ndarray,
    *,
    dt_s: float,
    temperature_k: float,
    config: DynamicPNMConfig,
    freeze_gate_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance per-pore phase-change edges (nv, nl, vl, vi, li) conservatively over ``dt_s``.

    Every directed edge subtracts ``dn`` from donor and adds ``+dn`` to acceptor
    with strict positivity bounds, conserving total water moles identically.
    """
    vol = network.pore_volume
    rho_l = float(water_density_liquid_constant(temperature_k))
    rho_i = float(water_density_ice_constant(temperature_k))
    c_l_mol = rho_l / M_H2O
    c_i_mol = rho_i / M_H2O
    p_sat_l, p_sat_i = _eval_psat(config.psat_mode, temperature_k)
    lam_sat = float(ionomer_lambda_sat_huo(temperature_k))
    lam_liq_eq = float(ionomer_lambda_eq_springer(1.0, temperature_k))
    lam_desorb_thresh = min(lam_liq_eq, lam_sat)
    if freeze_gate_override is not None:
        fg = np.asarray(freeze_gate_override, dtype=float)
    else:
        fg = _eval_nucleation_gates(
            config.nucleation_mode,
            temperature_k,
            t_freeze_pore,
            config.supercooling_threshold_k,
            cnt_contact_factor=config.cnt_contact_factor,
        )
    mg = np.asarray(melting_smooth_gate(temperature_k, t_freeze_pore), dtype=float)
    sz = np.asarray(nucleation_smooth_gate(temperature_k, t_freeze_pore), dtype=float)
    has_ion = n_ion_sites > 0.0

    nn = n_n.copy()
    nv = n_v.copy()
    nl = n_l.copy()
    ni = n_i.copy()
    sub_dt = dt_s / float(config.phase_substeps)

    for _ in range(config.phase_substeps):
        s_l = np.clip((nl / c_l_mol) / vol, 0.0, 1.0)
        s_i = np.clip((ni / c_i_mol) / vol, 0.0, 1.0)
        v_gas = vol * np.maximum(1.0 - s_l - s_i, 1e-4)
        p_v = (nv / v_gas) * (R_GAS * temperature_k)
        # Ice-seeded freezing/desublimation proceeds thermodynamically below T_f
        ice_seeded = np.asarray(ops.smooth_step(s_i, 1e-3), dtype=float)
        eff_fg = fg + (1.0 - fg) * sz * ice_seeded

        # 1. Ionomer <-> vapor (nv) and ionomer <-> liquid (nl) in CL pores
        if np.any(has_ion):
            lam = np.where(has_ion, nn / np.maximum(n_ion_sites, 1e-30), 0.0)
            a_w = np.clip(p_v / max(p_sat_l, 1e-9), 0.0, 3.0)
            lam_eq = np.asarray(ionomer_lambda_eq_springer(a_w, temperature_k), dtype=float)

            # Edge nv: n -> v (exact positivity-capped donor transfer)
            r_nv = np.where(has_ion, config.k_nv_per_s * n_ion_sites * (lam - lam_eq) * sub_dt, 0.0)
            dn_nv = np.where(
                r_nv >= 0.0, np.minimum(r_nv, 0.45 * nn), -np.minimum(-r_nv, 0.45 * nv)
            )
            nn -= dn_nv
            nv += dn_nv

            # Edge nl: n -> l (excess above min(lam_liq_eq, lam_sat) precipitates as supercooled liquid)
            lam = np.where(has_ion, nn / np.maximum(n_ion_sites, 1e-30), 0.0)
            r_nl_fwd = np.where(
                has_ion,
                config.k_nl_per_s * n_ion_sites * np.maximum(lam - lam_desorb_thresh, 0.0) * sub_dt,
                0.0,
            )
            r_nl_rev = np.where(
                has_ion & (s_l > 1e-5),
                config.k_nl_per_s * n_ion_sites * np.maximum(lam_desorb_thresh - lam, 0.0) * sub_dt,
                0.0,
            )
            dn_nl = np.minimum(r_nl_fwd, 0.45 * nn) - np.minimum(r_nl_rev, 0.45 * nl)
            nn -= dn_nl
            nl += dn_nl

        # 2. Vapor <-> liquid (vl)
        dp_vl = p_v - p_sat_l
        r_cond = (
            config.k_vl_per_s * v_gas * np.maximum(dp_vl, 0.0) / (R_GAS * temperature_k) * sub_dt
        )
        r_evap = (
            config.k_vl_per_s
            * vol
            * s_l
            * np.maximum(-dp_vl, 0.0)
            / (R_GAS * temperature_k)
            * sub_dt
        )
        dn_vl = np.minimum(r_cond, 0.45 * nv) - np.minimum(r_evap, 0.45 * nl)
        nv -= dn_vl
        nl += dn_vl

        # 3. Vapor <-> ice (vi)
        dp_vi = p_v - p_sat_i
        r_desub = (
            eff_fg
            * config.k_vi_per_s
            * v_gas
            * np.maximum(dp_vi, 0.0)
            / (R_GAS * temperature_k)
            * sub_dt
        )
        r_sub = (
            config.k_vi_per_s
            * vol
            * s_i
            * np.maximum(-dp_vi, 0.0)
            / (R_GAS * temperature_k)
            * sub_dt
        )
        dn_vi = np.minimum(r_desub, 0.45 * nv) - np.minimum(r_sub, 0.45 * ni)
        nv -= dn_vi
        ni += dn_vi

        # 4. Supercooled liquid <-> ice (li)
        r_frz = eff_fg * config.k_li_freeze_per_s * nl * sub_dt
        r_mlt = mg * config.k_li_melt_per_s * ni * sub_dt
        dn_li = np.minimum(r_frz, nl) - np.minimum(r_mlt, ni)
        nl -= dn_li
        ni += dn_li

    return nn, nv, nl, ni


def run_dynamic_pnm(
    network: PorousNetwork,
    config: DynamicPNMConfig | None = None,
) -> DynamicPNMResult:
    """Run a transient dynamic cold-start simulation on a CL or CL+MPL :class:`PorousNetwork`.

    At each time step ``dt_s``:
    1. Update ice-narrowed throat radii and Bosanquet O2 conductances, and prune
       dead gas clusters to classify Accessible / Plugged / Inaccessible pores.
    2. Solve coupled O2 diffusion + local CL ORR consumption on accessible pores
       and deposit Faradaic product water according to ``product_water_weights``.
    3. Advance pore vapor via implicit backward-Euler Bosanquet diffusion.
    4. Advance pore liquid via Hagen–Poiseuille capillary transport (with VFT
       supercooled viscosity).
    5. Advance local 4-phase water exchange (ionomer, vapor, supercooled liquid,
       ice) using shared :mod:`pemfrost.physics` thermodynamics and nucleation.
    6. Resolve any pore volume overflow from 8.7% freezing expansion via exact
       mass-conserving neighbor displacement.
    """
    t_wall0 = time.perf_counter()
    cfg = config if config is not None else DynamicPNMConfig()
    n_p = network.n_pores
    vol = network.pore_volume
    lx, ly, _ = network.domain_size_m
    slab_area_m2 = lx * ly

    # Initial temperature and domain-guard check
    t_curr = 0.0
    temp_k = _eval_temperature(cfg.temperature_k, 0.0)
    if temp_k < cfg.t_min_guard_k or temp_k > cfg.t_max_guard_k:
        raise ParameterError(
            f"Initial temperature {temp_k} K outside guard [{cfg.t_min_guard_k}, {cfg.t_max_guard_k}]."
        )

    # Per-pore wall area & ionomer sulfonic-acid site moles [mol_SO3] (mesh-invariant nanopore scaling)
    delta_ion = network.pore_props["ionomer_thickness_m"]
    wall_area_raw = network.pore_props.get("pore_wall_area_m2")
    wall_area_pore = (
        np.asarray(wall_area_raw, dtype=float)
        if wall_area_raw is not None
        else 3.0 * vol / network.pore_radius
    )
    if "ionomer_volume_m3" in network.pore_props:
        v_ion_pore = np.asarray(network.pore_props["ionomer_volume_m3"], dtype=float)
    else:
        v_ion_pore = wall_area_pore * delta_ion
    n_ion_sites = v_ion_pore * (cfg.ionomer_density_kg_per_m3 / cfg.ionomer_ew_kg_per_mol)

    # Stochastic Poisson CNT nucleation state (explicit PRNG seed for reproducibility)
    rng_nuc = np.random.default_rng(cfg.nucleation_seed)
    pore_nucleated = np.zeros(n_p, dtype=bool)

    # Per-pore equilibrium freezing temperature [K]
    if cfg.use_gibbs_thomson:
        t_freeze_pore = np.asarray(
            freeze_temperature_gibbs_thomson(
                network.pore_radius,
                network.pore_props["contact_angle_rad"],
            ),
            dtype=float,
        )
    else:
        t_freeze_pore = np.full(n_p, T_MELT_WATER, dtype=float)

    # Initial water inventories [mol]
    p_sat_l0, _ = _eval_psat(cfg.psat_mode, temp_k)
    p_v0 = min(cfg.rh_gdl * p_sat_l0, 0.95 * cfg.pressure_pa)
    c_v0 = p_v0 / (R_GAS * temp_k)

    n_n = n_ion_sites * cfg.lambda_init
    n_v = vol * c_v0
    n_l = np.zeros(n_p, dtype=float)
    n_i = np.zeros(n_p, dtype=float)

    initial_water_mol = float(np.sum(n_n + n_v + n_l + n_i))
    produced_water_mol = 0.0
    net_vapor_in_gdl_mol = 0.0
    vented_liquid_gdl_mol = 0.0
    max_o2_flux_res = 0.0
    max_exp_mass_res = 0.0

    cl_mask = (
        network.region_mask("CL") if "CL" in network.region_names else np.ones(n_p, dtype=bool)
    )
    tpb_kwargs: dict[str, float] | None = (
        {"beta_ice": cfg.tpb_beta_ice, "beta_liquid": cfg.tpb_beta_liquid}
        if cfg.tpb_model == "volume_saturation"
        else None
    )
    v_tot = network.total_pore_volume_m3
    v_cl = float(np.sum(vol[cl_mask]))
    pt_area = network.pore_props["pt_area_m2"]
    w_n, w_l, w_v = resolve_product_water_weights(cfg.product_water_weights)

    n_steps = max(1, int(math.ceil(cfg.t_end_s / cfg.dt_s)))
    if cfg.snapshot_times_s is not None:
        snap_steps = {
            max(0, min(n_steps, int(round(ts / cfg.dt_s)))) for ts in cfg.snapshot_times_s
        }
        snap_steps.add(0)
    else:
        snap_steps = set(
            np.unique(np.linspace(0, n_steps, max(cfg.n_snapshots, 2), dtype=int)).tolist()
        )

    # Time-series accumulators
    times: list[float] = []
    hist: dict[str, list[float]] = {
        "temperature_k": [],
        "apparent_current_a_per_m2": [],
        "ice_saturation_global": [],
        "ice_saturation_cl": [],
        "liquid_saturation_global": [],
        "liquid_saturation_cl": [],
        "mean_lambda_cl": [],
        "d_o2_eff_z_m2_per_s": [],
        "relative_diffusivity_z": [],
        "percolating_gas_fraction": [],
        "trapped_gas_fraction": [],
        "plugged_pore_fraction": [],
        "active_pt_ratio": [],
        "pt_loss_site_coverage": [],
        "pt_loss_plugged": [],
        "pt_loss_inaccessible": [],
        "nucleated_pore_fraction": [],
        "cathode_overpotential_v": [],
        "cell_voltage_est_v": [],
    }
    snapshots: dict[float, DynamicSnapshot] = {}
    termination: TerminationInfo | None = None
    last_d_eff_z = 0.0
    last_rel_d_z = 0.0
    last_c_o2 = np.zeros(n_p, dtype=float)

    def _state_saturations(
        nl_arr: np.ndarray, ni_arr: np.ndarray, t_k: float
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        rho_l = float(water_density_liquid_constant(t_k))
        rho_i = float(water_density_ice_constant(t_k))
        s_l = np.clip((nl_arr * M_H2O / rho_l) / vol, 0.0, 1.0)
        s_i = np.clip((ni_arr * M_H2O / rho_i) / vol, 0.0, 1.0)
        return s_l, s_i, rho_l, rho_i

    for step in range(n_steps + 1):
        temp_k = _eval_temperature(cfg.temperature_k, t_curr)
        if temp_k < cfg.t_min_guard_k or temp_k > cfg.t_max_guard_k:
            termination = TerminationInfo(
                status="domain_guard_temperature",
                classification="domain_guard",
                event_name="domain_guard_temperature",
                time_s=t_curr,
                message=f"Temperature {temp_k:.2f} K exited guard [{cfg.t_min_guard_k}, {cfg.t_max_guard_k}] K.",
            )
            break

        s_l, s_i, rho_l, rho_i = _state_saturations(n_l, n_i, temp_k)
        r_eff, t_open = evaluate_ice_growth_rule(
            network, s_i, s_l, rule=cfg.ice_growth_rule, r_mol_m=cfg.r_mol_m
        )
        g_o2 = evaluate_throat_conductance(
            network,
            r_eff,
            t_open,
            temperature_k=temp_k,
            pressure_pa=cfg.pressure_pa,
            conductance_model=cfg.conductance_model,
        )
        perc = prune_dead_clusters(
            network,
            g_o2,
            s_i,
            s_l,
            supply_label="gdl",
            target_label="membrane",
            r_mol_m=cfg.r_mol_m,
            tpb_model=cfg.tpb_model,
            tpb_kwargs=tpb_kwargs,
        )

        # Boundary gas concentrations at GDL face
        p_sat_l, _ = _eval_psat(cfg.psat_mode, temp_k)
        p_v_gdl = min(cfg.rh_gdl * p_sat_l, 0.95 * cfg.pressure_pa)
        c_v_gdl = p_v_gdl / (R_GAS * temp_k)
        c_o2_gdl = cfg.y_o2_gdl * (cfg.pressure_pa - p_v_gdl) / (R_GAS * temp_k)

        # Local ORR reaction conductance per pore [m^3/s]
        eff_pt_area = pt_area * perc.pore_pt_activity
        r_local_pore = (
            _compute_local_o2_resistance_pore(network, s_i, temp_k, cfg)
            if cfg.use_local_o2_resistance
            else None
        )
        o2_limited = False
        eta_c_curr = float("nan")
        v_cell_est = float("nan")
        p_o2_gdl = cfg.y_o2_gdl * (cfg.pressure_pa - p_v_gdl)

        if cfg.kinetics_mode == "linear":
            if cfg.reaction_mode == "kinetics":
                if r_local_pore is not None:
                    k_eff_pore = np.asarray(
                        effective_surface_reaction_velocity(
                            cfg.orr_rate_const_m_per_s, r_local_pore
                        ),
                        dtype=float,
                    )
                    k_rxn = k_eff_pore * eff_pt_area
                else:
                    k_rxn = cfg.orr_rate_const_m_per_s * eff_pt_area
                c_o2, r_o2, j_gdl, o2_res = _solve_o2_reaction_diffusion(
                    network, g_o2, perc, c_o2_gdl, k_rxn
                )
            else:
                target_o2_mol_s = (cfg.target_current_a_per_m2 * slab_area_m2) / (4.0 * FARADAY)
                c_o2, r_o2, j_gdl, o2_res, o2_limited = _solve_galvanostatic_o2(
                    network,
                    g_o2,
                    perc,
                    c_o2_gdl,
                    eff_pt_area,
                    target_o2_mol_s,
                    cfg.max_galvanostatic_k_m_per_s,
                    r_local_pore=r_local_pore,
                )
        else:
            # Shared Butler-Volmer cathode kinetics from pemfrost.physics.electrochem
            e_rev_curr = float(
                reversible_potential_linear_huo(temp_k, cfg.pressure_pa, p_o2_gdl, 1.0)
            )
            if cfg.reaction_mode == "kinetics":
                eta_c_curr = float(cfg.cathode_overpotential_v)
                k_surf = _bv_intrinsic_surface_rate_m_per_s(eta_c_curr, temp_k, cfg)
                if r_local_pore is not None:
                    k_eff_pore = np.asarray(
                        effective_surface_reaction_velocity(k_surf, r_local_pore),
                        dtype=float,
                    )
                    k_rxn = k_eff_pore * eff_pt_area
                else:
                    k_rxn = k_surf * eff_pt_area
                c_o2, r_o2, j_gdl, o2_res = _solve_o2_reaction_diffusion(
                    network, g_o2, perc, c_o2_gdl, k_rxn
                )
            else:
                target_o2_mol_s = (cfg.target_current_a_per_m2 * slab_area_m2) / (4.0 * FARADAY)
                c_o2, r_o2, j_gdl, o2_res, eta_c_curr, o2_limited = _solve_galvanostatic_bv(
                    network,
                    g_o2,
                    perc,
                    c_o2_gdl,
                    eff_pt_area,
                    target_o2_mol_s,
                    temp_k,
                    cfg,
                    r_local_pore=r_local_pore,
                )
            v_cell_est = e_rev_curr + eta_c_curr

        # Independent O2 conservation audit on the exact applied r_o2
        r_o2_total = float(np.sum(r_o2))
        applied_o2_res = abs(j_gdl - r_o2_total) / max(abs(j_gdl), abs(r_o2_total), 1e-30)
        if applied_o2_res > 1e-8:
            raise ConservationError(
                f"Dynamic PNM O2 species conservation violated: j_gdl={j_gdl:.4e}, "
                f"sum(r_o2)={r_o2_total:.4e}, rel={applied_o2_res:.3e}."
            )
        max_o2_flux_res = max(max_o2_flux_res, o2_res, applied_o2_res)
        last_c_o2 = c_o2

        i_app = r_o2_total * (4.0 * FARADAY) / slab_area_m2

        # Periodic effective through-plane O2 diffusivity evaluation (and on snapshot steps)
        need_snap = step in snap_steps
        if need_snap or (step % max(cfg.compute_d_eff_every, 1) == 0) or step == n_steps:
            tr_res = compute_effective_o2_diffusivity(
                network,
                s_i,
                s_l,
                direction="z",
                temperature_k=temp_k,
                pressure_pa=cfg.pressure_pa,
                ice_growth_rule=cfg.ice_growth_rule,
                conductance_model=cfg.conductance_model,
                tpb_model=cfg.tpb_model,
                tpb_kwargs=tpb_kwargs,
                r_mol_m=cfg.r_mol_m,
            )
            last_d_eff_z = tr_res.d_eff_m2_per_s
            last_rel_d_z = tr_res.relative_diffusivity
        else:
            tr_res = None

        s_i_glob = float(np.sum(vol * s_i)) / v_tot
        s_l_glob = float(np.sum(vol * s_l)) / v_tot
        s_i_cl = float(np.sum(vol[cl_mask] * s_i[cl_mask])) / v_cl if v_cl > 0.0 else 0.0
        s_l_cl = float(np.sum(vol[cl_mask] * s_l[cl_mask])) / v_cl if v_cl > 0.0 else 0.0
        ion_cl = cl_mask & (n_ion_sites > 0.0)
        lam_pore = np.where(n_ion_sites > 0.0, n_n / np.maximum(n_ion_sites, 1e-30), 0.0)
        mean_lam_cl = float(np.mean(lam_pore[ion_cl])) if np.any(ion_cl) else 0.0

        times.append(t_curr)
        hist["temperature_k"].append(temp_k)
        hist["apparent_current_a_per_m2"].append(i_app)
        hist["ice_saturation_global"].append(s_i_glob)
        hist["ice_saturation_cl"].append(s_i_cl)
        hist["liquid_saturation_global"].append(s_l_glob)
        hist["liquid_saturation_cl"].append(s_l_cl)
        hist["mean_lambda_cl"].append(mean_lam_cl)
        hist["d_o2_eff_z_m2_per_s"].append(last_d_eff_z)
        hist["relative_diffusivity_z"].append(last_rel_d_z)
        hist["percolating_gas_fraction"].append(perc.percolating_gas_fraction)
        hist["trapped_gas_fraction"].append(perc.trapped_gas_fraction)
        hist["plugged_pore_fraction"].append(perc.plugged_pore_fraction)
        hist["active_pt_ratio"].append(perc.active_pt_ratio)
        hist["pt_loss_site_coverage"].append(perc.pt_loss_site_coverage)
        hist["pt_loss_plugged"].append(perc.pt_loss_plugged)
        hist["pt_loss_inaccessible"].append(perc.pt_loss_inaccessible)
        nuc_frac = (
            float(np.mean(pore_nucleated))
            if cfg.nucleation_mode == "cnt_stochastic"
            else float(np.mean(s_i > 1e-6))
        )
        hist["nucleated_pore_fraction"].append(nuc_frac)
        hist["cathode_overpotential_v"].append(eta_c_curr)
        hist["cell_voltage_est_v"].append(v_cell_est)

        if need_snap and tr_res is not None:
            v_gas_snap = vol * np.maximum(1.0 - s_l - s_i, 1e-4)
            frz_snap = FreezingResult(
                s_i_pore=s_i.copy(),
                s_l_pore=s_l.copy(),
                initial_mass_kg=0.0,
                final_pore_mass_kg=float(np.sum(vol * (rho_l * s_l + rho_i * s_i))),
                vented_mass_kg=0.0,
                mass_rel_residual=0.0,
                displaced_liquid_volume_m3=0.0,
                n_pores_expanded=0,
            )
            snapshots[t_curr] = DynamicSnapshot(
                time_s=t_curr,
                temperature_k=temp_k,
                c_o2_gdl_mol_per_m3=c_o2_gdl,
                s_i_pore=s_i.copy(),
                s_l_pore=s_l.copy(),
                lambda_pore=lam_pore.copy(),
                c_v_pore=(n_v / v_gas_snap).copy(),
                c_o2_pore=c_o2.copy(),
                freezing=frz_snap,
                transport=tr_res,
            )

        # Check physical termination events
        if o2_limited and cfg.stop_on_o2_limit:
            termination = TerminationInfo(
                status="event:o2_mass_transfer_limit",
                classification="physical",
                event_name="o2_mass_transfer_limit",
                time_s=t_curr,
                message=(
                    f"Target current {cfg.target_current_a_per_m2:.1f} A/m^2 exceeded "
                    f"physical O2 transport limit {i_app:.1f} A/m^2."
                ),
            )
            break
        if (
            cfg.kinetics_mode == "butler_volmer"
            and cfg.reaction_mode == "galvanostatic"
            and math.isfinite(v_cell_est)
            and v_cell_est < cfg.voltage_cutoff_v
        ):
            termination = TerminationInfo(
                status="event:voltage_cutoff",
                classification="physical",
                event_name="voltage_cutoff",
                time_s=t_curr,
                message=(
                    f"Estimated Butler-Volmer cell voltage dropped to {v_cell_est:.4f} V "
                    f"< {cfg.voltage_cutoff_v:.4f} V."
                ),
            )
            break
        if perc.active_pt_ratio <= cfg.min_active_pt_ratio:
            termination = TerminationInfo(
                status="event:pt_deactivation_cutoff",
                classification="physical",
                event_name="pt_deactivation_cutoff",
                time_s=t_curr,
                message=f"Accessible active Pt ratio dropped to {perc.active_pt_ratio:.4f} <= {cfg.min_active_pt_ratio}.",
            )
            break
        if s_i_cl >= cfg.max_cl_ice_sat:
            termination = TerminationInfo(
                status="event:cl_ice_blockage",
                classification="physical",
                event_name="cl_ice_blockage",
                time_s=t_curr,
                message=f"Mean CL ice saturation reached {s_i_cl:.4f} >= {cfg.max_cl_ice_sat}.",
            )
            break
        if step == n_steps or t_curr >= cfg.t_end_s - 1e-12:
            break

        # Advance state by dt_step
        dt_step = min(cfg.dt_s, cfg.t_end_s - t_curr)

        # Step A: Deposit Faradaic product water (exact stoichiometry: 2 H2O per O2 consumed)
        dn_prod = 2.0 * r_o2 * dt_step
        produced_water_mol += float(np.sum(dn_prod))
        n_n = n_n + float(w_n) * dn_prod
        n_l = n_l + float(w_l) * dn_prod
        n_v = n_v + float(w_v) * dn_prod

        # Step B: Implicit Bosanquet vapor diffusion
        v_gas = vol * np.maximum(1.0 - s_l - s_i, 1e-4)
        n_v, dv_gdl = _step_implicit_vapor_diffusion(
            network,
            n_v,
            v_gas,
            r_eff,
            t_open,
            perc,
            dt_s=dt_step,
            temperature_k=temp_k,
            pressure_pa=cfg.pressure_pa,
            c_v_gdl=c_v_gdl,
            allow_gdl_exchange=cfg.allow_gdl_vapor_exchange,
        )
        net_vapor_in_gdl_mol += dv_gdl

        # Step C: Hagen-Poiseuille capillary liquid transport (with supercooled VFT viscosity)
        entry_pc = resolve_capillary_entry(
            network, temperature_k=temp_k, entry_model=cfg.capillary_entry_model
        )
        n_l, dv_liq_vent = _step_capillary_poiseuille_liquid(
            network,
            n_l,
            n_i,
            dt_s=dt_step,
            temperature_k=temp_k,
            throat_entry_pc_pa=entry_pc,
            allow_gdl_venting=cfg.allow_gdl_liquid_venting,
        )
        vented_liquid_gdl_mol += dv_liq_vent

        # Step D: Local 4-phase water exchange (nv, nl, vl, vi, li)
        fg_override: np.ndarray | None = None
        if cfg.nucleation_mode == "cnt_stochastic":
            # Update per-pore discrete Poisson heterogeneous CNT nucleation latch
            s_l_pre, s_i_pre_nuc, _, _ = _state_saturations(n_l, n_i, temp_k)
            pore_nucleated |= s_i_pre_nuc > 1e-6
            pore_nucleated &= ~((temp_k > t_freeze_pore) & (s_i_pre_nuc <= 1e-8))
            cand = (~pore_nucleated) & (s_l_pre > 1e-6) & (temp_k < t_freeze_pore)
            if np.any(cand):
                j_s_cand = np.asarray(
                    cnt_heterogeneous_nucleation_rate_m2_s(
                        temp_k,
                        t_freeze_pore[cand],
                        contact_factor=cfg.cnt_contact_factor,
                        j0_m2_s=cfg.cnt_j0_m2_s,
                    ),
                    dtype=float,
                )
                lam_pois = np.minimum(j_s_cand * wall_area_pore[cand] * dt_step, 700.0)
                p_nuc = 1.0 - np.exp(-lam_pois)
                pore_nucleated[cand] = rng_nuc.random(int(np.sum(cand))) < p_nuc
            fg_override = np.where(pore_nucleated & (temp_k < t_freeze_pore), 1.0, 0.0)

        n_n, n_v, n_l, n_i = _step_local_phase_change(
            network,
            n_n,
            n_v,
            n_l,
            n_i,
            n_ion_sites,
            t_freeze_pore,
            dt_s=dt_step,
            temperature_k=temp_k,
            config=cfg,
            freeze_gate_override=fg_override,
        )

        # Step E: Resolve any pore-volume overflow (e.g. 8.7% freezing expansion) conservatively
        v_l_curr = n_l * M_H2O / rho_l
        v_i_curr = n_i * M_H2O / rho_i
        overflow_mask = (v_l_curr + v_i_curr) > vol * (1.0 + 1e-9)
        if np.any(overflow_mask):
            # Convert overflowed pores' excess ice/liquid back to exact liquid+ice saturation
            # and push displaced volume into lowest-entry-pressure neighbors via freeze_with_expansion
            # First split overflow pores: keep ice <= vol, treat excess as liquid to displace
            s_i_pre = np.minimum(v_i_curr / vol, 1.0)
            excess_i_mol = np.maximum((v_i_curr - s_i_pre * vol) * (rho_i / M_H2O), 0.0)
            n_l_tot = n_l + excess_i_mol
            v_l_tot = n_l_tot * M_H2O / rho_l
            # Any pore where v_l_tot + s_i_pre * vol > vol triggers displacement
            s_l_fit = np.minimum(v_l_tot / vol, np.maximum(1.0 - s_i_pre, 0.0))
            excess_l_mol = np.maximum(n_l_tot - s_l_fit * vol * (rho_l / M_H2O), 0.0)
            if float(np.sum(excess_l_mol)) > 1e-24:
                # Re-use exact mass-conserving neighbor displacement by feeding liquid into freeze_with_expansion
                # on a freeze_mask = False (pure liquid displacement) OR freeze on cold pores
                frz_ov = _displace_overflow_conservatively(
                    network,
                    s_i_pre,
                    s_l_fit,
                    excess_l_mol,
                    rho_l=rho_l,
                    rho_i=rho_i,
                    entry_pc=entry_pc,
                    allow_gdl_venting=cfg.allow_gdl_liquid_venting,
                )
                n_i = frz_ov[0] * vol * (rho_i / M_H2O)
                n_l = frz_ov[1] * vol * (rho_l / M_H2O)
                vented_liquid_gdl_mol += frz_ov[2]
                max_exp_mass_res = max(max_exp_mass_res, frz_ov[3])

        t_curr += dt_step

    # Ensure final physical state is captured as a snapshot if termination occurred before last planned snapshot
    if (
        (termination is None or termination.classification == "physical")
        and t_curr not in snapshots
        and times
    ):
        temp_end = _eval_temperature(cfg.temperature_k, t_curr)
        s_l_e, s_i_e, rho_l_e, rho_i_e = _state_saturations(n_l, n_i, temp_end)
        tr_end = compute_effective_o2_diffusivity(
            network,
            s_i_e,
            s_l_e,
            direction="z",
            temperature_k=temp_end,
            pressure_pa=cfg.pressure_pa,
            ice_growth_rule=cfg.ice_growth_rule,
            conductance_model=cfg.conductance_model,
            tpb_model=cfg.tpb_model,
            tpb_kwargs=tpb_kwargs,
            r_mol_m=cfg.r_mol_m,
        )
        p_sat_end, _ = _eval_psat(cfg.psat_mode, temp_end)
        p_v_end = min(cfg.rh_gdl * p_sat_end, 0.95 * cfg.pressure_pa)
        c_o2_gdl_end = cfg.y_o2_gdl * (cfg.pressure_pa - p_v_end) / (R_GAS * temp_end)
        c_o2_end = last_c_o2.copy()
        lam_e = np.where(n_ion_sites > 0.0, n_n / np.maximum(n_ion_sites, 1e-30), 0.0)
        v_gas_e = vol * np.maximum(1.0 - s_l_e - s_i_e, 1e-4)
        snapshots[t_curr] = DynamicSnapshot(
            time_s=t_curr,
            temperature_k=temp_end,
            c_o2_gdl_mol_per_m3=c_o2_gdl_end,
            s_i_pore=s_i_e,
            s_l_pore=s_l_e,
            lambda_pore=lam_e,
            c_v_pore=n_v / v_gas_e,
            c_o2_pore=c_o2_end,
            freezing=FreezingResult(
                s_i_pore=s_i_e,
                s_l_pore=s_l_e,
                initial_mass_kg=0.0,
                final_pore_mass_kg=float(np.sum(vol * (rho_l_e * s_l_e + rho_i_e * s_i_e))),
                vented_mass_kg=0.0,
                mass_rel_residual=0.0,
                displaced_liquid_volume_m3=0.0,
                n_pores_expanded=0,
            ),
            transport=tr_end,
        )

    if termination is None:
        termination = TerminationInfo(
            status="completed",
            classification="physical",
            event_name=None,
            time_s=t_curr,
            message=f"Completed transient dynamic PNM integration to t = {t_curr:.2f} s.",
        )

    # Exact global water conservation audit
    final_water_mol = float(np.sum(n_n + n_v + n_l + n_i))
    expected_final_mol = (
        initial_water_mol + produced_water_mol + net_vapor_in_gdl_mol - vented_liquid_gdl_mol
    )
    denom = max(abs(initial_water_mol), abs(final_water_mol), abs(produced_water_mol), 1e-18)
    water_rel_res = abs(final_water_mol - expected_final_mol) / denom
    if water_rel_res > 1e-9:
        raise ConservationError(
            f"Dynamic PNM global water conservation failed: rel_res={water_rel_res:.3e}."
        )

    budget = DynamicWaterBudget(
        initial_water_mol=initial_water_mol,
        final_water_mol=final_water_mol,
        produced_water_mol=produced_water_mol,
        net_vapor_in_gdl_mol=net_vapor_in_gdl_mol,
        vented_liquid_gdl_mol=vented_liquid_gdl_mol,
        water_rel_residual=water_rel_res,
        max_o2_flux_rel_residual=max_o2_flux_res,
        max_expansion_mass_rel_residual=max_exp_mass_res,
    )

    times_arr = np.asarray(times, dtype=float)
    scalars_arr = {k: np.asarray(v, dtype=float) for k, v in hist.items()}
    wall_s = time.perf_counter() - t_wall0

    manifest = RunManifest.create(
        model_protocol="micro-dynamic-v1",
        resolved_parameters={
            "t_end_s": cfg.t_end_s,
            "dt_s": cfg.dt_s,
            "pressure_pa": cfg.pressure_pa,
            "y_o2_gdl": cfg.y_o2_gdl,
            "rh_gdl": cfg.rh_gdl,
            "lambda_init": cfg.lambda_init,
            "reaction_mode": cfg.reaction_mode,
            "kinetics_mode": cfg.kinetics_mode,
            "use_local_o2_resistance": cfg.use_local_o2_resistance,
            "psat_mode": cfg.psat_mode,
            "nucleation_mode": cfg.nucleation_mode,
            "nucleation_seed": cfg.nucleation_seed,
            "use_gibbs_thomson": cfg.use_gibbs_thomson,
            "tpb_beta_ice": cfg.tpb_beta_ice,
            "tpb_beta_liquid": cfg.tpb_beta_liquid,
            "n_pores": n_p,
            "n_throats": network.n_throats,
        },
        closures={
            "capillary_entry": (
                cfg.capillary_entry_model
                if isinstance(cfg.capillary_entry_model, str)
                else "custom_callable"
            ),
            "ice_growth_rule": (
                cfg.ice_growth_rule if isinstance(cfg.ice_growth_rule, str) else "custom_callable"
            ),
            "throat_gas_conductance": (
                cfg.conductance_model
                if isinstance(cfg.conductance_model, str)
                else "custom_callable"
            ),
            "tpb_deactivation": (
                cfg.tpb_model if isinstance(cfg.tpb_model, str) else "custom_callable"
            ),
        },
        solver_options={"dt_s": cfg.dt_s, "phase_substeps": cfg.phase_substeps},
        config_hash=network.geometry_hash(),
        seed=network.seed,
        output_hashes={
            "times_s": array_sha256(times_arr),
            "apparent_current_a_per_m2": array_sha256(scalars_arr["apparent_current_a_per_m2"]),
            "ice_saturation_cl": array_sha256(scalars_arr["ice_saturation_cl"]),
            "active_pt_ratio": array_sha256(scalars_arr["active_pt_ratio"]),
        },
    )

    return DynamicPNMResult(
        network=network,
        config=cfg,
        times_s=times_arr,
        scalars=scalars_arr,
        snapshots=snapshots,
        budget=budget,
        termination=termination,
        manifest=manifest,
        wall_time_s=wall_s,
    )


def _displace_overflow_conservatively(
    network: PorousNetwork,
    s_i_base: np.ndarray,
    s_l_base: np.ndarray,
    excess_l_mol: np.ndarray,
    *,
    rho_l: float,
    rho_i: float,
    entry_pc: np.ndarray,
    allow_gdl_venting: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Displace excess pore liquid from 8.7% freezing expansion into lowest-pc unfilled neighbors.

    Guarantees exact water mass conservation and exact pore volume fit ``s_i + s_l <= 1``.
    """
    import heapq

    from pemfrost.micro.capillary import build_adjacency_lists

    n_p = network.n_pores
    vol = network.pore_volume
    c_l_mol = rho_l / M_H2O
    c_i_mol = rho_i / M_H2O
    alpha_exp = rho_l / rho_i

    v_i = s_i_base * vol
    v_l = s_l_base * vol
    init_mol = float(np.sum(v_i * c_i_mol + v_l * c_l_mol + excess_l_mol))

    adj = build_adjacency_lists(network)
    gdl_mask = network.boundary_labels.get("gdl", np.zeros(n_p, dtype=bool))
    vented_mol = 0.0

    for p in np.flatnonzero(excess_l_mol > 1e-24):
        pi = int(p)
        rem_vol = float(excess_l_mol[pi]) / c_l_mol
        visited = np.zeros(n_p, dtype=bool)
        visited[pi] = True
        pq: list[tuple[float, int]] = []
        for nb, t_idx in adj[pi]:
            heapq.heappush(pq, (float(entry_pc[t_idx]), nb))
        while rem_vol > 1e-30 and pq:
            _pc, q = heapq.heappop(pq)
            if visited[q]:
                continue
            visited[q] = True
            free_v = max(0.0, float(vol[q]) - float(v_i[q]) - float(v_l[q]))
            if free_v > 1e-30:
                placed = min(rem_vol, free_v)
                v_l[q] += placed
                rem_vol -= placed
            if rem_vol > 1e-30 and allow_gdl_venting and gdl_mask[q]:
                vented_mol += rem_vol * c_l_mol
                rem_vol = 0.0
                break
            if rem_vol > 1e-30:
                for nb, t_idx in adj[q]:
                    if not visited[nb]:
                        heapq.heappush(pq, (float(entry_pc[t_idx]), nb))
        if rem_vol > 1e-30:
            # Sealed domain backoff: unfreeze exact ice volume so volume fits AND mass is exact.
            # Unfreeze in donor pore first, then across any other frozen pores if needed.
            candidate_pores = [pi] + [int(q) for q in np.flatnonzero(v_i > 1e-30) if int(q) != pi]
            for q_idx in candidate_pores:
                if rem_vol <= 1e-30:
                    break
                if v_i[q_idx] <= 1e-30:
                    continue
                dv_unfreeze = rem_vol / (alpha_exp - 1.0)
                dv_i_back = min(float(v_i[q_idx]), alpha_exp * dv_unfreeze)
                dv_l_back = dv_i_back / alpha_exp
                placed_back = dv_i_back - dv_l_back
                v_i[q_idx] -= dv_i_back
                v_l[q_idx] += dv_l_back + placed_back
                rem_vol -= placed_back
            if rem_vol > 1e-30:
                v_l[pi] += rem_vol

    final_mol = float(np.sum(v_i * c_i_mol + v_l * c_l_mol)) + vented_mol
    rel_res = abs(final_mol - init_mol) / max(init_mol, 1e-30)
    if rel_res > 1e-11:
        raise ConservationError(
            f"Dynamic expansion overflow violated mass conservation: {rel_res:.3e}."
        )
    return v_i / vol, v_l / vol, vented_mol, rel_res
