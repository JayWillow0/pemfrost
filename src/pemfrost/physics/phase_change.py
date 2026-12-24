"""Supercooled water freezing, nucleation, and mass-conserving PhaseChangeGraph.

All phase-change networks are assembled from directed donor->acceptor edges:
every edge adds ``-rate`` to ``donor`` and ``+rate`` to ``acceptor``, so total
water conservation holds identically by construction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pemfrost.core import ops
from pemfrost.core.exceptions import ConservationError, ParameterError
from pemfrost.core.registry import register_correlation
from pemfrost.physics.constants import K_BOLTZMANN, L_FUS_REF, M_H2O, R_GAS, T_MELT_WATER

RateCallable = Callable[[Mapping[str, Any], Any], Any]


# ---------------------------------------------------------------------------
# Freeze temperature depression
# ---------------------------------------------------------------------------


@register_correlation("phase.freeze_temperature", "constant")
def freeze_temperature_constant(
    r_pore_m: Any = None,
    theta_rad: Any = None,
    params: Any = None,
    *,
    t_freeze_k: float = T_MELT_WATER,
) -> Any:
    """Bulk freezing temperature of water [K] (default 273.15 K)."""
    return t_freeze_k


@register_correlation("phase.freeze_temperature", "gibbs_thomson")
def freeze_temperature_gibbs_thomson(
    r_pore_m: Any,
    theta_rad: Any,
    params: Any = None,
    *,
    t_bulk_k: float = T_MELT_WATER,
    sigma_il_n_per_m: float = 0.0317,
    rho_ice_kg_per_m3: float = 917.0,
    l_fus_j_per_kg: float = L_FUS_REF,
    max_depression_k: float = 40.0,
) -> Any:
    """Gibbs–Thomson freezing-point depression in confined catalyst/MPL pores.

    Equation
    --------
    .. math::
        \\Delta T_f(r_p, \\theta) = \\frac{2 T_m \\sigma_{il} |\\cos\\theta|}{\\rho_i L_{\\text{fus}} r_p},
        \\quad T_f = T_m - \\Delta T_f

    Parameters
    ----------
    r_pore_m : float, ndarray, or CasADi expression
        Pore radius [m] (strictly positive).
    theta_rad : float, ndarray, or CasADi expression
        Liquid-solid contact angle [rad].
    sigma_il_n_per_m : float
        Ice–liquid interfacial energy [J/m^2] (default 0.0317 J/m^2).

    Returns
    -------
    float, ndarray, or CasADi expression
        Depressed freezing temperature [K].

    References
    ----------
    A. A. Petrov & I. Furó, *Prog. Nucl. Magn. Reson. Spectrosc.* 54 (2009) 97–122.
    """
    r_safe = ops.smooth_pos(r_pore_m, 1e-10)
    dt_f = (2.0 * t_bulk_k * sigma_il_n_per_m * ops.abs(ops.cos(theta_rad))) / (
        rho_ice_kg_per_m3 * l_fus_j_per_kg * r_safe
    )
    return t_bulk_k - ops.minimum(dt_f, max_depression_k)


# ---------------------------------------------------------------------------
# Nucleation / freezing activation gates
# ---------------------------------------------------------------------------


@register_correlation("phase.nucleation_model", "smooth_gate")
def nucleation_smooth_gate(
    temperature_k: Any,
    t_freeze_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    gate_width_k: float = 0.05,
) -> Any:
    """C2 smooth freezing gate transitioning from 0 (above ``T_f``) to 1 (below ``T_f - w``).

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Local temperature [K].
    t_freeze_k : float, ndarray, or CasADi expression
        Equilibrium freezing temperature [K].
    gate_width_k : float
        Transition band width [K] (default 0.05 K).

    Returns
    -------
    float, ndarray, or CasADi expression
        Dimensionless freezing gate in ``[0, 1]``.
    """
    return ops.smooth_step(t_freeze_k - temperature_k, gate_width_k)


def melting_smooth_gate(
    temperature_k: Any,
    t_freeze_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    gate_width_k: float = 0.05,
) -> Any:
    """C2 thermodynamic melting gate transitioning from 0 (``T <= T_f``) to 1 (``T >= T_f + w``).

    Thermodynamic melting of existing ice depends strictly on equilibrium
    superheating ``T - T_f > 0`` and is independent of any primary freezing
    nucleation barrier (supercooling threshold or heterogeneous CNT barrier).

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Local temperature [K].
    t_freeze_k : float, ndarray, or CasADi expression
        Equilibrium melting/freezing temperature [K].
    gate_width_k : float
        Transition band width [K] (default 0.05 K).

    Returns
    -------
    float, ndarray, or CasADi expression
        Dimensionless melting gate in ``[0, 1]`` (identically 0 for ``T <= T_f``).
    """
    return ops.smooth_step(temperature_k - t_freeze_k, gate_width_k)


@register_correlation("phase.nucleation_model", "supercooling_trigger")
def nucleation_supercooling_trigger(
    temperature_k: Any,
    t_freeze_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    supercooling_threshold_k: float = 5.0,
    gate_width_k: float = 0.5,
) -> Any:
    """Delayed freezing trigger representing metastable supercooled liquid water.

    Remains zero until supercooling ``T_f - T`` exceeds ``supercooling_threshold_k``,
    then activates smoothly over ``gate_width_k``.
    """
    return ops.smooth_step((t_freeze_k - temperature_k) - supercooling_threshold_k, gate_width_k)


def cnt_heterogeneous_nucleation_rate_m2_s(
    temperature_k: Any,
    t_freeze_k: Any = T_MELT_WATER,
    *,
    sigma_il_n_per_m: float = 0.0317,
    rho_ice_kg_per_m3: float = 917.0,
    l_fus_j_per_kg: float = L_FUS_REF,
    contact_factor: float = 0.02,
    j0_m2_s: float = 1.0e28,
) -> Any:
    """Physical heterogeneous Classical Nucleation Theory (CNT) surface rate :math:`J_s` [m^-2 s^-1].

    Equation
    --------
    .. math::
        \\Delta G^*_{\\text{het}} = \\frac{16\\pi \\sigma_{il}^3 f(\\theta_c)}
        {3 (\\rho_i L_{\\text{fus}} \\Delta T / T_f)^2},
        \\quad J_s(T, T_f) = J_0 \\exp\\left(-\\frac{\\Delta G^*_{\\text{het}}}{k_B T}\\right)

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Local temperature [K].
    t_freeze_k : float, ndarray, or CasADi expression
        Equilibrium freezing temperature :math:`T_f` [K].
    sigma_il_n_per_m : float
        Ice-liquid interfacial tension [N/m] (default 0.0317 N/m).
    rho_ice_kg_per_m3 : float
        Ice mass density [kg/m^3] (default 917.0 kg/m^3).
    l_fus_j_per_kg : float
        Latent heat of fusion [J/kg].
    contact_factor : float
        Heterogeneous catalytic wetting potency :math:`f(\\theta_c) \\in (0, 1]`
        (assumption calibrated to PEMFC carbon/ionomer cold-start onset near -6 to -10 degC).
    j0_m2_s : float
        Pre-exponential heterogeneous surface attempt frequency [m^-2 s^-1]
        (default ``1e28 m^-2 s^-1``; Pruppacher & Klett 2010).

    Returns
    -------
    float, ndarray, or CasADi expression
        Surface nucleation rate :math:`J_s` [m^-2 s^-1] (identically 0 for ``T >= T_f``).

    References
    ----------
    H. R. Pruppacher & J. D. Klett, *Microphysics of Clouds and Precipitation* (2010);
    M. Zang et al., *Energy* 271 (2023) 126993.
    """
    dt_sc = ops.smooth_pos(t_freeze_k - temperature_k, 1e-3)
    dg_v = rho_ice_kg_per_m3 * l_fus_j_per_kg * dt_sc / t_freeze_k
    barrier = (16.0 * 3.141592653589793 * (sigma_il_n_per_m**3) * contact_factor) / (
        3.0 * dg_v * dg_v
    )
    exponent = ops.minimum(barrier / (K_BOLTZMANN * temperature_k), 700.0)
    gate = ops.smooth_step(t_freeze_k - temperature_k, 0.05)
    return gate * j0_m2_s * ops.exp(-exponent)


@register_correlation("phase.nucleation_model", "cnt_barrier_gate")
@register_correlation("phase.nucleation_model", "cnt_heterogeneous")
def nucleation_cnt_barrier_gate(
    temperature_k: Any,
    t_freeze_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    sigma_il_n_per_m: float = 0.0317,
    rho_ice_kg_per_m3: float = 917.0,
    l_fus_j_per_kg: float = L_FUS_REF,
    contact_factor: float = 0.02,
    prefactor: float = 1.0e14,
) -> Any:
    """Continuum CNT barrier-based freezing activation gate in ``[0, 1]``.

    Note
    ----
    This is a deterministic continuum barrier-based activation factor suitable for
    smooth macroscale DAE integration (representing :math:`1 - \\exp(-J_s A_{\\text{eff}} \\tau)`
    at a lumped pore area-time scale ``prefactor``). For discrete stochastic
    Poisson nucleation events per pore, use ``nucleation_mode="cnt_stochastic"``
    in pore-network simulations backed by :func:`cnt_heterogeneous_nucleation_rate_m2_s`.

    Equation
    --------
    .. math::
        \\Delta G^*_{\\text{het}} = \\frac{16\\pi \\sigma_{il}^3 f(\\theta_{\\text{ice}})}{3 (\\rho_i L_{\\text{fus}} \\Delta T / T_m)^2},
        \\quad g_{\\text{nuc}} = 1 - \\exp\\left(-A_0 \\exp\\left(-\\frac{\\Delta G^*_{\\text{het}}}{k_B T}\\right)\\right)

    Parameters
    ----------
    contact_factor : float
        Heterogeneous geometric catalytic factor :math:`f(\\theta_{\\text{ice}}) \\in (0, 1]`.
    prefactor : float
        Dimensionless lumped attempt scale :math:`J_0 A_{\\text{eff}} \\tau_{\\text{char}}`
        (assumption: ``1e14`` aligns smooth activation onset near 8-9 K supercooling).

    References
    ----------
    H. R. Pruppacher & J. D. Klett, *Microphysics of Clouds and Precipitation* (2010).
    """
    dt_sc = ops.smooth_pos(t_freeze_k - temperature_k, 1e-3)
    dg_v = rho_ice_kg_per_m3 * l_fus_j_per_kg * dt_sc / t_freeze_k
    barrier = (16.0 * 3.141592653589793 * (sigma_il_n_per_m**3) * contact_factor) / (
        3.0 * dg_v * dg_v
    )
    exponent = ops.minimum(barrier / (K_BOLTZMANN * temperature_k), 700.0)
    raw = prefactor * ops.exp(-exponent)
    gate = ops.smooth_step(t_freeze_k - temperature_k, 0.05)
    return gate * (1.0 - ops.exp(-raw))


# Backward-compatible alias
nucleation_cnt_heterogeneous = nucleation_cnt_barrier_gate


# ---------------------------------------------------------------------------
# Product water weights validation
# ---------------------------------------------------------------------------


def resolve_product_water_weights(
    weights_spec: Any,
    state: Mapping[str, Any] | None = None,
    params: Any = None,
    *,
    tol: float = 1e-9,
) -> tuple[Any, Any, Any]:
    """Resolve and validate cathode product-water phase weights ``(w_n, w_l, w_v)``.

    Weights must be non-negative and sum identically to 1.0 for numeric tuples.
    """
    raw = weights_spec(state, params) if callable(weights_spec) else weights_spec
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ParameterError(
            f"electrochem.product_water_weights must be a 3-tuple (w_n, w_l, w_v), got {raw!r}."
        )
    w_n, w_l, w_v = raw[0], raw[1], raw[2]
    if not ops.is_casadi(w_n, w_l, w_v):
        vals = (float(w_n), float(w_l), float(w_v))
        if any(v < -tol for v in vals):
            raise ParameterError(f"Product water weights must be non-negative, got {vals}.")
        total = sum(vals)
        if abs(total - 1.0) > tol:
            raise ConservationError(
                f"Product water weights must sum to 1.0 for water conservation, got {total:.12g}."
            )
        return vals
    return (w_n, w_l, w_v)


# ---------------------------------------------------------------------------
# Directed mass-conserving PhaseChangeGraph
# ---------------------------------------------------------------------------

ALL_WATER_PHASES: tuple[str, ...] = ("n", "f", "v", "l", "i")


@dataclass(frozen=True)
class PhaseChangeEdge:
    """Single directed phase-change edge ``donor -> acceptor`` [mol/(m^3*s)]."""

    name: str
    donor: str
    acceptor: str
    rate_fn: RateCallable
    domains: tuple[str, ...]  # e.g. ("CL",), ("CL", "MEM"), ("GDL", "MPL", "CL")


def _default_rate_nv(state: Mapping[str, Any], params: Any) -> Any:
    """Ionomer water ``n`` <-> pore vapor ``v`` mass transfer (CL) [mol/(m^3*s)]."""
    k_nv = state["k_nv"]
    c_ion_site = state["c_ion_site"]  # omega_ion * rho_m / EW [mol_SO3/m^3]
    lam = state["lam"]
    lam_eq = state["lam_eq"]
    q_n = state["q_n"]
    q_v = state["q_v"]
    raw = k_nv * c_ion_site * (lam - lam_eq)
    return ops.smooth_donor(raw, q_n, q_v, ref=100.0, rel_eps=1e-6)


def _default_rate_nl(state: Mapping[str, Any], params: Any) -> Any:
    """Ionomer water ``n`` <-> pore liquid ``l`` mass transfer (CL) [mol/(m^3*s)].

    Below 273.15 K, the ionomer saturation limit drops to ``lam_sat(T)``; excess
    dissolved water in the porous CL precipitates into the pore space as
    (supercooled) liquid water ``q_l``, which subsequently freezes to pore ice
    ``q_i`` via edge ``li`` or migrates by capillary transport.
    """
    k_nl = state["k_nl"]
    c_ion_site = state["c_ion_site"]
    lam = state["lam"]
    lam_thresh = ops.minimum(state["lam_liq_eq"], state["lam_sat"])
    s_l = state["s_l"]
    q_n = state["q_n"]
    q_l = state["q_l"]
    # Forward desorption when lam > lam_thresh; reverse absorption requires liquid present (C2 zero-exact ramp)
    raw_fwd = k_nl * c_ion_site * ops.smooth_relu(lam - lam_thresh, 1e-3)
    raw_rev = (
        k_nl * c_ion_site * ops.smooth_relu(lam_thresh - lam, 1e-3) * ops.smooth_step(s_l, 1e-4)
    )
    return ops.smooth_donor(raw_fwd - raw_rev, q_n, q_l, ref=100.0, rel_eps=1e-6)


def _resolve_melt_gate(state: Mapping[str, Any]) -> Any:
    """Return thermodynamic melting gate (0 for ``T <= T_f``), decoupled from nucleation barrier."""
    if "melt_gate" in state:
        return state["melt_gate"]
    t_f = state.get("t_freeze", T_MELT_WATER)
    return melting_smooth_gate(state["T"], t_f)


def _resolve_subzero_gate(state: Mapping[str, Any]) -> Any:
    """Return equilibrium sub-freezing gate (1 for ``T < T_f``, 0 for ``T >= T_f``)."""
    if "subzero_gate" in state:
        return state["subzero_gate"]
    t_f = state.get("t_freeze", T_MELT_WATER)
    return nucleation_smooth_gate(state["T"], t_f)


def _default_rate_nf(state: Mapping[str, Any], params: Any) -> Any:
    """Ionomer water ``n`` <-> frozen membrane water ``f`` (CL & MEM) [mol/(m^3*s)].

    Primary freezing in ice-free ionomer is gated by ``freeze_gate`` (nucleation
    model); once frozen membrane water is present, further freezing proceeds
    thermodynamically whenever ``T < T_f``. Melting is governed strictly by
    ``melt_gate`` (``T > T_f``) so existing frozen water stays stable below ``T_f``.
    """
    k_nf_freeze = state["k_nf_freeze"]
    k_nf_melt = state["k_nf_melt"]
    c_ion_site = state["c_ion_site"]
    lam = state["lam"]
    lam_sat = state["lam_sat"]
    freeze_gate = state["freeze_gate"]
    melt_gate = _resolve_melt_gate(state)
    subzero_gate = _resolve_subzero_gate(state)
    q_n = state["q_n"]
    q_f = state["q_f"]
    seeded = ops.smooth_step(q_f, 1.0)
    eff_freeze = freeze_gate + (1.0 - freeze_gate) * subzero_gate * seeded
    r_freeze = eff_freeze * k_nf_freeze * c_ion_site * ops.smooth_relu(lam - lam_sat, 1e-3)
    r_melt = melt_gate * k_nf_melt * q_f
    return ops.smooth_donor(r_freeze - r_melt, q_n, q_f, ref=100.0, rel_eps=1e-6)


def _default_rate_vl(state: Mapping[str, Any], params: Any) -> Any:
    """Pore vapor ``v`` <-> pore liquid ``l`` condensation/evaporation [mol/(m^3*s)]."""
    k_cond = state["k_vl_cond"]
    k_evap = state["k_vl_evap"]
    p_v = state["p_v"]
    p_sat_l = state["p_sat_l"]
    t = state["T"]
    eps_gas = state["eps_gas"]
    s_l = state["s_l"]
    q_v = state["q_v"]
    q_l = state["q_l"]
    dp = p_v - p_sat_l
    r_cond = k_cond * eps_gas * ops.smooth_relu(dp, 1e-1) / (R_GAS * t)
    r_evap = k_evap * state["eps"] * s_l * ops.smooth_relu(-dp, 1e-1) / (R_GAS * t)
    return ops.smooth_donor(r_cond - r_evap, q_v, q_l, ref=10.0, rel_eps=1e-6)


def _default_rate_vi(state: Mapping[str, Any], params: Any) -> Any:
    """Pore vapor ``v`` <-> pore ice ``i`` desublimation/sublimation [mol/(m^3*s)].

    In ice-free pores, desublimation is gated by ``freeze_gate``; once ice is
    present (``s_i > 0``), vapor deposits thermodynamically at any ``T < T_f``.
    """
    k_desub = state["k_vi_desub"]
    k_sub = state["k_vi_sub"]
    p_v = state["p_v"]
    p_sat_i = state["p_sat_i"]
    t = state["T"]
    eps_gas = state["eps_gas"]
    s_i = state["s_i"]
    freeze_gate = state["freeze_gate"]
    subzero_gate = _resolve_subzero_gate(state)
    q_v = state["q_v"]
    q_i = state["q_i"]
    dp = p_v - p_sat_i
    seeded = ops.smooth_step(s_i, 1e-3)
    eff_desub = freeze_gate + (1.0 - freeze_gate) * subzero_gate * seeded
    r_desub = eff_desub * k_desub * eps_gas * ops.smooth_relu(dp, 1e-1) / (R_GAS * t)
    r_sub = k_sub * state["eps"] * s_i * ops.smooth_relu(-dp, 1e-1) / (R_GAS * t)
    return ops.smooth_donor(r_desub - r_sub, q_v, q_i, ref=10.0, rel_eps=1e-6)


def _default_rate_li(state: Mapping[str, Any], params: Any) -> Any:
    """Pore liquid ``l`` <-> pore ice ``i`` freezing/melting [mol/(m^3*s)].

    Primary freezing in ice-free pores is gated by ``freeze_gate``; when ice
    already exists (``s_i > 0``), crystal growth proceeds thermodynamically for
    ``T < T_f``. Melting is governed strictly by ``melt_gate`` (``T > T_f``),
    preventing unphysical melting of existing ice inside metastable supercooled
    temperature bands.
    """
    k_freeze = state["k_li_freeze"]
    k_melt = state["k_li_melt"]
    freeze_gate = state["freeze_gate"]
    melt_gate = _resolve_melt_gate(state)
    subzero_gate = _resolve_subzero_gate(state)
    s_i = state["s_i"]
    q_l = state["q_l"]
    q_i = state["q_i"]
    seeded = ops.smooth_step(s_i, 1e-3)
    eff_freeze = freeze_gate + (1.0 - freeze_gate) * subzero_gate * seeded
    r_freeze = eff_freeze * k_freeze * q_l
    r_melt = melt_gate * k_melt * q_i
    return ops.smooth_donor(r_freeze - r_melt, q_l, q_i, ref=100.0, rel_eps=1e-6)


class PhaseChangeGraph:
    """Directed, water-conserving multiphase transfer graph.

    During assembly, each edge ``(donor, acceptor)`` contributes ``-r`` to
    ``donor`` and ``+r`` to ``acceptor``, guaranteeing exact pointwise total
    water conservation for any user-defined edge set.
    """

    def __init__(self, edges: list[PhaseChangeEdge]) -> None:
        self._edges: list[PhaseChangeEdge] = list(edges)

    @classmethod
    def default(cls) -> PhaseChangeGraph:
        """Create the standard 6-edge cold-start phase-change graph."""
        return cls(
            [
                PhaseChangeEdge("nv", "n", "v", _default_rate_nv, ("CL",)),
                PhaseChangeEdge("nl", "n", "l", _default_rate_nl, ("CL",)),
                PhaseChangeEdge("nf", "n", "f", _default_rate_nf, ("MEM",)),
                PhaseChangeEdge("vl", "v", "l", _default_rate_vl, ("GDL", "MPL", "CL")),
                PhaseChangeEdge("vi", "v", "i", _default_rate_vi, ("GDL", "MPL", "CL")),
                PhaseChangeEdge("li", "l", "i", _default_rate_li, ("GDL", "MPL", "CL")),
            ]
        )

    @property
    def edges(self) -> tuple[PhaseChangeEdge, ...]:
        """Tuple of directed phase-change edges in this graph."""
        return tuple(self._edges)

    def phases(self) -> tuple[str, ...]:
        """Return ordered tuple of all water phase keys represented in this graph."""
        seen: list[str] = list(ALL_WATER_PHASES)
        for e in self._edges:
            if e.donor not in seen:
                seen.append(e.donor)
            if e.acceptor not in seen:
                seen.append(e.acceptor)
        return tuple(seen)

    def override(self, donor: str, acceptor: str, rate_fn: RateCallable) -> PhaseChangeGraph:
        """Return a new graph with the edge ``donor -> acceptor`` replaced."""
        found = False
        new_edges: list[PhaseChangeEdge] = []
        for edge in self._edges:
            if edge.donor == donor and edge.acceptor == acceptor:
                new_edges.append(PhaseChangeEdge(edge.name, donor, acceptor, rate_fn, edge.domains))
                found = True
            else:
                new_edges.append(edge)
        if not found:
            raise ParameterError(f"No phase-change edge '{donor} -> {acceptor}' to override.")
        return PhaseChangeGraph(new_edges)

    def add_edge(
        self,
        name: str,
        donor: str,
        acceptor: str,
        rate_fn: RateCallable,
        domains: tuple[str, ...] = ("GDL", "MPL", "CL"),
    ) -> PhaseChangeGraph:
        """Return a new graph with an additional directed edge."""
        if donor == acceptor:
            raise ParameterError("Phase-change edge donor and acceptor must differ.")
        for edge in self._edges:
            if edge.donor == donor and edge.acceptor == acceptor:
                raise ParameterError(
                    f"Edge '{donor} -> {acceptor}' already exists; use override()."
                )
        return PhaseChangeGraph(
            [*self._edges, PhaseChangeEdge(name, donor, acceptor, rate_fn, domains)]
        )

    def remove_edge(self, donor: str, acceptor: str) -> PhaseChangeGraph:
        """Return a new graph with edge ``donor -> acceptor`` removed."""
        filtered = [e for e in self._edges if not (e.donor == donor and e.acceptor == acceptor)]
        if len(filtered) == len(self._edges):
            raise ParameterError(f"No phase-change edge '{donor} -> {acceptor}' to remove.")
        return PhaseChangeGraph(filtered)

    def evaluate(
        self,
        domain_kind: str,
        state: Mapping[str, Any],
        params: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Evaluate edge rates and conservative per-phase net sources for ``domain_kind``.

        Returns
        -------
        edge_rates : dict[str, Any]
            Mapping ``edge.name -> rate`` [mol/(m^3*s)].
        phase_sources : dict[str, Any]
            Mapping ``phase -> net_source`` [mol/(m^3*s)] summing identically to 0.
        """
        edge_rates: dict[str, Any] = {}
        phase_sources: dict[str, Any] = {p: 0.0 for p in self.phases()}
        for edge in self._edges:
            if domain_kind in edge.domains:
                r = edge.rate_fn(state, params)
                edge_rates[edge.name] = r
                phase_sources[edge.donor] = phase_sources[edge.donor] - r
                phase_sources[edge.acceptor] = phase_sources[edge.acceptor] + r
            else:
                edge_rates[edge.name] = 0.0
        return edge_rates, phase_sources

    def latent_heat_source(
        self,
        edge_rates: Mapping[str, Any],
        enthalpies: Mapping[str, Any],
    ) -> Any:
        """Compute volumetric latent heat release [W/m^3] from edge rates and molar enthalpies.

        For a transfer ``r`` from ``donor`` to ``acceptor``, the heat released to
        the sensible energy balance is ``r * (h_donor - h_acceptor)`` (positive for
        exothermic condensation/freezing/desublimation where ``h_donor > h_acceptor``).
        """
        q_lat: Any = 0.0
        for edge in self._edges:
            r = edge_rates.get(edge.name, 0.0)
            if isinstance(r, (int, float)) and r == 0.0:
                continue
            q_lat = q_lat + r * (enthalpies[edge.donor] - enthalpies[edge.acceptor])
        return q_lat


def molar_density_from_mass(rho_kg_per_m3: Any) -> Any:
    """Convert water mass density [kg/m^3] to molar density [mol/m^3]."""
    return rho_kg_per_m3 / M_H2O
