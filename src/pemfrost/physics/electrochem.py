"""Electrochemical kinetics, reversible potential, and ECSA ice deactivation.

Sign convention:
- Anodic Faradaic volumetric current density :math:`j_a > 0` [A/m^3].
- Cathodic Faradaic volumetric current density :math:`j_c < 0` [A/m^3].
"""

from __future__ import annotations

from typing import Any

from pemfrost.core import ops
from pemfrost.core.registry import register_correlation
from pemfrost.physics.constants import FARADAY, P_ATM, R_GAS, T_STD

# ---------------------------------------------------------------------------
# Electrode kinetics (anode & cathode)
# ---------------------------------------------------------------------------


@register_correlation("electrochem.anode_kinetics", "symmetric_bv")
@register_correlation("electrochem.cathode_kinetics", "symmetric_bv")
def kinetics_symmetric_bv(
    c_reactant: Any,
    eta_v: Any,
    temperature_k: Any,
    ecsa_factor: Any,
    *,
    a_j0_ref: float,
    c_ref: float,
    gamma: float,
    ea_j_per_mol: float,
    t_ref_k: float,
    alpha: float,
    tafel_multiplier: float = 1.0,
) -> Any:
    """Symmetric Butler–Volmer volumetric current density [A/m^3].

    Equation
    --------
    .. math::
        j = a_{\\text{eff}}\\, (a j_0^{\\text{ref}}) \\left(\\frac{c}{c_{\\text{ref}}}\\right)^\\gamma
        \\exp\\left(-\\frac{E_a}{R}\\left(\\frac{1}{T} - \\frac{1}{T_{\\text{ref}}}\\right)\\right)
        \\cdot 2\\sinh\\left(\\frac{\\alpha F \\eta}{\\tau R T}\\right)

    Parameters
    ----------
    c_reactant : float, ndarray, or CasADi expression
        Local reactant gas concentration [mol/m^3].
    eta_v : float, ndarray, or CasADi expression
        Activation overpotential :math:`\\phi_s - \\phi_m - E_{\\text{eq}}` [V].
    temperature_k : float, ndarray, or CasADi expression
        Local temperature [K].
    ecsa_factor : float, ndarray, or CasADi expression
        Decoupled active ECSA availability factor in ``[0, 1]``.
    tafel_multiplier : float, optional
        Explicit divisor on the exponent (default 1.0; >1 widens Tafel slope).
    """
    c_pos = ops.smooth_pos(c_reactant, 1e-8)
    j0 = (
        ecsa_factor
        * a_j0_ref
        * ops.power(c_pos / c_ref, gamma)
        * ops.exp(-(ea_j_per_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k))
    )
    arg = ops.clip(
        (alpha * FARADAY * eta_v) / (tafel_multiplier * R_GAS * temperature_k), -40.0, 40.0
    )
    return 2.0 * j0 * ops.sinh(arg)


@register_correlation("electrochem.anode_kinetics", "asymmetric_bv")
@register_correlation("electrochem.cathode_kinetics", "asymmetric_bv")
def kinetics_asymmetric_bv(
    c_reactant: Any,
    eta_v: Any,
    temperature_k: Any,
    ecsa_factor: Any,
    *,
    a_j0_ref: float,
    c_ref: float,
    gamma: float,
    ea_j_per_mol: float,
    t_ref_k: float,
    alpha_a: float,
    alpha_c: float,
) -> Any:
    """Asymmetric Butler–Volmer volumetric current density [A/m^3]."""
    c_pos = ops.smooth_pos(c_reactant, 1e-8)
    j0 = (
        ecsa_factor
        * a_j0_ref
        * ops.power(c_pos / c_ref, gamma)
        * ops.exp(-(ea_j_per_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k))
    )
    arg_a = ops.clip((alpha_a * FARADAY * eta_v) / (R_GAS * temperature_k), -40.0, 40.0)
    arg_c = ops.clip((-alpha_c * FARADAY * eta_v) / (R_GAS * temperature_k), -40.0, 40.0)
    return j0 * (ops.exp(arg_a) - ops.exp(arg_c))


@register_correlation("electrochem.cathode_kinetics", "tafel")
def kinetics_cathode_tafel(
    c_reactant: Any,
    eta_v: Any,
    temperature_k: Any,
    ecsa_factor: Any,
    *,
    a_j0_ref: float,
    c_ref: float,
    gamma: float,
    ea_j_per_mol: float,
    t_ref_k: float,
    alpha_c: float,
) -> Any:
    """Cathodic Tafel ORR volumetric current density [A/m^3] (negative by convention)."""
    c_pos = ops.smooth_pos(c_reactant, 1e-8)
    j0 = (
        ecsa_factor
        * a_j0_ref
        * ops.power(c_pos / c_ref, gamma)
        * ops.exp(-(ea_j_per_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k))
    )
    arg_c = ops.clip((-alpha_c * FARADAY * eta_v) / (R_GAS * temperature_k), -40.0, 40.0)
    return -j0 * ops.exp(arg_c)


@register_correlation("electrochem.cathode_kinetics", "agglomerate")
def kinetics_cathode_agglomerate(
    c_reactant: Any,
    eta_v: Any,
    temperature_k: Any,
    ecsa_factor: Any,
    *,
    a_j0_ref: float,
    c_ref: float,
    gamma: float,
    ea_j_per_mol: float,
    t_ref_k: float,
    alpha_c: float,
    r_agg_m: float = 2.0e-7,
    d_o2_ion_m2_per_s: float = 8.45e-10,
    henry_o2_pa_m3_per_mol: float = 3.16e4,
) -> Any:
    """Spherical ionomer-agglomerate ORR kinetics with Thiele effectiveness factor [A/m^3].

    References
    ----------
    W. Sun, B. A. Peppley, K. Karan, *Electrochim. Acta* 50 (2005) 3359–3374.
    """
    c_pos = ops.smooth_pos(c_reactant, 1e-8)
    c_ion_eq = c_pos * R_GAS * temperature_k / henry_o2_pa_m3_per_mol
    arg_c = ops.clip((-alpha_c * FARADAY * eta_v) / (R_GAS * temperature_k), -40.0, 40.0)
    k_c = (
        ecsa_factor
        * (a_j0_ref / (4.0 * FARADAY * c_ref))
        * ops.exp(-(ea_j_per_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k))
        * ops.exp(arg_c)
    )
    phi_l = (r_agg_m / 3.0) * ops.sqrt(ops.smooth_pos(k_c, 1e-12) / d_o2_ion_m2_per_s)
    three_phi = ops.maximum(3.0 * phi_l, 1e-4)
    eff = (1.0 / phi_l) * (1.0 / ops.tanh(three_phi) - 1.0 / three_phi)
    eff_safe = ops.where(phi_l < 1e-3, 1.0 - (3.0 / 5.0) * phi_l * phi_l, eff)
    return -4.0 * FARADAY * eff_safe * k_c * c_ion_eq


def local_o2_series_resistance(
    delta_ion_m: Any,
    delta_ice_m: Any,
    temperature_k: Any,
    *,
    henry_o2_pa_m3_per_mol: float = 3.16e4,
    d_o2_ion_ref_m2_per_s: float = 8.45e-10,
    ea_d_ion_j_per_mol: float = 20000.0,
    t_ref_ion_k: float = 353.15,
    k_dis_m_per_s: float = 0.02,
    o2_ice_permeability_m2_per_s: float = 1.0e-14,
) -> Any:
    """Local Pt-surface series O2 transport resistance (Henry + ionomer + ice film) [s/m].

    Combines gas-ionomer Henry partitioning, interfacial dissolution resistance,
    Fickian diffusion across the thin ionomer binder film, and optional annular
    solid-ice film permeation in series on a unified **gas-phase O2 concentration
    basis** (local Pt surface-area basis):

    .. math::
        H_{\\text{dim}}(T) = \\frac{H_{\\text{O}_2}}{R T}, \\qquad
        D_{\\text{O}_2,\\text{ion}}(T) = D_{\\text{O}_2,\\text{ion}}^{\\text{ref}}
        \\exp\\left[-\\frac{E_{a,D}}{R}\\left(\\frac{1}{T} - \\frac{1}{T_{\\text{ref}}}\\right)\\right]

    .. math::
        R_{\\text{local}} = H_{\\text{dim}}(T)
        \\left(\\frac{1}{k_{\\text{dis}}} + \\frac{\\delta_{\\text{ion}}}{D_{\\text{O}_2,\\text{ion}}(T)}\\right)
        + \\frac{\\delta_{\\text{ice}}}{P_{\\text{O}_2,\\text{ice}}}

    where :math:`P_{\\text{O}_2,\\text{ice}} = D_{\\text{O}_2,\\text{ice}} / H_{\\text{ice,dim}}`
    is the gas-referenced effective O2 permeability of solid ice Ih [m^2/s]
    (distinct from Nafion Henry partitioning because O2 solubility in crystalline
    ice is far lower than in fluoropolymer ionomer). Note that dry ionomer +
    interfacial resistance (~1500 s/m on Pt basis, ~15 s/m geometric) naturally
    causes <1% O2 drop at low cold-start currents (0.1 A/cm^2) and becomes
    limiting only at high current (>1 A/cm^2), whereas solid-ice film permeation
    dominates local O2 starvation once annular ice grows on catalyst walls.

    Parameters
    ----------
    delta_ion_m : float, ndarray, or CasADi expression
        Local ionomer binder film thickness [m].
    delta_ice_m : float, ndarray, or CasADi expression
        Local pore-wall solid-ice film thickness [m] (non-negative).
    temperature_k : float, ndarray, or CasADi expression
        Local temperature [K].
    henry_o2_pa_m3_per_mol : float
        O2 Henry constant in Nafion ionomer [Pa*m^3/mol]
        (assumption: 3.16e4 Pa*m^3/mol extrapolated to subzero cold-start).
    d_o2_ion_ref_m2_per_s : float
        Reference O2 diffusivity in Nafion at ``t_ref_ion_k`` [m^2/s]
        (assumption: 8.45e-10 m^2/s from Sun et al. 2005 / Chen et al. 2019).
    ea_d_ion_j_per_mol : float
        Arrhenius activation energy for O2 diffusion in ionomer [J/mol]
        (assumption: 20 kJ/mol tuned to subzero cold-start mobility).
    t_ref_ion_k : float
        Reference temperature for ``d_o2_ion_ref_m2_per_s`` [K] (default 353.15 K).
    k_dis_m_per_s : float
        Gas-ionomer interfacial O2 dissolution mass-transfer coefficient [m/s]
        (assumption: 0.02 m/s tuned to Greszler 2012 / Chen 2019 interfacial resistance).
    o2_ice_permeability_m2_per_s : float
        Gas-phase-referenced effective O2 permeability through solid ice film
        :math:`D_{\\text{O}_2,\\text{ice}} / H_{\\text{ice,dim}}` [m^2/s]
        (assumption: 1e-14 m^2/s tuned for cold-start annular ice film resistance).

    Returns
    -------
    float, ndarray, or CasADi expression
        Total local O2 transport resistance :math:`R_{\\text{local}}` [s/m] on a
        local Pt surface-area basis.

    References
    ----------
    T. A. Greszler, D. Caulk, P. Sinha, *J. Electrochem. Soc.* 159 (2012) F831–F840;
    L. Chen et al., *Chem. Eng. J.* 373 (2019) 123590;
    Y. Xu et al., *Int. Commun. Heat Mass Transf.* 178 (2026) 111640.
    """
    h_dim = henry_o2_pa_m3_per_mol / (R_GAS * temperature_k)
    d_ion = d_o2_ion_ref_m2_per_s * ops.exp(
        -(ea_d_ion_j_per_mol / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_ion_k)
    )
    r_int = h_dim / k_dis_m_per_s
    r_ion = h_dim * ops.maximum(delta_ion_m, 0.0) / d_ion
    r_ice = ops.maximum(delta_ice_m, 0.0) / o2_ice_permeability_m2_per_s
    return r_int + r_ion + r_ice


def effective_surface_reaction_velocity(
    k_surf_m_per_s: Any,
    r_local_s_per_m: Any,
) -> Any:
    """Combine intrinsic Pt surface reaction velocity with local series O2 resistance [m/s].

    .. math::
        k_{\\text{eff}} = \\frac{k_{\\text{surf}}}{1 + R_{\\text{local}}\\, k_{\\text{surf}}}

    Parameters
    ----------
    k_surf_m_per_s : float, ndarray, or CasADi expression
        Intrinsic first-order Pt surface O2 reaction velocity [m/s] (non-negative).
    r_local_s_per_m : float, ndarray, or CasADi expression
        Series local O2 transport resistance [s/m] (non-negative).

    Returns
    -------
    float, ndarray, or CasADi expression
        Effective mass-transfer-limited surface O2 reaction velocity [m/s].
    """
    k_pos = ops.maximum(k_surf_m_per_s, 0.0)
    r_pos = ops.maximum(r_local_s_per_m, 0.0)
    return k_pos / (1.0 + r_pos * k_pos)


# ---------------------------------------------------------------------------
# Reversible cell potential [V]
# ---------------------------------------------------------------------------


@register_correlation("electrochem.reversible_potential", "linear_huo")
def reversible_potential_linear_huo(
    temperature_k: Any,
    p_h2_pa: Any = P_ATM,
    p_o2_pa: Any = 0.21 * P_ATM,
    a_w: Any = 1.0,
    params: Any = None,
) -> Any:
    """Linear temperature + Nernst reversible cell potential [V] (Huo 2019 / Jiao & Li 2009).

    Equation
    --------
    .. math::
        E_{\\text{rev}} = 1.229 - 8.5\\times 10^{-4}(T - 298.15)
        + \\frac{RT}{2F}\\ln\\left(\\frac{p_{\\mathrm{H}_2}}{P_{\\text{atm}}}
        \\sqrt{\\frac{p_{\\mathrm{O}_2}}{P_{\\text{atm}}}}\\right)
    """
    ph2_safe = ops.smooth_pos(p_h2_pa, 1.0)
    po2_safe = ops.smooth_pos(p_o2_pa, 1.0)
    e0 = 1.229 - 8.5e-4 * (temperature_k - T_STD)
    nernst = (R_GAS * temperature_k / (2.0 * FARADAY)) * ops.log(
        (ph2_safe / P_ATM) * ops.sqrt(po2_safe / P_ATM)
    )
    return e0 + nernst


@register_correlation("electrochem.reversible_potential", "kirchhoff_thermo")
def reversible_potential_kirchhoff(
    temperature_k: Any,
    p_h2_pa: Any = P_ATM,
    p_o2_pa: Any = 0.21 * P_ATM,
    a_w: Any = 1.0,
    params: Any = None,
    *,
    delta_h_std: float = -285830.0,
    delta_s_std: float = -163.34,
    delta_cp: float = 31.8,
) -> Any:
    """Thermodynamically consistent Kirchhoff + Nernst reversible potential [V].

    Integrates :math:`\\Delta H^\\circ(T)` and :math:`\\Delta S^\\circ(T)` with
    constant :math:`\\Delta c_p` from :math:`T_{\\text{std}} = 298.15` K and
    includes water activity :math:`a_w`.
    """
    t = temperature_k
    dh = delta_h_std + delta_cp * (t - T_STD)
    ds = delta_s_std + delta_cp * ops.log(t / T_STD)
    dg = dh - t * ds
    e0 = -dg / (2.0 * FARADAY)
    ph2_safe = ops.smooth_pos(p_h2_pa, 1.0)
    po2_safe = ops.smooth_pos(p_o2_pa, 1.0)
    aw_safe = ops.smooth_pos(a_w, 1e-4)
    nernst = (R_GAS * t / (2.0 * FARADAY)) * ops.log(
        (ph2_safe / P_ATM) * ops.sqrt(po2_safe / P_ATM) / aw_safe
    )
    return e0 + nernst


# ---------------------------------------------------------------------------
# Decoupled ECSA availability factor
# ---------------------------------------------------------------------------


@register_correlation("electrochem.ecsa_availability", "power_law")
def ecsa_availability_power_law(
    s_i: Any,
    s_l: Any = 0.0,
    params: Any = None,
    *,
    beta_ice: float = 1.0,
    beta_liquid: float = 0.0,
    eps_reg: float = 1e-6,
) -> Any:
    """Power-law active catalyst surface area availability :math:`(1 - s_i)^{\\beta_i} (1 - s_l)^{\\beta_l}`.

    Explicitly decoupled from :func:`effective_diffusivity_bruggeman`.
    """
    f_i = ops.power(ops.smooth_pos(1.0 - s_i, eps_reg), beta_ice)
    f_l = 1.0 if beta_liquid == 0.0 else ops.power(ops.smooth_pos(1.0 - s_l, eps_reg), beta_liquid)
    return f_i * f_l


@register_correlation("electrochem.ecsa_availability", "combined_saturation")
def ecsa_availability_combined_saturation(
    s_i: Any,
    s_l: Any = 0.0,
    params: Any = None,
    *,
    beta: float = 1.0,
    eps_reg: float = 1e-6,
) -> Any:
    """Combined liquid-and-ice active-site blockage :math:`(1 - s_l - s_i)^\\beta`.

    Matches Huo, Jiao & Park (*Applied Energy* 233–234, 2019, Eq. 6) when
    ``beta = 1.0`` and Zang, Hao & Zhu (*Energy* 271, 2023, Eq. 4).
    """
    return ops.power(ops.smooth_pos(1.0 - s_l - s_i, eps_reg), beta)


@register_correlation("electrochem.ecsa_availability", "percolation_cutoff")
def ecsa_availability_percolation_cutoff(
    s_i: Any,
    s_l: Any = 0.0,
    params: Any = None,
    *,
    s_i_crit: float = 0.85,
    onset_frac: float = 0.70,
    beta_ice: float = 1.0,
    log_attenuation: float = 18.420680743952367,
) -> Any:
    """ECSA availability with log-Hermite percolation cutoff at ``s_i_crit``.

    Using a C1 Hermite transition in log-space keeps ``d(ln ECSA)/ds_i`` bounded
    so Butler-Volmer overpotential drops smoothly through physical voltage
    cutoff without artificial Jacobian stiffness near ``s_i_crit``.
    """
    base = ops.power(ops.smooth_pos(1.0 - s_i, 1e-6), beta_ice)
    ramp = 1.0 - ops.hermite_availability(s_i / s_i_crit, onset=onset_frac)
    return base * ops.exp(-log_attenuation * ramp)


@register_correlation("electrochem.ecsa_availability", "hermite")
def ecsa_availability_hermite(
    s_i: Any,
    s_l: Any = 0.0,
    params: Any = None,
    *,
    onset: float = 0.85,
) -> Any:
    """C1 Hermite ECSA availability vanishing with zero slope at ``s_i = 1``."""
    return ops.hermite_availability(s_i, onset=onset) * ops.smooth_pos(1.0 - s_i, 1e-6)
