"""Thermodynamic properties: dual saturation pressures and consistent enthalpies/latent heats.

All functions are pointwise, topology-free, pure SI, and operate on both NumPy
and CasADi via :mod:`pemfrost.core.ops`.
"""

from __future__ import annotations

from typing import Any

from pemfrost.core import ops
from pemfrost.core.registry import register_correlation
from pemfrost.physics.constants import L_FUS_REF, L_VAP_REF, M_H2O, P_ATM, T_MELT_WATER


@register_correlation("thermo.p_sat_liquid", "huo2019")
@register_correlation("thermo.p_sat_ice", "huo2019")
def p_sat_huo2019(temperature_k: Any, params: Any = None) -> Any:
    """Saturation vapor pressure polynomial used in Springer (1991) / Jiao & Li (2009) / Huo (2019).

    Equation
    --------
    .. math::
        p_{\\text{sat}}(T) = P_{\\text{atm}} \\cdot 10^{-2.1794 + 0.02953 t - 9.1837\\times 10^{-5} t^2 + 1.4454\\times 10^{-7} t^3}

    where :math:`t = T - 273.15` [K].

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Temperature [K]. Valid range: 223 K to 373 K.
    params : Any, optional
        Unused parameter bundle (accepted for uniform signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Saturation vapor pressure [Pa].

    References
    ----------
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    t_c = temperature_k - T_MELT_WATER
    exponent = -2.1794 + 0.02953 * t_c - 9.1837e-5 * t_c * t_c + 1.4454e-7 * t_c * t_c * t_c
    return P_ATM * ops.power(10.0, exponent)


@register_correlation("thermo.p_sat_liquid", "murphy_koop_liquid")
def p_sat_murphy_koop_liquid(temperature_k: Any, params: Any = None) -> Any:
    """Saturation vapor pressure over (supercooled) liquid water (Murphy & Koop 2005, Eq. 10).

    Equation
    --------
    .. math::
        \\ln p_{\\text{sat},l}(T) = 54.842763 - \\frac{6763.22}{T} - 4.210\\ln T + 0.000367 T
        + \\tanh(0.0415(T - 218.8))\\left(53.878 - \\frac{1331.22}{T} - 9.44523\\ln T + 0.014025 T\\right)

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Temperature [K]. Valid range: 123 K to 332 K.

    Returns
    -------
    float, ndarray, or CasADi expression
        Saturation vapor pressure over liquid water [Pa].

    References
    ----------
    D. M. Murphy, T. Koop, *Q. J. R. Meteorol. Soc.* 131 (2005) 1539–1565, Eq. (10).
    """
    t = temperature_k
    ln_t = ops.log(t)
    ln_p = (
        54.842763
        - 6763.22 / t
        - 4.210 * ln_t
        + 0.000367 * t
        + ops.tanh(0.0415 * (t - 218.8)) * (53.878 - 1331.22 / t - 9.44523 * ln_t + 0.014025 * t)
    )
    return ops.exp(ln_p)


@register_correlation("thermo.p_sat_ice", "murphy_koop_ice")
def p_sat_murphy_koop_ice(temperature_k: Any, params: Any = None) -> Any:
    """Saturation vapor pressure over hexagonal ice Ih (Murphy & Koop 2005, Eq. 7).

    Equation
    --------
    .. math::
        \\ln p_{\\text{sat},i}(T) = 9.550426 - \\frac{5723.265}{T} + 3.53068\\ln T - 0.00728332 T

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Temperature [K]. Valid range: > 110 K to 273.16 K.

    Returns
    -------
    float, ndarray, or CasADi expression
        Saturation vapor pressure over ice [Pa].

    References
    ----------
    D. M. Murphy, T. Koop, *Q. J. R. Meteorol. Soc.* 131 (2005) 1539–1565, Eq. (7).
    """
    t = temperature_k
    ln_p = 9.550426 - 5723.265 / t + 3.53068 * ops.log(t) - 0.00728332 * t
    return ops.exp(ln_p)


@register_correlation("thermal.latent.fusion", "kirchhoff")
def latent_heat_fusion(
    temperature_k: Any,
    cp_liquid: float = 4187.0,
    cp_ice: float = 2050.0,
    l_fus_ref: float = L_FUS_REF,
) -> Any:
    """Thermodynamically linked specific latent heat of fusion :math:`L_{\\text{fus}}(T)`.

    Equation
    --------
    .. math::
        L_{\\text{fus}}(T) = L_{\\text{fus}}(T_m) - (c_{p,l} - c_{p,i})(T_m - T)

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Temperature [K].
    cp_liquid, cp_ice : float
        Specific isobaric heat capacities of liquid water and ice [J/(kg*K)].
    l_fus_ref : float
        Latent heat of fusion at :math:`T_m = 273.15` K [J/kg].

    Returns
    -------
    float, ndarray, or CasADi expression
        Specific latent heat of fusion [J/kg].
    """
    return l_fus_ref - (cp_liquid - cp_ice) * (T_MELT_WATER - temperature_k)


@register_correlation("thermal.latent.vaporization", "kirchhoff")
def latent_heat_vaporization(
    temperature_k: Any,
    cp_vapor: float = 1872.0,
    cp_liquid: float = 4187.0,
    l_vap_ref: float = L_VAP_REF,
) -> Any:
    """Thermodynamically linked specific latent heat of vaporization :math:`L_{\\text{vap}}(T)` [J/kg].

    Equation
    --------
    .. math::
        L_{\\text{vap}}(T) = L_{\\text{vap}}(T_m) + (c_{p,v} - c_{p,l})(T - T_m)
    """
    return l_vap_ref + (cp_vapor - cp_liquid) * (temperature_k - T_MELT_WATER)


@register_correlation("thermal.latent.sublimation", "kirchhoff")
def latent_heat_sublimation(
    temperature_k: Any,
    cp_vapor: float = 1872.0,
    cp_liquid: float = 4187.0,
    cp_ice: float = 2050.0,
    l_vap_ref: float = L_VAP_REF,
    l_fus_ref: float = L_FUS_REF,
) -> Any:
    """Thermodynamically consistent specific latent heat of sublimation [J/kg].

    Identically satisfies :math:`L_{\\text{sub}}(T) = L_{\\text{vap}}(T) + L_{\\text{fus}}(T)`
    at all temperatures to guarantee cycle-free enthalpy conservation.
    """
    return latent_heat_vaporization(
        temperature_k, cp_vapor=cp_vapor, cp_liquid=cp_liquid, l_vap_ref=l_vap_ref
    ) + latent_heat_fusion(temperature_k, cp_liquid=cp_liquid, cp_ice=cp_ice, l_fus_ref=l_fus_ref)


def molar_enthalpies_water(
    temperature_k: Any,
    *,
    cp_liquid: float = 4187.0,
    cp_ice: float = 2050.0,
    cp_vapor: float = 1872.0,
    l_fus_ref: float = L_FUS_REF,
    l_vap_ref: float = L_VAP_REF,
) -> dict[str, Any]:
    """Consistent molar enthalpies [J/mol] of all five water states relative to liquid at 273.15 K.

    Returns a dictionary keyed by ``"n"`` (ionomer water, same enthalpy reference
    as liquid), ``"f"`` (frozen membrane water, same enthalpy reference as ice),
    ``"l"`` (pore liquid), ``"i"`` (pore ice), and ``"v"`` (pore vapor).

    Exact thermodynamic identities hold at every ``T``:
    - ``h["l"] - h["i"] == M_H2O * L_fus(T)``
    - ``h["v"] - h["l"] == M_H2O * L_vap(T)``
    - ``h["v"] - h["i"] == M_H2O * L_sub(T)``
    """
    dt = temperature_k - T_MELT_WATER
    h_l = M_H2O * (cp_liquid * dt)
    h_i = M_H2O * (-l_fus_ref + cp_ice * dt)
    h_v = M_H2O * (l_vap_ref + cp_vapor * dt)
    return {
        "n": h_l,
        "f": h_i,
        "l": h_l,
        "i": h_i,
        "v": h_v,
    }
