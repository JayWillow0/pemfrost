"""Gas, supercooled liquid, capillary, and ionomer transport closures.

All functions are pointwise, topology-free, pure SI, and operate on both NumPy
and CasADi via :mod:`pemfrost.core.ops`.
"""

from __future__ import annotations

from typing import Any

from pemfrost.core import ops
from pemfrost.core.registry import register_correlation
from pemfrost.physics.constants import M_H2, M_H2O, M_N2, M_O2, P_ATM, R_GAS, T_MELT_WATER

# ---------------------------------------------------------------------------
# Binary gas molecular diffusivities [m^2/s]
# ---------------------------------------------------------------------------

# Reference diffusivities at T_ref = 353.15 K, P_ref = 101325 Pa
# Source: Jiao & Li, Electrochim. Acta 54 (2009) 6876-6891
_REF_T_DIFF = 353.15
_D0_JIAO: dict[str, float] = {
    "h2": 1.055e-4,
    "o2": 2.652e-5,
    "n2": 2.652e-5,
    "vapor": 2.982e-5,
    "vapor_anode": 1.055e-4,
}

# Reference diffusivities at T_ref = 333.15 K, P_ref = 101325 Pa
# Source: Huo, Jiao & Park, Applied Energy 233-234 (2019) 776-788, Table 3
_REF_T_DIFF_HUO = 333.15
_D0_HUO_TABLE3: dict[str, float] = {
    "h2": 1.005e-4,
    "o2": 2.652e-5,
    "n2": 2.652e-5,
    "vapor": 2.982e-5,
    "vapor_anode": 1.055e-4,
}

# Fuller atomic diffusion volumes [cm^3/mol] and molar masses [g/mol]
_FULLER_VOL: dict[str, float] = {
    "h2": 7.07,
    "o2": 16.6,
    "n2": 17.9,
    "vapor": 12.7,
}
_MOLAR_MASS_G: dict[str, float] = {
    "h2": M_H2 * 1000.0,
    "o2": M_O2 * 1000.0,
    "n2": M_N2 * 1000.0,
    "vapor": M_H2O * 1000.0,
}


def gas_diffusivity_power_law(
    species: str,
    temperature_k: Any,
    pressure_pa: Any,
    *,
    d0_m2_per_s: float | None = None,
    t_ref_k: float = _REF_T_DIFF,
    p_ref_pa: float = P_ATM,
    exponent: float = 1.5,
) -> Any:
    """Power-law binary gas diffusivity :math:`D(T, P) = D_0 (T/T_0)^{1.5} (P_0/P)` [m^2/s].

    References
    ----------
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891;
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    d0 = _D0_JIAO[species] if d0_m2_per_s is None else d0_m2_per_s
    return d0 * ops.power(temperature_k / t_ref_k, exponent) * (p_ref_pa / pressure_pa)


def gas_diffusivity_fuller(
    species_a: str,
    species_b: str,
    temperature_k: Any,
    pressure_pa: Any,
) -> Any:
    """Fuller–Schettler–Giddings binary gas diffusivity [m^2/s].

    Equation
    --------
    .. math::
        D_{AB} = \\frac{1.013\\times 10^{-2}\\, T^{1.75} \\sqrt{1/M_A + 1/M_B}}
        {P \\left((\\Sigma v)_A^{1/3} + (\\Sigma v)_B^{1/3}\\right)^2}

    with :math:`P` in Pa and :math:`M` in g/mol, returning :math:`D_{AB}` in m^2/s.

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    ma = _MOLAR_MASS_G[species_a]
    mb = _MOLAR_MASS_G[species_b]
    va = _FULLER_VOL[species_a]
    vb = _FULLER_VOL[species_b]
    denom = (va ** (1.0 / 3.0) + vb ** (1.0 / 3.0)) ** 2
    num_coeff = 1.013e-2 * ((1.0 / ma + 1.0 / mb) ** 0.5) / denom
    return num_coeff * ops.power(temperature_k, 1.75) / pressure_pa


@register_correlation("gas.diffusivity.h2", "power_law")
def d_h2_power_law(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Power-law binary molecular diffusivity of H2 in anode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{H_2}}(T, P) = D_0 \left(\frac{T}{T_{\mathrm{ref}}}\right)^{1.5}
        \left(\frac{P_{\mathrm{ref}}}{P}\right)

    with :math:`D_0 = 1.055 \times 10^{-4}\ \mathrm{m^2/s}`,
    :math:`T_{\mathrm{ref}} = 353.15\ \mathrm{K}`, and
    :math:`P_{\mathrm{ref}} = 101325\ \mathrm{Pa}`.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the ideal-gas PEMFC regime (220 K to 400 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive; ideal-gas low-to-moderate pressure).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary H2 molecular diffusivity [m^2/s].

    References
    ----------
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891;
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    return gas_diffusivity_power_law("h2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.o2", "power_law")
def d_o2_power_law(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Power-law binary molecular diffusivity of O2 in cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{O_2}}(T, P) = D_0 \left(\frac{T}{T_{\mathrm{ref}}}\right)^{1.5}
        \left(\frac{P_{\mathrm{ref}}}{P}\right)

    with :math:`D_0 = 2.652 \times 10^{-5}\ \mathrm{m^2/s}`,
    :math:`T_{\mathrm{ref}} = 353.15\ \mathrm{K}`, and
    :math:`P_{\mathrm{ref}} = 101325\ \mathrm{Pa}`.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the ideal-gas PEMFC regime (220 K to 400 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive; ideal-gas low-to-moderate pressure).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary O2 molecular diffusivity [m^2/s].

    References
    ----------
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891;
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    return gas_diffusivity_power_law("o2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.n2", "power_law")
def d_n2_power_law(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Power-law binary molecular diffusivity of N2 in cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{N_2}}(T, P) = D_0 \left(\frac{T}{T_{\mathrm{ref}}}\right)^{1.5}
        \left(\frac{P_{\mathrm{ref}}}{P}\right)

    with :math:`D_0 = 2.652 \times 10^{-5}\ \mathrm{m^2/s}`,
    :math:`T_{\mathrm{ref}} = 353.15\ \mathrm{K}`, and
    :math:`P_{\mathrm{ref}} = 101325\ \mathrm{Pa}`.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the ideal-gas PEMFC regime (220 K to 400 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive; ideal-gas low-to-moderate pressure).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary N2 molecular diffusivity [m^2/s].

    References
    ----------
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891;
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    return gas_diffusivity_power_law("n2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.vapor", "power_law")
def d_vapor_power_law(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Power-law binary molecular diffusivity of water vapor in cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{H_2O}}(T, P) = D_0 \left(\frac{T}{T_{\mathrm{ref}}}\right)^{1.5}
        \left(\frac{P_{\mathrm{ref}}}{P}\right)

    with :math:`D_0 = 2.982 \times 10^{-5}\ \mathrm{m^2/s}`,
    :math:`T_{\mathrm{ref}} = 353.15\ \mathrm{K}`, and
    :math:`P_{\mathrm{ref}} = 101325\ \mathrm{Pa}`.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the ideal-gas PEMFC regime (220 K to 400 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive; ideal-gas low-to-moderate pressure).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary cathode water-vapor molecular diffusivity [m^2/s].

    References
    ----------
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891;
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788.
    """
    return gas_diffusivity_power_law("vapor", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.vapor_anode", "cathode_match")
def d_vapor_anode_cathode_match(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Anode water vapor diffusivity matching cathode ``gas.diffusivity.vapor``."""
    if params is not None and hasattr(params, "evaluate"):
        return params.evaluate("gas.diffusivity.vapor", temperature_k, pressure_pa, params)
    return gas_diffusivity_power_law("vapor", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.vapor_anode", "power_law")
def d_vapor_anode_power_law(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Binary H2O-H2 anode water vapor diffusivity with ``T_ref = 353.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law("vapor_anode", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.h2", "power_law_huo2019")
def d_h2_power_law_huo2019(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Huo et al. (2019) Table 3 H2 diffusivity with ``T_ref = 333.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law(
        "h2", temperature_k, pressure_pa, d0_m2_per_s=_D0_HUO_TABLE3["h2"], t_ref_k=_REF_T_DIFF_HUO
    )


@register_correlation("gas.diffusivity.o2", "power_law_huo2019")
def d_o2_power_law_huo2019(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Huo et al. (2019) Table 3 O2 diffusivity with ``T_ref = 333.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law(
        "o2", temperature_k, pressure_pa, d0_m2_per_s=_D0_HUO_TABLE3["o2"], t_ref_k=_REF_T_DIFF_HUO
    )


@register_correlation("gas.diffusivity.n2", "power_law_huo2019")
def d_n2_power_law_huo2019(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Huo et al. (2019) Table 3 N2 diffusivity with ``T_ref = 333.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law(
        "n2", temperature_k, pressure_pa, d0_m2_per_s=_D0_HUO_TABLE3["n2"], t_ref_k=_REF_T_DIFF_HUO
    )


@register_correlation("gas.diffusivity.vapor", "power_law_huo2019")
def d_vapor_power_law_huo2019(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    """Huo et al. (2019) Table 3 cathode water vapor diffusivity with ``T_ref = 333.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law(
        "vapor",
        temperature_k,
        pressure_pa,
        d0_m2_per_s=_D0_HUO_TABLE3["vapor"],
        t_ref_k=_REF_T_DIFF_HUO,
    )


@register_correlation("gas.diffusivity.vapor_anode", "power_law_huo2019")
def d_vapor_anode_power_law_huo2019(
    temperature_k: Any, pressure_pa: Any, params: Any = None
) -> Any:
    """Huo et al. (2019) Table 3 anode H2O-H2 vapor diffusivity with ``T_ref = 333.15 K`` [m^2/s]."""
    return gas_diffusivity_power_law(
        "vapor_anode",
        temperature_k,
        pressure_pa,
        d0_m2_per_s=_D0_HUO_TABLE3["vapor_anode"],
        t_ref_k=_REF_T_DIFF_HUO,
    )


@register_correlation("gas.diffusivity.h2", "fuller")
def d_h2_fuller(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Fuller–Schettler–Giddings binary diffusivity of H2 in H2–H2O anode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{H_2\text{-}H_2O}}(T, P) =
        \frac{1.013 \times 10^{-2}\, T^{1.75} \sqrt{1/M_{\mathrm{H_2}} + 1/M_{\mathrm{H_2O}}}}
        {P \left((\Sigma v)_{\mathrm{H_2}}^{1/3} + (\Sigma v)_{\mathrm{H_2O}}^{1/3}\right)^2}

    using atomic diffusion volumes :math:`(\Sigma v)_{\mathrm{H_2}} = 7.07\ \mathrm{cm^3/mol}`
    and :math:`(\Sigma v)_{\mathrm{H_2O}} = 12.7\ \mathrm{cm^3/mol}`, with molar masses
    in g/mol and pressure in Pa.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the low-to-moderate pressure gas regime (200 K to 1000 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary H2–H2O molecular diffusivity [m^2/s].

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    return gas_diffusivity_fuller("h2", "vapor", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.o2", "fuller")
def d_o2_fuller(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Fuller–Schettler–Giddings binary diffusivity of O2 in O2–N2 cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{O_2\text{-}N_2}}(T, P) =
        \frac{1.013 \times 10^{-2}\, T^{1.75} \sqrt{1/M_{\mathrm{O_2}} + 1/M_{\mathrm{N_2}}}}
        {P \left((\Sigma v)_{\mathrm{O_2}}^{1/3} + (\Sigma v)_{\mathrm{N_2}}^{1/3}\right)^2}

    using atomic diffusion volumes :math:`(\Sigma v)_{\mathrm{O_2}} = 16.6\ \mathrm{cm^3/mol}`
    and :math:`(\Sigma v)_{\mathrm{N_2}} = 17.9\ \mathrm{cm^3/mol}`, with molar masses
    in g/mol and pressure in Pa.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the low-to-moderate pressure gas regime (200 K to 1000 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary O2–N2 molecular diffusivity [m^2/s].

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    return gas_diffusivity_fuller("o2", "n2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.n2", "fuller")
def d_n2_fuller(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Fuller–Schettler–Giddings binary diffusivity of N2 in N2–O2 cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{N_2\text{-}O_2}}(T, P) =
        \frac{1.013 \times 10^{-2}\, T^{1.75} \sqrt{1/M_{\mathrm{N_2}} + 1/M_{\mathrm{O_2}}}}
        {P \left((\Sigma v)_{\mathrm{N_2}}^{1/3} + (\Sigma v)_{\mathrm{O_2}}^{1/3}\right)^2}

    using atomic diffusion volumes :math:`(\Sigma v)_{\mathrm{N_2}} = 17.9\ \mathrm{cm^3/mol}`
    and :math:`(\Sigma v)_{\mathrm{O_2}} = 16.6\ \mathrm{cm^3/mol}`, with molar masses
    in g/mol and pressure in Pa.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the low-to-moderate pressure gas regime (200 K to 1000 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary N2–O2 molecular diffusivity [m^2/s].

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    return gas_diffusivity_fuller("n2", "o2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.vapor", "fuller")
def d_vapor_fuller(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Fuller–Schettler–Giddings binary diffusivity of water vapor in H2O–N2 cathode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{H_2O\text{-}N_2}}(T, P) =
        \frac{1.013 \times 10^{-2}\, T^{1.75} \sqrt{1/M_{\mathrm{H_2O}} + 1/M_{\mathrm{N_2}}}}
        {P \left((\Sigma v)_{\mathrm{H_2O}}^{1/3} + (\Sigma v)_{\mathrm{N_2}}^{1/3}\right)^2}

    using atomic diffusion volumes :math:`(\Sigma v)_{\mathrm{H_2O}} = 12.7\ \mathrm{cm^3/mol}`
    and :math:`(\Sigma v)_{\mathrm{N_2}} = 17.9\ \mathrm{cm^3/mol}`, with molar masses
    in g/mol and pressure in Pa.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the low-to-moderate pressure gas regime (200 K to 1000 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary H2O–N2 molecular diffusivity [m^2/s].

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    return gas_diffusivity_fuller("vapor", "n2", temperature_k, pressure_pa)


@register_correlation("gas.diffusivity.vapor_anode", "fuller")
def d_vapor_anode_fuller(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
    r"""Fuller–Schettler–Giddings binary diffusivity of water vapor in H2O–H2 anode gas [m^2/s].

    Equation
    --------
    .. math::
        D_{\mathrm{H_2O\text{-}H_2}}(T, P) =
        \frac{1.013 \times 10^{-2}\, T^{1.75} \sqrt{1/M_{\mathrm{H_2O}} + 1/M_{\mathrm{H_2}}}}
        {P \left((\Sigma v)_{\mathrm{H_2O}}^{1/3} + (\Sigma v)_{\mathrm{H_2}}^{1/3}\right)^2}

    using atomic diffusion volumes :math:`(\Sigma v)_{\mathrm{H_2O}} = 12.7\ \mathrm{cm^3/mol}`
    and :math:`(\Sigma v)_{\mathrm{H_2}} = 7.07\ \mathrm{cm^3/mol}`, with molar masses
    in g/mol and pressure in Pa.

    Parameters
    ----------
    temperature_k : float, ndarray, or CasADi expression
        Gas temperature [K]. Valid in the low-to-moderate pressure gas regime (200 K to 1000 K).
    pressure_pa : float, ndarray, or CasADi expression
        Total gas pressure [Pa] (strictly positive).
    params : Any, optional
        Unused parameter bundle (accepted for uniform correlation signature).

    Returns
    -------
    float, ndarray, or CasADi expression
        Binary H2O–H2 molecular diffusivity [m^2/s].

    References
    ----------
    E. N. Fuller, P. D. Schettler, J. C. Giddings, *Ind. Eng. Chem.* 58 (1966) 18–27.
    """
    return gas_diffusivity_fuller("vapor", "h2", temperature_k, pressure_pa)


# ---------------------------------------------------------------------------
# Effective diffusivity factor & Knudsen (Bosanquet) correction
# ---------------------------------------------------------------------------


@register_correlation("gas.effective_diffusivity_factor", "bruggeman")
def effective_diffusivity_bruggeman(
    porosity: Any,
    s_l: Any,
    s_i: Any,
    r_pore_m: Any = None,
    params: Any = None,
    *,
    tau_porosity: float = 1.5,
    tau_sat: float = 1.5,
    eps_reg: float = 1e-6,
) -> Any:
    """Smooth Bruggeman effective gas diffusivity factor :math:`\\varepsilon^{1.5}(1-s_l-s_i)^{1.5}`.

    Uses ``smooth_pos`` for :math:`1 - s_l - s_i` to guarantee C2 derivatives near
    complete pore blockage.
    """
    open_frac = ops.smooth_pos(1.0 - s_l - s_i, eps_reg)
    return ops.power(porosity, tau_porosity) * ops.power(open_frac, tau_sat)


@register_correlation("gas.effective_diffusivity_factor", "percolation")
def effective_diffusivity_percolation(
    porosity: Any,
    s_l: Any,
    s_i: Any,
    r_pore_m: Any = None,
    params: Any = None,
    *,
    eps_perc: float = 0.08,
    exponent: float = 1.8,
    eps_reg: float = 1e-4,
) -> Any:
    """Percolation-threshold effective gas diffusivity factor (Tomadakis–Sotirchos form)."""
    eps_gas = porosity * ops.smooth_pos(1.0 - s_l - s_i, 1e-6)
    excess = ops.smooth_pos(eps_gas - eps_perc, eps_reg)
    return ops.power(excess / (1.0 - eps_perc), exponent)


def knudsen_diffusivity(
    r_pore_m: Any,
    temperature_k: Any,
    molar_mass_kg_per_mol: float,
) -> Any:
    """Knudsen diffusivity in a cylindrical pore :math:`D_{\\text{Kn}} = \\frac{2}{3} r_p \\sqrt{\\frac{8RT}{\\pi M}}` [m^2/s]."""
    return (
        (2.0 / 3.0)
        * r_pore_m
        * ops.sqrt((8.0 * R_GAS * temperature_k) / (3.141592653589793 * molar_mass_kg_per_mol))
    )


def bosanquet_diffusivity(
    d_mol: Any,
    r_pore_m: Any,
    temperature_k: Any,
    molar_mass_kg_per_mol: float,
) -> Any:
    """Bosanquet combined molecular + Knudsen diffusivity :math:`(D_{\\text{mol}}^{-1} + D_{\\text{Kn}}^{-1})^{-1}` [m^2/s]."""
    d_kn = knudsen_diffusivity(r_pore_m, temperature_k, molar_mass_kg_per_mol)
    return (d_mol * d_kn) / (d_mol + d_kn)


# ---------------------------------------------------------------------------
# Gas viscosity and gas relative permeability
# ---------------------------------------------------------------------------


@register_correlation("gas.viscosity", "constant")
def gas_viscosity_constant(
    temperature_k: Any = 273.15,
    y_species: Any = None,
    params: Any = None,
    *,
    mu_pa_s: float = 1.8e-5,
) -> Any:
    """Constant reference gas mixture dynamic viscosity [Pa*s]."""
    return mu_pa_s


@register_correlation("gas.viscosity", "sutherland")
def gas_viscosity_sutherland(
    temperature_k: Any,
    y_species: Any = None,
    params: Any = None,
    *,
    mu0_pa_s: float = 1.716e-5,
    t0_k: float = 273.15,
    sutherland_k: float = 110.4,
) -> Any:
    """Sutherland law for air/cathode gas dynamic viscosity [Pa*s]."""
    return (
        mu0_pa_s
        * ops.power(temperature_k / t0_k, 1.5)
        * (t0_k + sutherland_k)
        / (temperature_k + sutherland_k)
    )


@register_correlation("gas.rel_permeability", "cubic")
def gas_rel_permeability_cubic(
    s_l: Any,
    s_i: Any,
    params: Any = None,
    *,
    eps_reg: float = 1e-6,
) -> Any:
    """Smooth cubic gas relative permeability :math:`k_{rg} = (1 - s_l - s_i)^3`."""
    open_frac = ops.smooth_pos(1.0 - s_l - s_i, eps_reg)
    return open_frac * open_frac * open_frac


# ---------------------------------------------------------------------------
# Liquid (supercooled) & ice densities and dynamic viscosity
# ---------------------------------------------------------------------------


@register_correlation("water.density_liquid", "constant")
@register_correlation("water.density_liquid", "huo2019")
def water_density_liquid_constant(
    temperature_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    rho_kg_per_m3: float = 997.0,
) -> Any:
    """Liquid water mass density [kg/m^3] (Huo et al. 2019 constant 997 kg/m^3)."""
    return rho_kg_per_m3


@register_correlation("water.density_ice", "constant")
@register_correlation("water.density_ice", "huo2019")
def water_density_ice_constant(
    temperature_k: Any = T_MELT_WATER,
    params: Any = None,
    *,
    rho_kg_per_m3: float = 917.0,
) -> Any:
    """Ice Ih mass density [kg/m^3] (917 kg/m^3; ~8.7% freezing volume expansion)."""
    return rho_kg_per_m3


@register_correlation("water.viscosity_liquid", "vft_supercooled")
@register_correlation("water.viscosity_liquid", "huo2019")
def water_viscosity_vft(
    temperature_k: Any,
    params: Any = None,
    *,
    mu0_pa_s: float = 2.414e-5,
    b_log10_k: float = 247.8,
    t_vft_k: float = 140.0,
) -> Any:
    """Vogel–Fulcher–Tammann dynamic viscosity of liquid / supercooled water [Pa*s].

    Equation
    --------
    .. math::
        \\mu_l(T) = 2.414\\times 10^{-5} \\cdot 10^{247.8 / (T - 140.0)}

    Captures the sharp viscosity rise in the supercooled regime (1.00 mPa*s at
    293.15 K, 1.75 mPa*s at 273.15 K, 3.74 mPa*s at 253.15 K).

    References
    ----------
    T. Al-Shemmeri (2012); S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019).
    """
    denom = ops.smooth_pos(temperature_k - t_vft_k, 1.0)
    return mu0_pa_s * ops.power(10.0, b_log10_k / denom)


# ---------------------------------------------------------------------------
# Surface tension, capillary pressure, liquid relative permeability
# ---------------------------------------------------------------------------


@register_correlation("water.surface_tension", "linear_huo")
def water_surface_tension_huo(temperature_k: Any, params: Any = None) -> Any:
    """Liquid water surface tension [N/m] (Huo et al. 2019 / Jiao & Li 2009).

    .. math::
        \\sigma(T) = -1.676\\times 10^{-4} T + 0.1218
    """
    return -1.676e-4 * temperature_k + 0.1218


@register_correlation("capillary.pc_curve", "leverett_j")
def capillary_pressure_leverett(
    s_l: Any,
    s_i: Any,
    theta_rad: Any,
    porosity: Any,
    permeability_m2: Any,
    sigma_n_per_m: Any,
    params: Any = None,
    *,
    delta_ice: float = 1e-3,
) -> Any:
    """Smooth, strictly increasing liquid excess capillary pressure :math:`p_c = p_l - p_g` [Pa].

    Sign convention
    ---------------
    Defined as :math:`p_c = p_l - p_g`, which is **strictly increasing** with
    effective liquid saturation :math:`S_l = s_l / \\mathrm{smooth\\_pos}(1 - s_i, \\delta)`
    for both hydrophobic (:math:`\\theta > \\pi/2`, :math:`p_c > 0`) and
    hydrophilic (:math:`\\theta < \\pi/2`, :math:`p_c < 0`) porous media. With
    this convention, Darcy capillary flux :math:`N_l = -\\lambda_l \\nabla p_c`
    always transports liquid down the liquid-pressure gradient without inner
    root-finding.
    """
    avail = ops.smooth_pos(1.0 - s_i, delta_ice)
    s_eff = ops.clip(s_l / avail, 0.0, 1.0)
    cos_t = ops.cos(theta_rad)
    scale = sigma_n_per_m * ops.sqrt(porosity / permeability_m2)

    # Hydrophobic branch (cos_t < 0): p_l - p_g = (-cos_t) * scale * J(s_eff) > 0
    j_phob = s_eff * (1.417 + s_eff * (-2.120 + 1.263 * s_eff))
    # Hydrophilic branch (cos_t > 0): p_l - p_g = (-cos_t) * scale * J(1 - s_eff) < 0
    om = 1.0 - s_eff
    j_phil = om * (1.417 + om * (-2.120 + 1.263 * om))

    return ops.where(cos_t < 0.0, -cos_t * scale * j_phob, -cos_t * scale * j_phil)


@register_correlation("capillary.pc_curve", "van_genuchten")
def capillary_pressure_van_genuchten(
    s_l: Any,
    s_i: Any,
    theta_rad: Any,
    porosity: Any,
    permeability_m2: Any,
    sigma_n_per_m: Any,
    params: Any = None,
    *,
    p_entry_pa: float = 5000.0,
    n_vg: float = 3.0,
    delta_ice: float = 1e-3,
) -> Any:
    """Smooth van Genuchten liquid excess capillary pressure :math:`p_c = p_l - p_g` [Pa]."""
    avail = ops.smooth_pos(1.0 - s_i, delta_ice)
    s_eff = ops.clip(s_l / avail, 1e-4, 1.0 - 1e-4)
    m_vg = 1.0 - 1.0 / n_vg
    return p_entry_pa * ops.power(ops.power(1.0 - s_eff, -1.0 / m_vg) - 1.0, 1.0 / n_vg)


@register_correlation("capillary.k_rl", "cubic")
def liquid_rel_permeability_cubic(
    s_l: Any,
    s_i: Any = 0.0,
    params: Any = None,
    *,
    eps_reg: float = 1e-6,
) -> Any:
    """Smooth cubic liquid relative permeability :math:`k_{rl} = s_l^3`."""
    s_pos = ops.smooth_pos(s_l, eps_reg)
    return s_pos * s_pos * s_pos


# ---------------------------------------------------------------------------
# Ionomer water transport (diffusivity, lambda_eq, lambda_sat, drag)
# ---------------------------------------------------------------------------


def _ionomer_diff_branches(lam: Any, temperature_k: Any) -> tuple[Any, Any]:
    arrh = ops.exp(-2346.0 / temperature_k)
    left = 3.1e-7 * lam * (ops.exp(0.28 * lam) - 1.0) * arrh
    right = 4.17e-8 * lam * (161.0 * ops.exp(-lam) + 1.0) * arrh
    return left, right


@register_correlation("ionomer.diffusivity", "motupally_smooth")
@register_correlation("ionomer.diffusivity", "huo2019_smooth")
def ionomer_diffusivity_smooth(
    lam: Any,
    temperature_k: Any,
    params: Any = None,
    *,
    blend_half_width: float = 0.1,
) -> Any:
    """C2-regularized 2-branch ionomer water diffusivity [m^2/s] (Motupally 2000 / Jiao & Li 2009).

    Smoothly blends the two Motupally/Jiao–Li branches across
    :math:`\\lambda = 2 \\pm 0.1` via :func:`pemfrost.core.ops.smooth_blend`
    to eliminate the C0 jump at :math:`\\lambda = 2`.

    References
    ----------
    S. Motupally, A. J. Becker, J. W. Weidner, *J. Electrochem. Soc.* 147 (2000) 3171–3177;
    K. Jiao & X. Li, *Electrochim. Acta* 54 (2009) 6876–6891.
    """
    lam_pos = ops.smooth_pos(lam, 1e-4)
    left, right = _ionomer_diff_branches(lam_pos, temperature_k)
    return ops.smooth_blend(lam_pos, 2.0, blend_half_width, left, right)


@register_correlation("ionomer.diffusivity", "motupally_literal")
@register_correlation("ionomer.diffusivity", "huo2019_literal")
def ionomer_diffusivity_literal(
    lam: Any,
    temperature_k: Any,
    params: Any = None,
) -> Any:
    """Literal discontinuous 2-branch ionomer water diffusivity [m^2/s] (Motupally 2000 / Jiao & Li 2009).

    Retained as a non-default comparison option; flagged by
    :func:`pemfrost.diagnostics.lint_model` for its C0 jump at ``lam = 2``.
    """
    lam_pos = ops.maximum(lam, 0.0)
    left, right = _ionomer_diff_branches(lam_pos, temperature_k)
    return ops.where(lam_pos < 2.0, left, right)


def _huo2019_eq11_branches(lam: Any, temperature_k: Any) -> tuple[Any, Any, Any, Any]:
    """Four-branch ionomer diffusivity from Huo, Jiao & Park (2019) Eq. (11) / Ju et al. (2005)."""
    arrh = 1.0e-10 * ops.exp(2416.0 * (1.0 / 303.0 - 1.0 / temperature_k))
    b1 = 2.69266e-10 + 0.0 * lam
    b2 = arrh * (0.87 * (3.0 - lam) + 2.95 * (lam - 2.0))
    b3 = arrh * (2.9514 * (4.0 - lam) + 1.642454 * (lam - 3.0))
    poly4 = 2.563 + lam * (-0.33 + lam * (0.0264 - 0.000671 * lam))
    b4 = arrh * ops.smooth_pos(poly4, 1e-3)
    return b1, b2, b3, b4


@register_correlation("ionomer.diffusivity", "huo2019_eq11_smooth")
def ionomer_diffusivity_huo2019_eq11_smooth(
    lam: Any,
    temperature_k: Any,
    params: Any = None,
    *,
    blend_half_width: float = 0.1,
) -> Any:
    """C2-regularized 4-branch ionomer water diffusivity [m^2/s] (Huo, Jiao & Park 2019 Eq. 11).

    References
    ----------
    S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788, Eq. (11);
    H. Ju, C.-Y. Wang, S. Cleghorn, U. Beuscher, *J. Electrochem. Soc.* 152 (2005) A1645–A1653.
    """
    lam_pos = ops.smooth_pos(lam, 1e-4)
    b1, b2, b3, b4 = _huo2019_eq11_branches(lam_pos, temperature_k)
    m12 = ops.smooth_blend(lam_pos, 2.0, blend_half_width, b1, b2)
    m123 = ops.smooth_blend(lam_pos, 3.0, blend_half_width, m12, b3)
    return ops.smooth_blend(lam_pos, 4.0, blend_half_width, m123, b4)


@register_correlation("ionomer.diffusivity", "huo2019_eq11_literal")
def ionomer_diffusivity_huo2019_eq11_literal(
    lam: Any,
    temperature_k: Any,
    params: Any = None,
) -> Any:
    """Literal discontinuous 4-branch ionomer water diffusivity [m^2/s] (Huo, Jiao & Park 2019 Eq. 11).

    Retained as a non-default comparison option; flagged by
    :func:`pemfrost.diagnostics.lint_model` for its C0 jump at ``lam = 2``.
    """
    lam_pos = ops.maximum(lam, 0.0)
    b1, b2, b3, b4 = _huo2019_eq11_branches(lam_pos, temperature_k)
    return ops.where(
        lam_pos <= 2.0,
        b1,
        ops.where(lam_pos <= 3.0, b2, ops.where(lam_pos <= 4.0, b3, b4)),
    )


@register_correlation("ionomer.lambda_eq", "springer")
def ionomer_lambda_eq_springer(
    a_w: Any,
    temperature_k: Any = 303.15,
    params: Any = None,
    *,
    smooth_width: float = 0.02,
) -> Any:
    """Equilibrium ionomer water content :math:`\\lambda_{\\text{eq}}(a_w)` (Springer et al. 1991).

    Smoothly blended across :math:`a_w = 1` over ``smooth_width`` and capped
    smoothly near :math:`a_w = 3` (\\lambda = 16.8).
    """
    a_clamped = ops.clip(a_w, 0.0, 3.0)
    vapor_branch = 0.043 + a_clamped * (17.81 + a_clamped * (-39.85 + 36.0 * a_clamped))
    liquid_branch = 14.0 + 1.4 * (a_clamped - 1.0)
    return ops.smooth_blend(a_clamped, 1.0, smooth_width, vapor_branch, liquid_branch)


@register_correlation("ionomer.lambda_sat", "huo2019")
def ionomer_lambda_sat_huo(
    temperature_k: Any,
    params: Any = None,
    *,
    lam_min: float = 4.837,
    lam_above_zero: float = 14.0,
) -> Any:
    """Maximum unfrozen membrane water content :math:`\\lambda_{\\text{sat}}(T)` (Jiao & Li 2009 / Huo 2019).

    Equation
    --------
    .. math::
        \\lambda_{\\text{sat}}(T) = \\left(-1.304 + 0.01479 T - 3.594\\times 10^{-5} T^2\\right)^{-1}

    for :math:`T \\in [223.15, 273.15]` K, smoothly bounded at 4.837 below 223.15 K
    and transitioning smoothly to ``lam_above_zero`` above 273.15 K.
    """
    t_clamped = ops.clip(temperature_k, 223.15, 273.15)
    denom = -1.304 + 0.01479 * t_clamped - 3.594e-5 * t_clamped * t_clamped
    subzero = 1.0 / ops.maximum(denom, 1.0 / 25.0)
    low_blended = ops.smooth_blend(temperature_k, 223.15, 0.5, lam_min, subzero)
    return ops.smooth_blend(temperature_k, 273.15, 0.5, low_blended, lam_above_zero)


@register_correlation("ionomer.drag_coeff", "springer")
def ionomer_drag_springer(lam: Any, temperature_k: Any = 273.15, params: Any = None) -> Any:
    """Electro-osmotic drag coefficient :math:`n_d = 2.5 \\lambda / 22` (Springer et al. 1991)."""
    return (2.5 / 22.0) * ops.smooth_pos(lam, 1e-6)


# ---------------------------------------------------------------------------
# Ionomer proton conductivity [S/m]
# ---------------------------------------------------------------------------


@register_correlation("ionomer.proton_conductivity", "springer")
def ionomer_proton_conductivity_springer(
    lam: Any,
    temperature_k: Any,
    s_i: Any = 0.0,
    params: Any = None,
    *,
    ice_exponent: float = 0.0,
    min_prefactor: float = 1e-3,
) -> Any:
    """Ionomer proton conductivity :math:`\\kappa_m(\\lambda, T, s_i)` [S/m] (Springer et al. 1991).

    Equation
    --------
    .. math::
        \\kappa_m = (0.5139\\lambda - 0.326) \\exp\\left(1268\\left(\\frac{1}{303} - \\frac{1}{T}\\right)\\right) (1 - s_i)^{\\beta_i}

    Uses ``smooth_pos`` on the linear prefactor so proton conductivity stays
    strictly positive even at low hydration without hard clipping.
    """
    prefactor = ops.smooth_pos(0.5139 * lam - 0.326, min_prefactor)
    temp_factor = ops.exp(1268.0 * (1.0 / 303.0 - 1.0 / temperature_k))
    ice_factor = (
        1.0 if ice_exponent == 0.0 else ops.power(ops.smooth_pos(1.0 - s_i, 1e-6), ice_exponent)
    )
    return prefactor * temp_factor * ice_factor
