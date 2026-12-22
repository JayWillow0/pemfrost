"""Thermal conductivity and reaction entropy closures."""

from __future__ import annotations

from typing import Any

from pemfrost.core import ops
from pemfrost.core.registry import register_correlation
from pemfrost.physics.constants import K_GAS_AIR_REF, K_ICE_REF, K_LIQUID_WATER_REF


@register_correlation("thermal.effective_conductivity", "dry_constant")
def thermal_conductivity_dry(
    k_dry: Any,
    porosity: Any = 0.0,
    s_l: Any = 0.0,
    s_i: Any = 0.0,
    temperature_k: Any = 273.15,
    params: Any = None,
) -> Any:
    """Dry constant effective thermal conductivity [W/(m*K)] (Huo 2019 compatibility)."""
    return k_dry


@register_correlation("thermal.effective_conductivity", "volume_mixture")
def thermal_conductivity_volume_mixture(
    k_dry: Any,
    porosity: Any,
    s_l: Any,
    s_i: Any,
    temperature_k: Any = 273.15,
    params: Any = None,
    *,
    k_ice: float = K_ICE_REF,
    k_liquid: float = K_LIQUID_WATER_REF,
    k_gas: float = K_GAS_AIR_REF,
) -> Any:
    """Volume-weighted ice/liquid/gas thermal conductivity enhancement over dry porous layer [W/(m*K)].

    Reduces identically to ``k_dry`` when ``s_l = s_i = 0`` and uses C2 zero-exact
    smooth saturation clamping over ``[0, 1]`` to avoid derivative kinks at ``s = 0``.
    """
    s_l_c = ops.smooth_relu(s_l, 1e-4) - ops.smooth_relu(s_l - 1.0, 1e-4)
    s_i_c = ops.smooth_relu(s_i, 1e-4) - ops.smooth_relu(s_i - 1.0, 1e-4)
    return k_dry + porosity * (s_i_c * (k_ice - k_gas) + s_l_c * (k_liquid - k_gas))


@register_correlation("thermal.reaction_entropy", "constant")
def reaction_entropy_constant(
    temperature_k: Any = 273.15,
    params: Any = None,
    *,
    ds_j_per_mol_k: float = -163.34,
) -> Any:
    """Overall H2 + 1/2 O2 -> H2O(l) reaction entropy [J/(mol*K)]."""
    return ds_j_per_mol_k
