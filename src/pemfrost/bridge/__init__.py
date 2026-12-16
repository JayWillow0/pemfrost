"""One-way microscale-to-macroscale effective-property export and closure bridging."""

from __future__ import annotations

from pemfrost.bridge.table import (
    SCHEMA_VERSION,
    BridgeSourceMode,
    EffectivePropertyTable,
    pava_isotonic,
)
from pemfrost.bridge.upscaling import (
    DiffusivityBridgeMode,
    MacroClosureBundle,
    SaturationBasis,
    apply_bridge_to_params,
    homogenize_effective_properties,
    to_macro_closures,
)

__all__ = [
    "SCHEMA_VERSION",
    "BridgeSourceMode",
    "DiffusivityBridgeMode",
    "EffectivePropertyTable",
    "MacroClosureBundle",
    "SaturationBasis",
    "apply_bridge_to_params",
    "homogenize_effective_properties",
    "pava_isotonic",
    "to_macro_closures",
]
