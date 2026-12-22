"""Offline and online microscale-to-macroscale coupling utilities."""

from __future__ import annotations

from pemfrost.bridge.online_coupler import (
    OnlineCoupledResult,
    OnlineCouplingConfig,
    OnlineCouplingMode,
    OnlineMacroMicroCoupler,
    SpatialSliceMap,
    ZeroIceCalibrationMode,
    build_spatial_slice_map,
    run_online_coupled_cold_start,
)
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
    "OnlineCoupledResult",
    "OnlineCouplingConfig",
    "OnlineCouplingMode",
    "OnlineMacroMicroCoupler",
    "SaturationBasis",
    "SpatialSliceMap",
    "ZeroIceCalibrationMode",
    "apply_bridge_to_params",
    "build_spatial_slice_map",
    "homogenize_effective_properties",
    "pava_isotonic",
    "run_online_coupled_cold_start",
    "to_macro_closures",
]
