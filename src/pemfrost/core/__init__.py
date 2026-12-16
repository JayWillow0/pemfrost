"""Core infrastructure for pemfrost (NumPy/SciPy only)."""

from __future__ import annotations

from pemfrost.core import ops
from pemfrost.core.exceptions import (
    BoundsError,
    ConservationError,
    DomainGuardError,
    OptionalDependencyError,
    ParameterError,
    PemfrostError,
    RegistryError,
    SolverConvergenceError,
)
from pemfrost.core.manifest import (
    BudgetReport,
    RunManifest,
    SimulationResult,
    TerminationClassification,
    TerminationInfo,
    array_sha256,
)
from pemfrost.core.parameters import ParameterSet, ParameterSpec, ParameterValue
from pemfrost.core.registry import (
    get_correlation,
    get_preset,
    list_correlations,
    list_presets,
    register_correlation,
    register_preset,
)
from pemfrost.core.tabulated import Tabulated1D, Tabulated2D

__all__ = [
    "BoundsError",
    "BudgetReport",
    "ConservationError",
    "DomainGuardError",
    "OptionalDependencyError",
    "ParameterError",
    "ParameterSet",
    "ParameterSpec",
    "ParameterValue",
    "PemfrostError",
    "RegistryError",
    "RunManifest",
    "SimulationResult",
    "SolverConvergenceError",
    "Tabulated1D",
    "Tabulated2D",
    "TerminationClassification",
    "TerminationInfo",
    "array_sha256",
    "get_correlation",
    "get_preset",
    "list_correlations",
    "list_presets",
    "ops",
    "register_correlation",
    "register_preset",
]
