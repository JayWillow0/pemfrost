"""Typed exceptions for pemfrost.

All abnormal parameter, conservation, domain-validity, and solver conditions
raise a typed subclass of :class:`PemfrostError` rather than silently clipping
states or falling back to default values.
"""

from __future__ import annotations


class PemfrostError(Exception):
    """Base exception for all pemfrost errors."""


class ParameterError(PemfrostError):
    """Raised when a parameter key, input form, or definition is invalid."""


class BoundsError(ParameterError):
    """Raised when a numeric parameter violates its admissible bounds."""


class RegistryError(PemfrostError):
    """Raised when a correlation or preset lookup/registration fails."""


class SolverConvergenceError(PemfrostError):
    """Raised when an algebraic initialization or DAE integration step fails."""


class DomainGuardError(PemfrostError):
    """Raised when a state leaves its physical validity domain."""


class ConservationError(PemfrostError):
    """Raised when a mandatory conservation identity is violated."""


class OptionalDependencyError(PemfrostError):
    """Raised when an optional extra (e.g. ``[macro]``) is not installed."""
