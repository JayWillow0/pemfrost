"""Operating load protocols for 1D macro cold-start simulations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pemfrost.core import ops
from pemfrost.core.exceptions import ParameterError

ProtocolMode = Literal["current", "voltage", "power"]


class OperatingProtocol:
    """Base interface for macroscale load protocols."""

    mode: ProtocolMode

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Evaluate the load setpoint at ``time_s`` [s] in canonical SI units."""
        raise NotImplementedError

    def description(self) -> str:
        """Return a human-readable summary string for this protocol."""
        return repr(self)


@dataclass(frozen=True)
class ConstantCurrent(OperatingProtocol):
    """Galvanostatic protocol enforcing constant load current density [A/m^2]."""

    current_density_a_per_m2: float = 1000.0
    mode: ProtocolMode = "current"

    def __post_init__(self) -> None:
        if self.current_density_a_per_m2 < 0.0:
            raise ParameterError("current_density_a_per_m2 must be >= 0.")

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Return the constant current density setpoint [A/m^2]."""
        return float(self.current_density_a_per_m2)


@dataclass(frozen=True)
class ConstantVoltage(OperatingProtocol):
    """Potentiostatic protocol enforcing constant terminal voltage [V]."""

    voltage_v: float = 0.65
    mode: ProtocolMode = "voltage"

    def __post_init__(self) -> None:
        if not (0.0 < self.voltage_v < 1.5):
            raise ParameterError("voltage_v must be in (0, 1.5) V.")

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Return the constant cell terminal voltage setpoint [V]."""
        return float(self.voltage_v)


@dataclass(frozen=True)
class ConstantPower(OperatingProtocol):
    """Constant power-density protocol enforcing ``V_cell * I_load = P`` [W/m^2]."""

    power_density_w_per_m2: float = 600.0
    mode: ProtocolMode = "power"

    def __post_init__(self) -> None:
        if self.power_density_w_per_m2 <= 0.0:
            raise ParameterError("power_density_w_per_m2 must be > 0.")

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Return the constant electrical power density setpoint [W/m^2]."""
        return float(self.power_density_w_per_m2)


@dataclass(frozen=True)
class PiecewiseProfile(OperatingProtocol):
    """Smoothly ramped or piecewise-linear time profile for current or voltage."""

    times_s: tuple[float, ...]
    values: tuple[float, ...]
    mode: ProtocolMode = "current"

    def __post_init__(self) -> None:
        if len(self.times_s) < 2 or len(self.times_s) != len(self.values):
            raise ParameterError("PiecewiseProfile requires >= 2 matching (times_s, values) pairs.")
        if np.any(np.diff(self.times_s) <= 0.0):
            raise ParameterError("PiecewiseProfile times_s must be strictly increasing.")

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Evaluate the piecewise-linear load profile at ``time_s`` [s]."""
        # Piecewise linear interpolation compatible with both NumPy and CasADi
        expr: Any = float(self.values[-1])
        for i in range(len(self.times_s) - 2, -1, -1):
            t0, t1 = float(self.times_s[i]), float(self.times_s[i + 1])
            v0, v1 = float(self.values[i]), float(self.values[i + 1])
            seg = v0 + (v1 - v0) * ops.clip((time_s - t0) / (t1 - t0), 0.0, 1.0)
            expr = ops.where(time_s <= t1, seg, expr)
        return expr


@dataclass(frozen=True)
class CallableProtocol(OperatingProtocol):
    """User-defined callable protocol ``fn(time_s, state)`` using :mod:`pemfrost.core.ops`."""

    fn: Callable[[Any, dict[str, Any] | None], Any]
    mode: ProtocolMode = "current"
    label: str | None = None

    def evaluate(self, time_s: Any, state: dict[str, Any] | None = None) -> Any:
        """Invoke the user-supplied callable protocol at ``time_s`` [s]."""
        return self.fn(time_s, state)

    def description(self) -> str:
        """Return a deterministic description without Python object memory addresses."""
        if self.label is not None:
            return f"CallableProtocol(label={self.label!r}, mode={self.mode!r})"
        fn_name = getattr(self.fn, "__qualname__", type(self.fn).__name__)
        return f"CallableProtocol(fn={fn_name!r}, mode={self.mode!r})"
