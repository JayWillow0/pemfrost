"""Termination events and domain guards with explicit classification.

Strictly separates ``physical`` events (voltage cutoff, pore blockage, thermal
startup) from ``domain_guard`` events and ``numerical`` solver outcomes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

EventClassification = Literal["physical", "domain_guard"]


@dataclass(frozen=True)
class EventSpec:
    """Scalar zero-crossing event indicator ``g(diagnostics) <= 0`` triggers termination."""

    name: str
    classification: EventClassification
    description: str
    indicator: Callable[[dict[str, Any]], float]
    terminal: bool = True


def default_events(
    *,
    voltage_cutoff_v: float = 0.30,
    pore_blockage_sat: float = 0.98,
    pore_overflow_sat: float = 1.0,
    stop_on_startup: bool = False,
    t_min_k: float = 210.0,
    t_max_k: float = 380.0,
    p_min_pa: float = 1.0e4,
    p_max_pa: float = 2.0e6,
) -> list[EventSpec]:
    """Return the standard cold-start physical events and domain guards."""
    events: list[EventSpec] = [
        EventSpec(
            name="voltage_cutoff",
            classification="physical",
            description=f"Cell voltage dropped to {voltage_cutoff_v:.3f} V.",
            indicator=lambda d: float(d["voltage_v"] - voltage_cutoff_v),
            terminal=True,
        ),
        EventSpec(
            name="pore_blockage",
            classification="physical",
            description=f"Cathode CL total pore saturation (s_i + s_l) reached {pore_blockage_sat:.3f}.",
            indicator=lambda d: float(pore_blockage_sat - d["max_ccl_total_sat"]),
            terminal=True,
        ),
        EventSpec(
            name="startup_success",
            classification="physical",
            description="Minimum catalyst-layer temperature rose above 273.15 K.",
            indicator=lambda d: float(273.15 - d["min_cl_temp_k"]),
            terminal=stop_on_startup,
        ),
        EventSpec(
            name="domain_guard_pore_overflow",
            classification="domain_guard",
            description=(
                f"Total pore saturation (s_i + s_l) exceeded physical void limit {pore_overflow_sat:.3f}."
            ),
            indicator=lambda d: float(pore_overflow_sat - d["max_total_sat"]),
            terminal=True,
        ),
        EventSpec(
            name="domain_guard_temp_low",
            classification="domain_guard",
            description=f"Temperature dropped below lower physical guard {t_min_k:.1f} K.",
            indicator=lambda d: float(d["min_temp_k"] - t_min_k),
            terminal=True,
        ),
        EventSpec(
            name="domain_guard_temp_high",
            classification="domain_guard",
            description=f"Temperature exceeded upper physical guard {t_max_k:.1f} K.",
            indicator=lambda d: float(t_max_k - d["max_temp_k"]),
            terminal=True,
        ),
        EventSpec(
            name="domain_guard_pressure_low",
            classification="domain_guard",
            description=f"Gas pressure dropped below lower guard {p_min_pa:.0f} Pa.",
            indicator=lambda d: float(d["min_pressure_pa"] - p_min_pa),
            terminal=True,
        ),
        EventSpec(
            name="domain_guard_pressure_high",
            classification="domain_guard",
            description=f"Gas pressure exceeded upper guard {p_max_pa:.0f} Pa.",
            indicator=lambda d: float(p_max_pa - d["max_pressure_pa"]),
            terminal=True,
        ),
    ]
    return events
