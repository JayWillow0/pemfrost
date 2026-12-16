"""Pointwise, topology-free physical constitutive library for pemfrost.

Importing this package registers all built-in thermodynamic, phase-change,
transport, electrochemical, and thermal correlations in
:mod:`pemfrost.core.registry`.
"""

from __future__ import annotations

from pemfrost.physics import constants, electrochem, phase_change, thermal, thermo, transport
from pemfrost.physics.phase_change import PhaseChangeEdge, PhaseChangeGraph

__all__ = [
    "PhaseChangeEdge",
    "PhaseChangeGraph",
    "constants",
    "electrochem",
    "phase_change",
    "thermal",
    "thermo",
    "transport",
]
