"""1D through-plane MEA cold-start DAE modeling (CasADi + SUNDIALS IDAS)."""

from __future__ import annotations

from pemfrost.macro.events import EventSpec, default_events
from pemfrost.macro.geometry import LayerSpec, LayerStack
from pemfrost.macro.model import MacroModel, SystemEvaluation
from pemfrost.macro.protocols import (
    CallableProtocol,
    ConstantCurrent,
    ConstantPower,
    ConstantVoltage,
    OperatingProtocol,
    PiecewiseProfile,
)
from pemfrost.macro.solver import ExternalCellFieldSpec, MacroSolver, SolverOptions, solve_macro
from pemfrost.macro.state import FieldSlice, StateRegistry

__all__ = [
    "CallableProtocol",
    "ConstantCurrent",
    "ConstantPower",
    "ConstantVoltage",
    "EventSpec",
    "ExternalCellFieldSpec",
    "FieldSlice",
    "LayerSpec",
    "LayerStack",
    "MacroModel",
    "MacroSolver",
    "OperatingProtocol",
    "PiecewiseProfile",
    "SolverOptions",
    "StateRegistry",
    "SystemEvaluation",
    "default_events",
    "solve_macro",
]
