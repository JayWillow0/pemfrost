"""Reproducibility manifest and result containers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pemfrost import __version__

TerminationClassification = Literal["physical", "domain_guard", "numerical"]


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def array_sha256(arr: np.ndarray) -> str:
    """Compute SHA-256 digest of a NumPy array's values and shape."""
    h = hashlib.sha256()
    contiguous = np.ascontiguousarray(arr)
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


@lru_cache(maxsize=1)
def compute_source_hash() -> str:
    """Compute a deterministic SHA-256 digest over all installed ``pemfrost`` Python sources."""
    pkg_root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for py_path in sorted(pkg_root.rglob("*.py")):
        rel_posix = py_path.relative_to(pkg_root).as_posix()
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(py_path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


@dataclass(frozen=True)
class RunManifest:
    """Full provenance record attached to every pemfrost simulation result."""

    pemfrost_version: str
    model_protocol: str
    python_version: str
    platform_info: str
    dependencies: dict[str, str]
    resolved_parameters: dict[str, Any]
    closures: dict[str, Any]
    solver_options: dict[str, Any]
    config_hash: str
    source_hash: str = ""
    seed: int | None = None
    calibration_status: str = "direct_prediction"
    output_hashes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        model_protocol: str,
        resolved_parameters: dict[str, Any],
        closures: dict[str, Any],
        solver_options: dict[str, Any],
        config_hash: str,
        source_hash: str | None = None,
        seed: int | None = None,
        calibration_status: str = "direct_prediction",
        output_hashes: dict[str, str] | None = None,
    ) -> RunManifest:
        """Construct a :class:`RunManifest` populated with runtime environment versions."""
        deps = {
            pkg: _pkg_version(pkg)
            for pkg in ("numpy", "scipy", "casadi", "networkx", "matplotlib", "pyvista")
        }
        return cls(
            pemfrost_version=__version__,
            model_protocol=model_protocol,
            python_version=sys.version.split()[0],
            platform_info=f"{platform.system()}-{platform.machine()}",
            dependencies=deps,
            resolved_parameters=resolved_parameters,
            closures=closures,
            solver_options=solver_options,
            config_hash=config_hash,
            source_hash=compute_source_hash() if source_hash is None else source_hash,
            seed=seed,
            calibration_status=calibration_status,
            output_hashes=dict(output_hashes or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the run manifest to a plain dictionary."""
        return {
            "pemfrost_version": self.pemfrost_version,
            "model_protocol": self.model_protocol,
            "python_version": self.python_version,
            "platform_info": self.platform_info,
            "dependencies": dict(self.dependencies),
            "resolved_parameters": self.resolved_parameters,
            "closures": self.closures,
            "solver_options": self.solver_options,
            "config_hash": self.config_hash,
            "source_hash": self.source_hash,
            "seed": self.seed,
            "calibration_status": self.calibration_status,
            "output_hashes": dict(self.output_hashes),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the run manifest to a deterministic pretty-printed JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


@dataclass(frozen=True)
class TerminationInfo:
    """Explicit classification of why a simulation stopped.

    Strictly separates numerical outcomes (step failure, budget exhaustion) from
    physical events (voltage cutoff, pore blockage, thermal startup) and
    validity-domain guard triggers.
    """

    status: str
    classification: TerminationClassification
    event_name: str | None
    time_s: float
    message: str


@dataclass(frozen=True)
class BudgetReport:
    """Conservation audit report attached to every macro simulation."""

    water_rel_residual: float
    species_rel_residuals: dict[str, float]
    energy_rel_residual: float
    charge_rel_residual: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationResult:
    """Standard container for macroscale time-series simulation outputs."""

    times_s: np.ndarray
    x_centers_m: np.ndarray
    fields: dict[str, np.ndarray]  # name -> shape (nt, n_cells_on_domain)
    scalars: dict[str, np.ndarray]  # name -> shape (nt,)
    termination: TerminationInfo
    budget: BudgetReport
    manifest: RunManifest
    wall_time_s: float
    convergence: str = "not_established_by_single_run"
