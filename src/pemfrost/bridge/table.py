"""Serializable effective-property table for one-way microscale-to-macroscale upscaling.

Stores homogenized pore-network curves (effective gas diffusivity factor,
accessible Pt / ECSA availability, capillary pressure, and liquid relative
permeability) together with multi-realization uncertainty statistics, network
provenance metadata, and JSON persistence.

All stored physical quantities are strictly in SI units (m, s, kg, mol, K, Pa).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pemfrost.core.exceptions import ParameterError

BridgeSourceMode = Literal["mode_a", "mode_b"]
SCHEMA_VERSION = "1.0"


def pava_isotonic(
    y: np.ndarray,
    *,
    increasing: bool = True,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact L2-optimal monotone projection via Pool-Adjacent-Violators (PAVA).

    Parameters
    ----------
    y : ndarray
        1D array of raw observations.
    increasing : bool
        If ``True``, enforces ``y_out[i] <= y_out[i+1]``; otherwise enforces
        monotone non-increasing ``y_out[i] >= y_out[i+1]``.
    weights : ndarray, optional
        Positive sample weights (defaults to uniform weights).

    Returns
    -------
    ndarray
        Monotone-projected array of the same shape as ``y``.
    """
    vals = np.asarray(y, dtype=float)
    if vals.ndim != 1 or vals.size == 0:
        raise ParameterError("pava_isotonic requires a non-empty 1D array.")
    if not np.all(np.isfinite(vals)):
        raise ParameterError("pava_isotonic received non-finite values.")

    work = vals if increasing else -vals
    w = np.ones_like(work) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != work.shape or np.any(w <= 0.0) or not np.all(np.isfinite(w)):
        raise ParameterError("pava_isotonic weights must be strictly positive finite values.")

    # Stack of pooled blocks: [sum_wy, sum_w, count]
    blocks: list[list[float]] = []
    for yi, wi in zip(work, w, strict=True):
        blocks.append([float(wi * yi), float(wi), 1.0])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean:
                break
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
            blocks[-1][2] += b_last[2]

    out = np.empty_like(work)
    pos = 0
    for sum_wy, sum_w, cnt in blocks:
        n_c = int(round(cnt))
        out[pos : pos + n_c] = sum_wy / sum_w
        pos += n_c

    return out if increasing else -out


def _validate_1d_grid(
    name: str, arr: np.ndarray, *, strictly_increasing: bool = False
) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    if a.ndim != 1 or a.size < 2:
        raise ParameterError(f"{name} must be a 1D array with at least 2 points.")
    if not np.all(np.isfinite(a)):
        raise ParameterError(f"{name} contains non-finite values.")
    if strictly_increasing and np.any(np.diff(a) <= 0.0):
        raise ParameterError(f"{name} must be strictly increasing.")
    return a


@dataclass(frozen=True)
class EffectivePropertyTable:
    """Homogenized microscale effective-property curves for macroscale cold-start closures.

    Attributes
    ----------
    s_grid : ndarray
        Strictly increasing saturation coordinate in ``[0, 1]`` for gas diffusion
        and Pt/ECSA curves (typically catalyst-layer or global ice saturation).
    d_eff_factor_mean : ndarray
        Mean through-plane effective diffusivity factor ``D_eff,z(s) / D_mol`` [-].
    d_eff_factor_std : ndarray
        Realization standard deviation of ``D_eff,z(s) / D_mol`` [-].
    rel_d_eff_mean : ndarray
        Mean dry-normalized diffusivity attenuation ``D_eff,z(s) / D_eff,z(0)`` in ``[0, 1]``.
    ecsa_factor_mean : ndarray
        Mean accessible active Pt / ECSA ratio in ``[0, 1]``.
    ecsa_factor_std : ndarray
        Realization standard deviation of accessible Pt / ECSA ratio [-].
    percolating_gas_mean : ndarray
        Mean percolating open gas volume fraction in ``[0, 1]``.
    pc_sat_grid : ndarray
        Strictly increasing liquid saturation grid in ``[0, 1]`` for capillary pressure.
    pc_pa_mean : ndarray
        Mean capillary drainage pressure curve ``p_c(s_l)`` [Pa].
    pc_pa_std : ndarray
        Realization standard deviation of ``p_c(s_l)`` [Pa].
    k_rl_mean : ndarray
        Mean liquid relative permeability curve ``k_rl(s_l)`` on ``pc_sat_grid`` in ``[0, 1]``.
    reference_porosity : float
        Homogenized reference porosity of the microscale domain [-].
    temperature_k : float
        Reference temperature at which microscale homogenization was performed [K].
    pressure_pa : float
        Reference gas pressure [Pa].
    surface_tension_n_per_m : float
        Reference water surface tension at ``temperature_k`` [N/m].
    source_mode : {'mode_a', 'mode_b'}
        Whether curves were exported from quasi-static Mode A or dynamic Mode B.
    n_realizations : int
        Number of stochastic pore-network realizations aggregated.
    seeds : tuple[int, ...]
        Explicit random seeds of all realizations.
    geometry_hashes : tuple[str, ...]
        Content hashes of the underlying pore networks.
    """

    s_grid: np.ndarray
    d_eff_factor_mean: np.ndarray
    d_eff_factor_std: np.ndarray
    rel_d_eff_mean: np.ndarray
    ecsa_factor_mean: np.ndarray
    ecsa_factor_std: np.ndarray
    percolating_gas_mean: np.ndarray
    pc_sat_grid: np.ndarray
    pc_pa_mean: np.ndarray
    pc_pa_std: np.ndarray
    k_rl_mean: np.ndarray
    reference_porosity: float
    temperature_k: float
    pressure_pa: float
    surface_tension_n_per_m: float
    source_mode: BridgeSourceMode = "mode_a"
    n_realizations: int = 1
    seeds: tuple[int, ...] = (42,)
    geometry_hashes: tuple[str, ...] = ()
    mpl_breakthrough_pc_pa: float | None = None
    closures: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        s_grid = _validate_1d_grid("s_grid", self.s_grid, strictly_increasing=True)
        if float(s_grid[0]) < -1e-12 or float(s_grid[-1]) > 1.0 + 1e-12:
            raise ParameterError("s_grid values must lie within [0, 1].")
        n_s = s_grid.size

        for attr_name in (
            "d_eff_factor_mean",
            "d_eff_factor_std",
            "rel_d_eff_mean",
            "ecsa_factor_mean",
            "ecsa_factor_std",
            "percolating_gas_mean",
        ):
            arr = _validate_1d_grid(attr_name, getattr(self, attr_name))
            if arr.size != n_s:
                raise ParameterError(f"{attr_name} length {arr.size} must match s_grid ({n_s}).")
            if np.any(arr < -1e-12):
                raise ParameterError(f"{attr_name} must be non-negative.")
            object.__setattr__(self, attr_name, arr)

        pc_sat = _validate_1d_grid("pc_sat_grid", self.pc_sat_grid, strictly_increasing=True)
        if float(pc_sat[0]) < -1e-12 or float(pc_sat[-1]) > 1.0 + 1e-12:
            raise ParameterError("pc_sat_grid values must lie within [0, 1].")
        n_pc = pc_sat.size
        for attr_name in ("pc_pa_mean", "pc_pa_std", "k_rl_mean"):
            arr = _validate_1d_grid(attr_name, getattr(self, attr_name))
            if arr.size != n_pc:
                raise ParameterError(
                    f"{attr_name} length {arr.size} must match pc_sat_grid ({n_pc})."
                )
            object.__setattr__(self, attr_name, arr)
        if np.any(self.pc_pa_std < -1e-12) or np.any(self.k_rl_mean < -1e-12):
            raise ParameterError("pc_pa_std and k_rl_mean must be non-negative.")

        if not (0.0 < self.reference_porosity <= 1.0):
            raise ParameterError(
                f"reference_porosity must lie in (0, 1], got {self.reference_porosity}."
            )
        if (
            self.temperature_k <= 0.0
            or self.pressure_pa <= 0.0
            or self.surface_tension_n_per_m <= 0.0
        ):
            raise ParameterError(
                "temperature_k, pressure_pa, and surface_tension_n_per_m must be strictly positive."
            )
        if self.n_realizations < 1:
            raise ParameterError("n_realizations must be >= 1.")

        object.__setattr__(self, "s_grid", s_grid)
        object.__setattr__(self, "pc_sat_grid", pc_sat)

    def content_hash(self) -> str:
        """Deterministic SHA-256 digest of all tabulated curves and reference conditions."""
        h = hashlib.sha256()
        h.update(self.schema_version.encode("utf-8"))
        h.update(self.source_mode.encode("utf-8"))
        for arr in (
            self.s_grid,
            self.d_eff_factor_mean,
            self.rel_d_eff_mean,
            self.ecsa_factor_mean,
            self.percolating_gas_mean,
            self.pc_sat_grid,
            self.pc_pa_mean,
            self.k_rl_mean,
        ):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        h.update(
            f"{self.reference_porosity:.12e}:{self.temperature_k:.12e}:{self.pressure_pa:.12e}".encode()
        )
        return h.hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary with integrity hash."""
        return {
            "schema_version": self.schema_version,
            "content_hash": self.content_hash(),
            "source_mode": self.source_mode,
            "n_realizations": self.n_realizations,
            "seeds": list(self.seeds),
            "geometry_hashes": list(self.geometry_hashes),
            "reference_porosity": float(self.reference_porosity),
            "temperature_k": float(self.temperature_k),
            "pressure_pa": float(self.pressure_pa),
            "surface_tension_n_per_m": float(self.surface_tension_n_per_m),
            "mpl_breakthrough_pc_pa": (
                None if self.mpl_breakthrough_pc_pa is None else float(self.mpl_breakthrough_pc_pa)
            ),
            "closures": dict(self.closures),
            "metadata": dict(self.metadata),
            "curves": {
                "s_grid": self.s_grid.tolist(),
                "d_eff_factor_mean": self.d_eff_factor_mean.tolist(),
                "d_eff_factor_std": self.d_eff_factor_std.tolist(),
                "rel_d_eff_mean": self.rel_d_eff_mean.tolist(),
                "ecsa_factor_mean": self.ecsa_factor_mean.tolist(),
                "ecsa_factor_std": self.ecsa_factor_std.tolist(),
                "percolating_gas_mean": self.percolating_gas_mean.tolist(),
                "pc_sat_grid": self.pc_sat_grid.tolist(),
                "pc_pa_mean": self.pc_pa_mean.tolist(),
                "pc_pa_std": self.pc_pa_std.tolist(),
                "k_rl_mean": self.k_rl_mean.tolist(),
            },
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the effective-property table to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: str | Path) -> Path:
        """Write the table as a UTF-8 JSON file and return its path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EffectivePropertyTable:
        """Deserialize and validate an :class:`EffectivePropertyTable` from a dictionary."""
        if not isinstance(data, dict):
            raise ParameterError("EffectivePropertyTable JSON root must be an object.")
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ParameterError(
                f"Unsupported EffectivePropertyTable schema_version '{version}' (expected '{SCHEMA_VERSION}')."
            )
        curves = data.get("curves")
        if not isinstance(curves, dict):
            raise ParameterError("EffectivePropertyTable missing 'curves' object.")

        required_curve_keys = (
            "s_grid",
            "d_eff_factor_mean",
            "d_eff_factor_std",
            "rel_d_eff_mean",
            "ecsa_factor_mean",
            "ecsa_factor_std",
            "percolating_gas_mean",
            "pc_sat_grid",
            "pc_pa_mean",
            "pc_pa_std",
            "k_rl_mean",
        )
        for k in required_curve_keys:
            if k not in curves:
                raise ParameterError(f"EffectivePropertyTable missing curve '{k}'.")

        source_mode = data.get("source_mode", "mode_a")
        if source_mode not in ("mode_a", "mode_b"):
            raise ParameterError(f"Invalid source_mode '{source_mode}'.")

        table = cls(
            s_grid=np.asarray(curves["s_grid"], dtype=float),
            d_eff_factor_mean=np.asarray(curves["d_eff_factor_mean"], dtype=float),
            d_eff_factor_std=np.asarray(curves["d_eff_factor_std"], dtype=float),
            rel_d_eff_mean=np.asarray(curves["rel_d_eff_mean"], dtype=float),
            ecsa_factor_mean=np.asarray(curves["ecsa_factor_mean"], dtype=float),
            ecsa_factor_std=np.asarray(curves["ecsa_factor_std"], dtype=float),
            percolating_gas_mean=np.asarray(curves["percolating_gas_mean"], dtype=float),
            pc_sat_grid=np.asarray(curves["pc_sat_grid"], dtype=float),
            pc_pa_mean=np.asarray(curves["pc_pa_mean"], dtype=float),
            pc_pa_std=np.asarray(curves["pc_pa_std"], dtype=float),
            k_rl_mean=np.asarray(curves["k_rl_mean"], dtype=float),
            reference_porosity=float(data["reference_porosity"]),
            temperature_k=float(data["temperature_k"]),
            pressure_pa=float(data["pressure_pa"]),
            surface_tension_n_per_m=float(data["surface_tension_n_per_m"]),
            source_mode=source_mode,
            n_realizations=int(data["n_realizations"]),
            seeds=tuple(int(s) for s in data.get("seeds", ())),
            geometry_hashes=tuple(str(g) for g in data.get("geometry_hashes", ())),
            mpl_breakthrough_pc_pa=(
                None
                if data.get("mpl_breakthrough_pc_pa") is None
                else float(data["mpl_breakthrough_pc_pa"])
            ),
            closures=dict(data.get("closures", {})),
            metadata=dict(data.get("metadata", {})),
            schema_version=str(version),
        )
        expected_hash = data.get("content_hash")
        if expected_hash is not None and str(expected_hash) != table.content_hash():
            raise ParameterError(
                f"EffectivePropertyTable integrity hash mismatch: file has '{expected_hash}', "
                f"computed '{table.content_hash()}'."
            )
        return table

    @classmethod
    def from_json(cls, text: str) -> EffectivePropertyTable:
        """Deserialize and validate an :class:`EffectivePropertyTable` from a JSON string."""
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ParameterError(f"Invalid EffectivePropertyTable JSON: {exc}") from exc
        return cls.from_dict(payload)

    @classmethod
    def load(cls, path: str | Path) -> EffectivePropertyTable:
        """Load and validate an :class:`EffectivePropertyTable` from a JSON file."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
