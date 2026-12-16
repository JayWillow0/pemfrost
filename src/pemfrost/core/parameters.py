"""Schema-validated, four-form ParameterSet for pemfrost.

Every parameter declares its canonical SI unit, admissible bounds, and
literature/assumption provenance, and accepts four uniform input forms:

1. Constant numeric scalar (``int``/``float``), validated against ``bounds``.
2. Named registered model (``str``), resolved via :mod:`pemfrost.core.registry`.
3. User callable expression using :mod:`pemfrost.core.ops`.
4. Tabulated curve (:class:`Tabulated1D` or :class:`Tabulated2D`).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pemfrost.core.exceptions import BoundsError, ParameterError
from pemfrost.core.registry import get_correlation
from pemfrost.core.tabulated import Tabulated1D, Tabulated2D

ParameterValue = (
    float
    | int
    | str
    | bool
    | tuple[Any, ...]
    | dict[str, Any]
    | Callable[..., Any]
    | Tabulated1D
    | Tabulated2D
)


@dataclass(frozen=True)
class ParameterSpec:
    """Metadata schema for a single parameter or extension point."""

    key: str
    unit: str
    description: str
    default: ParameterValue
    bounds: tuple[float | None, float | None] = (None, None)
    source: str = "assumption"
    tag: str = "shared"  # "shared" | "macro" | "micro"
    category: str | None = None  # correlation registry category when named models are accepted

    def validate(self, value: ParameterValue) -> ParameterValue:
        """Validate ``value`` against the schema type and numeric bounds."""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            fval = float(value)
            if not math.isfinite(fval):
                raise BoundsError(f"Parameter '{self.key}' must be finite, got {value}.")
            low, high = self.bounds
            if low is not None and fval < low:
                raise BoundsError(
                    f"Parameter '{self.key}' = {fval} {self.unit} violates lower bound {low}."
                )
            if high is not None and fval > high:
                raise BoundsError(
                    f"Parameter '{self.key}' = {fval} {self.unit} violates upper bound {high}."
                )
            return fval
        if isinstance(value, str):
            if self.category is not None:
                # Verify named correlation exists at assignment time
                get_correlation(self.category, value)
            return value
        if isinstance(value, (Tabulated1D, Tabulated2D)):
            return value
        if callable(value):
            return value
        if isinstance(value, (tuple, dict)):
            return value
        raise ParameterError(
            f"Unsupported value type {type(value).__name__} for parameter '{self.key}'."
        )


def _serialize_value_for_manifest(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if isinstance(value, tuple):
        return [_serialize_value_for_manifest(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialize_value_for_manifest(v) for k, v in sorted(value.items())}
    if isinstance(value, (Tabulated1D, Tabulated2D)):
        return {
            "type": type(value).__name__,
            "name": value.name,
            "interp": value.interp,
            "hash": value.content_hash(),
        }
    if callable(value):
        mod = getattr(value, "__module__", "<unknown>")
        qual = getattr(value, "__qualname__", repr(value))
        try:
            src = inspect.getsource(value)
            src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
        except (OSError, TypeError):
            src_hash = "unavailable"
        return {"type": "callable", "qualname": f"{mod}.{qual}", "source_hash": src_hash}
    return repr(value)


class ParameterSet(Mapping[str, ParameterValue]):
    """Immutable mapping of parameter keys to validated four-form values."""

    def __init__(
        self,
        specs: Mapping[str, ParameterSpec],
        values: Mapping[str, ParameterValue] | None = None,
        sources: Mapping[str, str] | None = None,
    ) -> None:
        self._specs: dict[str, ParameterSpec] = dict(specs)
        self._values: dict[str, ParameterValue] = {}
        self._sources: dict[str, str] = {}

        for key, spec in self._specs.items():
            raw = spec.default if (values is None or key not in values) else values[key]
            self._values[key] = spec.validate(raw)
            self._sources[key] = (
                sources[key] if (sources is not None and key in sources) else spec.source
            )

        if values is not None:
            unknown = set(values.keys()) - set(self._specs.keys())
            if unknown:
                raise ParameterError(f"Unknown parameter keys: {sorted(unknown)}")

    def __getitem__(self, key: str) -> ParameterValue:
        if key not in self._values:
            raise ParameterError(f"Unknown parameter key '{key}'.")
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def spec(self, key: str) -> ParameterSpec:
        """Return the :class:`ParameterSpec` for ``key``."""
        if key not in self._specs:
            raise ParameterError(f"Unknown parameter key '{key}'.")
        return self._specs[key]

    @property
    def specs(self) -> Mapping[str, ParameterSpec]:
        """Read-only view of parameter specifications."""
        return self._specs

    def source(self, key: str) -> str:
        """Return the provenance/citation string for ``key``."""
        if key not in self._sources:
            raise ParameterError(f"Unknown parameter key '{key}'.")
        return self._sources[key]

    def with_overrides(
        self,
        overrides: Mapping[str, ParameterValue],
        sources: Mapping[str, str] | None = None,
    ) -> ParameterSet:
        """Return a new :class:`ParameterSet` with validated overrides applied."""
        merged_vals = dict(self._values)
        merged_vals.update(overrides)
        merged_sources = dict(self._sources)
        for k in overrides:
            merged_sources[k] = (
                sources[k] if (sources is not None and k in sources) else "user_override"
            )
        return ParameterSet(self._specs, merged_vals, merged_sources)

    def get_constant(self, key: str) -> float:
        """Return a numeric scalar value for ``key``, raising if non-numeric."""
        val = self[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ParameterError(
                f"Expected numeric constant for '{key}', got {type(val).__name__}."
            )
        return float(val)

    def resolve(self, key: str) -> Any:
        """Resolve named correlations to callables; return other forms directly."""
        val = self[key]
        spec = self._specs[key]
        if isinstance(val, str) and spec.category is not None:
            return get_correlation(spec.category, val)
        return val

    def evaluate(self, key: str, *args: Any, **kwargs: Any) -> Any:
        """Uniformly evaluate any of the 4 parameter forms for ``key``."""
        resolved = self.resolve(key)
        if isinstance(resolved, (Tabulated1D, Tabulated2D)):
            return resolved(*args)
        if callable(resolved):
            return resolved(*args, **kwargs)
        return resolved

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize all resolved parameters with SI units and source provenance."""
        return {
            key: {
                "value": _serialize_value_for_manifest(self._values[key]),
                "unit": self._specs[key].unit,
                "source": self._sources[key],
                "tag": self._specs[key].tag,
            }
            for key in sorted(self._specs)
        }

    def config_hash(self) -> str:
        """Return deterministic SHA-256 hash of resolved parameter values."""
        payload = json.dumps(self.to_manifest_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
