"""Global registries for physics correlations and presets."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from pemfrost.core.exceptions import RegistryError

F = TypeVar("F", bound=Callable[..., Any])

_CORRELATIONS: dict[tuple[str, str], Callable[..., Any]] = {}
_PRESETS: dict[str, Callable[..., Any]] = {}


def register_correlation(category: str, name: str) -> Callable[[F], F]:
    """Register a named physics correlation under ``(category, name)``."""
    cat_key = category.strip().lower()
    name_key = name.strip().lower()
    if not cat_key or not name_key:
        raise RegistryError("Correlation category and name must be non-empty.")

    def decorator(fn: F) -> F:
        _CORRELATIONS[(cat_key, name_key)] = fn
        return fn

    return decorator


def get_correlation(category: str, name: str) -> Callable[..., Any]:
    """Look up a registered correlation by ``(category, name)``."""
    key = (category.strip().lower(), name.strip().lower())
    if key not in _CORRELATIONS:
        available = sorted(n for c, n in _CORRELATIONS if c == key[0])
        raise RegistryError(
            f"Unknown correlation '{name}' in category '{category}'. Available: {available}"
        )
    return _CORRELATIONS[key]


def list_correlations(category: str | None = None) -> list[tuple[str, str]]:
    """Return sorted ``(category, name)`` pairs registered in the correlation registry."""
    if category is None:
        return sorted(_CORRELATIONS.keys())
    cat_key = category.strip().lower()
    return sorted(k for k in _CORRELATIONS if k[0] == cat_key)


def register_preset(name: str) -> Callable[[F], F]:
    """Register a preset factory under ``name``."""
    name_key = name.strip().lower()
    if not name_key:
        raise RegistryError("Preset name must be non-empty.")

    def decorator(fn: F) -> F:
        _PRESETS[name_key] = fn
        return fn

    return decorator


def get_preset(name: str) -> Callable[..., Any]:
    """Return the registered preset factory for ``name``."""
    key = name.strip().lower()
    if key not in _PRESETS:
        raise RegistryError(f"Unknown preset '{name}'. Available: {sorted(_PRESETS)}")
    return _PRESETS[key]


def list_presets() -> list[str]:
    """Return sorted names of all registered presets."""
    return sorted(_PRESETS)
