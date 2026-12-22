"""Out-of-the-box versioned presets for pemfrost."""

from __future__ import annotations

from pemfrost.presets.macro_presets import (
    Preset,
    list_presets,
    load_preset,
    preset_huo2019,
    preset_huo2019_calibrated,
    preset_huo2019_literal,
    preset_standard,
    preset_standard_calibrated,
    preset_standard_literal,
    preset_tajiri2007_minus20c_calibrated,
    preset_tajiri2007_supercooled,
)
from pemfrost.presets.schema import build_default_specs

__all__ = [
    "Preset",
    "build_default_specs",
    "list_presets",
    "load_preset",
    "preset_huo2019",
    "preset_huo2019_calibrated",
    "preset_huo2019_literal",
    "preset_standard",
    "preset_standard_calibrated",
    "preset_standard_literal",
    "preset_tajiri2007_minus20c_calibrated",
    "preset_tajiri2007_supercooled",
]
