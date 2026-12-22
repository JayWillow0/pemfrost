"""Literature cold-start benchmarks and reproducible ablation studies."""

from __future__ import annotations

from pemfrost.benchmarks.ablation import (
    AblationCaseResult,
    GridStudyLevel,
    run_grid_convergence_study,
    run_macro_ablation_suite,
)
from pemfrost.benchmarks.huo2019_tajiri2007 import (
    HUO2019_FIG4A_LAM34_MODEL,
    HUO2019_FIG5A_LAM29_MODEL,
    TAJIRI2007_FIG9_LAM29_EXP,
    TAJIRI2007_FIG9_LAM34_EXP,
    BenchmarkComparisonResult,
    DigitizedReferenceCurve,
    run_huo2019_tajiri2007_benchmark,
)

__all__ = [
    "HUO2019_FIG4A_LAM34_MODEL",
    "HUO2019_FIG5A_LAM29_MODEL",
    "TAJIRI2007_FIG9_LAM29_EXP",
    "TAJIRI2007_FIG9_LAM34_EXP",
    "AblationCaseResult",
    "BenchmarkComparisonResult",
    "DigitizedReferenceCurve",
    "GridStudyLevel",
    "run_grid_convergence_study",
    "run_huo2019_tajiri2007_benchmark",
    "run_macro_ablation_suite",
]
