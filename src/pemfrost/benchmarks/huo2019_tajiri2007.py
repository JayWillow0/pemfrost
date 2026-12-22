"""Digitized Huo (2019) / Tajiri (2007) -20 C cold-start reference curves and benchmark runner.

All reference trajectories stored here are **digitized** from published figures
with explicit estimated reading uncertainties and are never presented as
original author raw datasets.

References
----------
- S. Huo, K. Jiao, J. W. Park, *Applied Energy* 233–234 (2019) 776–788
  (Fig. 4a: ``lambda_0 = 3.4``; Fig. 5a: ``lambda_0 = 2.9``; -20 C, 0.1 A/cm^2).
- K. Tajiri, Y. Tabuchi, F. Kagami, S. Takahashi, K. Yoshizawa, C.-Y. Wang,
  *J. Power Sources* 165 (2007) 279–286 (Fig. 9 experimental -20 C curves).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pemfrost.macro.protocols import ConstantCurrent
from pemfrost.macro.solver import SolverOptions, solve_macro


@dataclass(frozen=True)
class DigitizedReferenceCurve:
    """Digitized literature voltage trajectory with explicit reading uncertainty metadata."""

    name: str
    citation: str
    figure_label: str
    curve_kind: str  # "model" | "experiment"
    lambda_init: float
    temperature_k: float
    current_density_a_per_m2: float
    times_s: tuple[float, ...]
    voltages_v: tuple[float, ...]
    shutdown_time_s: float
    data_provenance: str = "digitized"
    time_uncertainty_s: float = 0.5
    voltage_uncertainty_v: float = 0.01


# Digitized checkpoints from Huo, Jiao & Park (2019) Fig. 5a (lambda_0 = 2.9, -20 C, 1000 A/m^2)
HUO2019_FIG5A_LAM29_MODEL = DigitizedReferenceCurve(
    name="huo2019_fig5a_lam2.9_model",
    citation="S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
    figure_label="Fig. 5a (model curve, lambda_0 = 2.9)",
    curve_kind="model",
    lambda_init=2.9,
    temperature_k=253.15,
    current_density_a_per_m2=1000.0,
    times_s=(1.25, 10.27, 20.27, 30.26, 40.26, 48.25, 60.25, 70.25, 77.75),
    voltages_v=(0.634, 0.632, 0.649, 0.660, 0.666, 0.668, 0.665, 0.655, 0.614),
    shutdown_time_s=79.5,
)

# Digitized checkpoints from Huo, Jiao & Park (2019) Fig. 4a (lambda_0 = 3.4, -20 C, 1000 A/m^2)
HUO2019_FIG4A_LAM34_MODEL = DigitizedReferenceCurve(
    name="huo2019_fig4a_lam3.4_model",
    citation="S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
    figure_label="Fig. 4a (model curve, lambda_0 = 3.4)",
    curve_kind="model",
    lambda_init=3.4,
    temperature_k=253.15,
    current_density_a_per_m2=1000.0,
    times_s=(0.89, 10.24, 20.25, 31.24, 40.24, 50.24, 58.24, 61.24),
    voltages_v=(0.653, 0.648, 0.656, 0.662, 0.662, 0.657, 0.636, 0.587),
    shutdown_time_s=62.5,
)

# Digitized experimental checkpoints from Tajiri et al. (2007) Fig. 9 (re-plotted in Huo Fig. 5a)
TAJIRI2007_FIG9_LAM29_EXP = DigitizedReferenceCurve(
    name="tajiri2007_fig9_lam2.9_exp",
    citation="K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
    figure_label="Fig. 9 (60 s dry purge, lambda_0 = 2.9)",
    curve_kind="experiment",
    lambda_init=2.9,
    temperature_k=253.15,
    current_density_a_per_m2=1000.0,
    times_s=(0.85, 9.87, 19.69, 30.05, 40.54, 51.35, 58.46, 65.86, 72.74, 75.74),
    voltages_v=(0.594, 0.612, 0.635, 0.647, 0.661, 0.670, 0.671, 0.627, 0.467, 0.302),
    shutdown_time_s=75.7,
    time_uncertainty_s=1.0,
)

# Digitized experimental checkpoints from Tajiri et al. (2007) Fig. 9 (re-plotted in Huo Fig. 4a)
TAJIRI2007_FIG9_LAM34_EXP = DigitizedReferenceCurve(
    name="tajiri2007_fig9_lam3.4_exp",
    citation="K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
    figure_label="Fig. 9 (30 s dry purge, lambda_0 = 3.4)",
    curve_kind="experiment",
    lambda_init=3.4,
    temperature_k=253.15,
    current_density_a_per_m2=1000.0,
    times_s=(0.80, 10.24, 19.94, 31.15, 38.64, 45.67, 50.74, 55.52, 59.24),
    voltages_v=(0.623, 0.640, 0.654, 0.662, 0.663, 0.645, 0.620, 0.508, 0.286),
    shutdown_time_s=59.0,
    time_uncertainty_s=1.0,
)


@dataclass(frozen=True)
class BenchmarkComparisonResult:
    """Quantitative discrepancy report between a preset run and a digitized literature curve."""

    preset_name: str
    reference_name: str
    lambda_init: float
    termination_status: str
    termination_classification: str
    stop_time_s: float
    ref_shutdown_time_s: float
    shutdown_time_diff_s: float
    v_initial_v: float
    v_peak_v: float
    mean_voltage_bias_v: float
    rmse_voltage_v: float
    n_overlap_points: int
    water_rel_residual: float
    energy_rel_residual: float


def run_huo2019_tajiri2007_benchmark(
    preset_name: str = "huo2019",
    *,
    references: tuple[DigitizedReferenceCurve, ...] = (
        HUO2019_FIG5A_LAM29_MODEL,
        HUO2019_FIG4A_LAM34_MODEL,
    ),
    overrides: dict[str, Any] | None = None,
    t_end_s: float = 120.0,
    solver_options: SolverOptions | None = None,
) -> list[BenchmarkComparisonResult]:
    """Compare a macroscale preset against digitized Huo (2019) / Tajiri (2007) curves.

    Reports voltage bias, RMSE over overlapping pre-shutdown checkpoints, and
    shutdown-time discrepancy without modifying direct-prediction preset values.
    """
    opts = solver_options if solver_options is not None else SolverOptions()
    extra = dict(overrides) if overrides is not None else {}
    results: list[BenchmarkComparisonResult] = []

    for ref in references:
        merged = {
            "macro.t_init": ref.temperature_k,
            "macro.t_ambient": ref.temperature_k,
            "macro.lambda_init": ref.lambda_init,
            **extra,
        }
        sim = solve_macro(
            preset_name,
            t_end_s=t_end_s,
            overrides=merged,
            protocol=ConstantCurrent(ref.current_density_a_per_m2),
            solver_options=opts,
        )
        t_sim = sim.times_s
        v_sim = sim.scalars["voltage_v"]
        t_ref = np.asarray(ref.times_s, dtype=float)
        v_ref = np.asarray(ref.voltages_v, dtype=float)

        # Evaluate discrepancy over digitized checkpoints strictly within [0, t_sim[-1]]
        valid = (t_ref >= t_sim[0]) & (t_ref <= t_sim[-1])
        if np.any(valid):
            v_interp = np.interp(t_ref[valid], t_sim, v_sim)
            diff = v_interp - v_ref[valid]
            bias = float(np.mean(diff))
            rmse = float(np.sqrt(np.mean(diff**2)))
            n_ov = int(np.sum(valid))
        else:
            bias = float("nan")
            rmse = float("nan")
            n_ov = 0

        results.append(
            BenchmarkComparisonResult(
                preset_name=preset_name,
                reference_name=ref.name,
                lambda_init=ref.lambda_init,
                termination_status=sim.termination.status,
                termination_classification=sim.termination.classification,
                stop_time_s=float(sim.termination.time_s),
                ref_shutdown_time_s=ref.shutdown_time_s,
                shutdown_time_diff_s=float(sim.termination.time_s - ref.shutdown_time_s),
                v_initial_v=float(v_sim[0]),
                v_peak_v=float(np.max(v_sim)),
                mean_voltage_bias_v=bias,
                rmse_voltage_v=rmse,
                n_overlap_points=n_ov,
                water_rel_residual=float(sim.budget.water_rel_residual),
                energy_rel_residual=float(sim.budget.energy_rel_residual),
            )
        )
    return results
