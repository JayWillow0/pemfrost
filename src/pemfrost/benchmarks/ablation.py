"""Reproducible Huo (2019) / Tajiri (2007) macro ablation and grid-convergence suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pemfrost.macro.geometry import LayerStack
from pemfrost.macro.protocols import ConstantCurrent
from pemfrost.macro.solver import SolverOptions, solve_macro


@dataclass(frozen=True)
class AblationCaseResult:
    """Summary metrics for one mechanism-ablation case."""

    case_name: str
    description: str
    termination_status: str
    termination_classification: str
    stop_time_s: float
    v_initial_v: float
    v_final_v: float
    max_ccl_ice: float
    peak_ccl_liquid: float
    max_pressure_bar: float
    water_rel_residual: float
    energy_rel_residual: float
    charge_rel_residual: float
    wall_time_s: float
    max_species_rel_residual: float = 0.0


@dataclass(frozen=True)
class GridStudyLevel:
    """Metrics for a single spatial discretization level."""

    label: str
    n_cells: int
    n_cl: int
    cl_grading_ratio: float
    stop_time_s: float
    v_final_v: float
    max_ccl_ice: float
    peak_ccl_liquid: float
    wall_time_s: float
    water_rel_residual: float
    energy_rel_residual: float


def run_macro_ablation_suite(
    *,
    t_init_k: float = 253.15,
    lambda_init: float = 6.0,
    current_density_a_per_m2: float = 1000.0,
    t_end_s: float = 120.0,
    solver_options: SolverOptions | None = None,
) -> list[AblationCaseResult]:
    """Run controlled one-at-a-time mechanism ablation starting from Huo (2019) baseline."""
    base_ops: dict[str, Any] = {
        "macro.t_init": t_init_k,
        "macro.t_ambient": t_init_k,
        "macro.lambda_init": lambda_init,
    }
    cases: list[tuple[str, str, str, dict[str, Any]]] = [
        (
            "0_baseline_standard",
            "Standard direct-prediction baseline (isobaric Fick)",
            "standard",
            {},
        ),
        (
            "a_darcy_pressure",
            "+ Darcy gas total-pressure venting",
            "standard",
            {"macro.gas_transport": "darcy_pressure"},
        ),
        (
            "b_robin_vapor_bc",
            "+ Robin mass-transfer vapor boundary (h_m = 0.02 m/s)",
            "standard",
            {
                "macro.bc.anode.vapor": "robin_mass_transfer",
                "macro.bc.cathode.vapor": "robin_mass_transfer",
            },
        ),
        (
            "c_ecsa_percolation",
            "+ Decoupled ECSA log-Hermite percolation cutoff (s_i_crit = 0.85)",
            "standard",
            {"electrochem.ecsa_availability": "percolation_cutoff"},
        ),
        (
            "d_dual_psat_supercooled",
            "+ Murphy-Koop dual p_sat(l/i) & supercooling trigger (5 K)",
            "standard",
            {
                "thermo.p_sat_liquid": "murphy_koop_liquid",
                "thermo.p_sat_ice": "murphy_koop_ice",
                "phase.nucleation_model": "supercooling_trigger",
            },
        ),
        (
            "e_low_t_orr_contact",
            "+ Low-T ORR Tafel multiplier (1.25) & contact resistance (1.5e-5 Ohm*m^2)",
            "standard",
            {
                "electrochem.cathode.tafel_multiplier": 1.25,
                "electrochem.contact_resistance": 1.5e-5,
            },
        ),
        (
            "f_tajiri2007_supercooled",
            "Full combined mechanistic preset (tajiri2007_supercooled)",
            "tajiri2007_supercooled",
            {},
        ),
    ]

    opts = solver_options if solver_options is not None else SolverOptions()
    protocol = ConstantCurrent(current_density_a_per_m2)
    results: list[AblationCaseResult] = []

    for name, desc, preset_name, extra in cases:
        merged = {**base_ops, **extra}
        res = solve_macro(
            preset_name,
            t_end_s=t_end_s,
            overrides=merged,
            protocol=protocol,
            solver_options=opts,
        )
        results.append(
            AblationCaseResult(
                case_name=name,
                description=desc,
                termination_status=res.termination.status,
                termination_classification=res.termination.classification,
                stop_time_s=res.termination.time_s,
                v_initial_v=float(res.scalars["voltage_v"][0]),
                v_final_v=float(res.scalars["voltage_v"][-1]),
                max_ccl_ice=float(np.max(res.scalars["max_ccl_ice"])),
                peak_ccl_liquid=float(np.max(res.scalars["max_ccl_liquid"])),
                max_pressure_bar=float(np.max(res.scalars["max_pressure_pa"])) / 1.0e5,
                water_rel_residual=res.budget.water_rel_residual,
                energy_rel_residual=res.budget.energy_rel_residual,
                charge_rel_residual=res.budget.charge_rel_residual,
                wall_time_s=res.wall_time_s,
                max_species_rel_residual=max(res.budget.species_rel_residuals.values()),
            )
        )
    return results


def run_grid_convergence_study(
    *,
    preset: str = "tajiri2007_supercooled",
    t_init_k: float = 253.15,
    lambda_init: float = 6.0,
    current_density_a_per_m2: float = 1000.0,
    t_end_s: float = 20.0,
    solver_options: SolverOptions | None = None,
) -> list[GridStudyLevel]:
    """Run coarse, medium, fine, and interface-graded mesh convergence study."""
    configs = [
        ("coarse_uniform", 2, 2, 2, 1.0),
        ("medium_uniform", 3, 2, 3, 1.0),
        ("fine_uniform", 6, 4, 6, 1.0),
        ("medium_graded", 4, 3, 4, 2.5),
    ]
    opts = solver_options if solver_options is not None else SolverOptions()
    protocol = ConstantCurrent(current_density_a_per_m2)
    overrides = {
        "macro.t_init": t_init_k,
        "macro.t_ambient": t_init_k,
        "macro.lambda_init": lambda_init,
    }
    levels: list[GridStudyLevel] = []
    for label, n_cl, n_mpl, n_mem, ratio in configs:
        stack = LayerStack.default_mea(
            n_cl=n_cl,
            n_mpl=n_mpl,
            n_mem=n_mem,
            cl_grading_ratio=ratio,
        )
        res = solve_macro(
            preset,
            t_end_s=t_end_s,
            overrides=overrides,
            stack=stack,
            protocol=protocol,
            solver_options=opts,
        )
        levels.append(
            GridStudyLevel(
                label=label,
                n_cells=stack.n_cells,
                n_cl=n_cl,
                cl_grading_ratio=ratio,
                stop_time_s=res.termination.time_s,
                v_final_v=float(res.scalars["voltage_v"][-1]),
                max_ccl_ice=float(res.scalars["max_ccl_ice"][-1]),
                peak_ccl_liquid=float(np.max(res.scalars["max_ccl_liquid"])),
                wall_time_s=res.wall_time_s,
                water_rel_residual=res.budget.water_rel_residual,
                energy_rel_residual=res.budget.energy_rel_residual,
            )
        )
    return levels
