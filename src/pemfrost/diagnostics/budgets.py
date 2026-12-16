"""Conservation ledger verification and formatting helpers."""

from __future__ import annotations

from pemfrost.core.exceptions import ConservationError
from pemfrost.core.manifest import BudgetReport, SimulationResult


def audit_conservation(
    result: SimulationResult,
    *,
    water_tol: float = 1.0e-9,
    energy_tol: float = 1.0e-9,
    charge_tol: float = 1.0e-9,
    species_tol: float = 1.0e-7,
) -> None:
    """Assert all conservation residuals on ``result`` satisfy tolerances.

    Raises
    ------
    ConservationError
        If any water, gas-species, energy, or charge relative residual exceeds
        its threshold.
    """
    b = result.budget
    failures: list[str] = []
    if b.water_rel_residual > water_tol:
        failures.append(f"water={b.water_rel_residual:.3e} > {water_tol:.1e}")
    if b.energy_rel_residual > energy_tol:
        failures.append(f"energy={b.energy_rel_residual:.3e} > {energy_tol:.1e}")
    if b.charge_rel_residual > charge_tol:
        failures.append(f"charge={b.charge_rel_residual:.3e} > {charge_tol:.1e}")
    for sp, val in b.species_rel_residuals.items():
        if val > species_tol:
            failures.append(f"species[{sp}]={val:.3e} > {species_tol:.1e}")
    if failures:
        raise ConservationError("Conservation audit failed: " + "; ".join(failures))


def format_budget_table(budget: BudgetReport) -> str:
    """Return a compact Markdown table summarizing conservation residuals."""
    lines = [
        "| Quantity | Relative Residual |",
        "|---|---|",
        f"| Total water (5 phases) | `{budget.water_rel_residual:.3e}` |",
        f"| Total energy (enthalpy) | `{budget.energy_rel_residual:.3e}` |",
        f"| Charge (anode vs cathode) | `{budget.charge_rel_residual:.3e}` |",
    ]
    for sp, val in sorted(budget.species_rel_residuals.items()):
        lines.append(f"| Gas species `{sp}` | `{val:.3e}` |")
    return "\n".join(lines)
