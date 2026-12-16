"""Discrete conservation identity and macro DAE conservation budget tests."""

from __future__ import annotations

import casadi as ca
import numpy as np
import pytest

from pemfrost.diagnostics import audit_conservation
from pemfrost.macro import (
    ConstantCurrent,
    ConstantPower,
    ConstantVoltage,
    MacroModel,
    MacroSolver,
    PiecewiseProfile,
    solve_macro,
)


def test_macro_model_numpy_vs_casadi_exact_residual_equivalence() -> None:
    """MacroModel.evaluate_system must agree identically on NumPy and CasADi SX."""
    model = MacroModel("tajiri2007_supercooled")
    x0 = model.initial_differential_state()
    solver = MacroSolver(model)
    z0 = solver.initialize_algebraic(x0)

    eval_np = model.evaluate_system(0.0, x0, z0)

    x_sym = ca.SX.sym("x", model.registry.nx)
    z_sym = ca.SX.sym("z", model.registry.nz)
    eval_ca = model.evaluate_system(0.0, x_sym, z_sym)
    fn = ca.Function("check", [x_sym, z_sym], [eval_ca.ode, eval_ca.alg, eval_ca.quad])
    ode_ca, alg_ca, quad_ca = fn(x0, z0)

    np.testing.assert_allclose(np.asarray(ode_ca).ravel(), eval_np.ode, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(alg_ca).ravel(), eval_np.alg, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(quad_ca).ravel(), eval_np.quad, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("preset_name", ["huo2019", "tajiri2007_supercooled", "huo2019_calibrated"])
def test_presets_conserve_water_energy_charge_and_species(preset_name: str) -> None:
    """All built-in macro presets satisfy <1e-10 water/energy/charge conservation residuals."""
    res = solve_macro(
        preset_name,
        t_end_s=50.0,
        overrides={"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 6.0},
    )
    assert res.termination.classification == "physical"
    audit_conservation(res, water_tol=1e-10, energy_tol=1e-10, charge_tol=1e-10, species_tol=1e-7)


def test_non_default_product_water_weights_conserve_water_and_energy() -> None:
    """Splitting product water across (ionomer, liquid, vapor) preserves exact conservation."""
    res = solve_macro(
        "tajiri2007_supercooled",
        t_end_s=20.0,
        overrides={
            "macro.t_init": 258.15,
            "macro.t_ambient": 258.15,
            "electrochem.product_water_weights": (0.5, 0.3, 0.2),
        },
    )
    assert res.termination.classification == "physical"
    audit_conservation(res, water_tol=1e-10, energy_tol=1e-10, charge_tol=1e-10, species_tol=1e-7)


def test_operating_protocols_cv_cp_piecewise_conserve_budgets() -> None:
    """ConstantVoltage, ConstantPower, and PiecewiseProfile all initialize and conserve."""
    for proto in (
        ConstantVoltage(0.72),
        ConstantPower(650.0),
        PiecewiseProfile((0.0, 5.0, 15.0), (500.0, 1200.0, 1200.0), mode="current"),
        ConstantCurrent(800.0),
    ):
        res = solve_macro(
            "huo2019",
            t_end_s=15.0,
            protocol=proto,
            overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15},
        )
        assert res.termination.classification == "physical"
        audit_conservation(res, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9, species_tol=1e-7)
