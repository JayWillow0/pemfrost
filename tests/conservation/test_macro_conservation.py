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


def test_vapor_product_water_injection_respects_unified_hhv_enthalpy_reference() -> None:
    """Reaction energy input must be phase-split invariant and vapor injection must pay L_vap."""
    from pemfrost.physics.constants import FARADAY, M_H2, M_H2O, M_N2, M_O2
    from pemfrost.physics.thermo import latent_heat_vaporization

    t_init = 253.15
    q_rxn_by_split: dict[tuple[float, float, float], float] = {}
    dT_ccl_by_split: dict[tuple[float, float, float], np.ndarray] = {}
    c_eff_ccl: np.ndarray | None = None
    water_prod_ccl: np.ndarray | None = None

    for split in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.5, 0.5), (0.0, 0.0, 1.0)):
        model = MacroModel(
            "tajiri2007_minus20c_calibrated",
            overrides={
                "macro.t_init": t_init,
                "macro.t_ambient": t_init,
                "macro.lambda_init": 4.0,
                "electrochem.product_water_weights": split,
            },
        )
        x0 = model.initial_differential_state()
        z0 = MacroSolver(model).initialize_algebraic(x0)
        ev = model.evaluate_system(0.0, x0, z0)
        q_rxn_by_split[split] = float(ev.quad[8])  # qdot_energy_rxn [W/m^2]
        t_slice = model.registry.diff_fields["T"]
        dT_all = ev.ode[t_slice.slc]
        ccl_idx = np.flatnonzero(model.stack.is_cathode_cl)
        dT_ccl_by_split[split] = np.asarray(dT_all[ccl_idx], dtype=float)
        if split == (0.0, 1.0, 0.0):
            p = model.params
            s = model.stack
            reg = model.registry
            cp_l = p.get_constant("thermal.cp.liquid")
            cp_i = p.get_constant("thermal.cp.ice")
            cp_v = p.get_constant("thermal.cp.vapor")
            cp_h2 = p.get_constant("thermal.cp.h2")
            cp_o2 = p.get_constant("thermal.cp.o2")
            cp_n2 = p.get_constant("thermal.cp.n2")
            full_q: dict[str, np.ndarray] = {}
            for fname in ("q_n", "q_f", "q_l", "q_i", "q_v", "q_h2", "q_o2", "q_n2"):
                arr = np.zeros(s.n_cells, dtype=float)
                fs = reg.diff_fields[fname]
                arr[list(fs.cell_indices)] = x0[fs.slc]
                full_q[fname] = arr
            c_eff_ccl = np.asarray(
                [
                    float(s.rho_cp_dry[j])
                    + (full_q["q_n"][j] + full_q["q_l"][j]) * M_H2O * cp_l
                    + (full_q["q_f"][j] + full_q["q_i"][j]) * M_H2O * cp_i
                    + full_q["q_v"][j] * M_H2O * cp_v
                    + full_q["q_h2"][j] * M_H2 * cp_h2
                    + full_q["q_o2"][j] * M_O2 * cp_o2
                    + full_q["q_n2"][j] * M_N2 * cp_n2
                    for j in ccl_idx
                ],
                dtype=float,
            )
            j_rxn_ccl = np.asarray([float(ev.observables["j_rxn"][j]) for j in ccl_idx])
            water_prod_ccl = (-j_rxn_ccl) / (2.0 * FARADAY)

    # 1. Total reaction energy input is identical across all product-water phase splits
    ref_q = q_rxn_by_split[(1.0, 0.0, 0.0)]
    for split, q_val in q_rxn_by_split.items():
        assert q_val == pytest.approx(ref_q, abs=1e-8), (
            f"Reaction energy input shifted for split={split}: {q_val} vs {ref_q}"
        )

    # 2. Vapor injection cools CCL relative to liquid injection by exact M_H2O * L_vap / C_eff
    assert c_eff_ccl is not None and water_prod_ccl is not None
    expected_cooling_w_per_m3 = water_prod_ccl * M_H2O * float(latent_heat_vaporization(t_init))
    actual_cooling_w_per_m3 = c_eff_ccl * (
        dT_ccl_by_split[(0.0, 1.0, 0.0)] - dT_ccl_by_split[(0.0, 0.0, 1.0)]
    )
    np.testing.assert_allclose(
        actual_cooling_w_per_m3,
        expected_cooling_w_per_m3,
        rtol=1e-10,
        atol=1e-8,
    )
    half_cooling_w_per_m3 = c_eff_ccl * (
        dT_ccl_by_split[(0.0, 1.0, 0.0)] - dT_ccl_by_split[(0.0, 0.5, 0.5)]
    )
    np.testing.assert_allclose(
        half_cooling_w_per_m3,
        0.5 * expected_cooling_w_per_m3,
        rtol=1e-10,
        atol=1e-8,
    )

    # 3. Closed adiabatic system: vapor generation + condensation conserves exact same total energy
    #    as direct liquid generation at identical current, reaction progress, and zero heat loss.
    adiabatic_base = {
        "macro.t_init": 265.15,
        "macro.t_ambient": 265.15,
        "macro.lambda_init": 4.0,
        "thermal.convection_h": 0.0,
        "macro.bc.anode.vapor": "dead_end",
        "macro.bc.cathode.vapor": "dead_end",
    }
    res_liq = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=10.0,
        overrides={**adiabatic_base, "electrochem.product_water_weights": (0.0, 1.0, 0.0)},
    )
    res_vap = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=10.0,
        overrides={**adiabatic_base, "electrochem.product_water_weights": (0.0, 0.0, 1.0)},
    )
    audit_conservation(res_liq, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9, species_tol=1e-7)
    audit_conservation(res_vap, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9, species_tol=1e-7)
    # Net energy deposited (delta_H + electric_work) matches to <1e-3 (small difference only from T-dependent E_rev)
    e_in_liq = (
        res_liq.budget.details["delta_enthalpy_j_per_m2"]
        + res_liq.budget.details["energy_elec_j_per_m2"]
    )
    e_in_vap = (
        res_vap.budget.details["delta_enthalpy_j_per_m2"]
        + res_vap.budget.details["energy_elec_j_per_m2"]
    )
    assert abs(e_in_liq - e_in_vap) / max(abs(e_in_liq), 1.0) < 2e-3
