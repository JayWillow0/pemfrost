"""Adversarial tests attempting to bypass conservation, smoothness, and bounds invariants."""

from __future__ import annotations

import pytest

from pemfrost.core import BoundsError, ConservationError, ParameterError, ops
from pemfrost.diagnostics import lint_model
from pemfrost.macro import MacroModel, solve_macro
from pemfrost.presets import load_preset


def test_bypass_product_water_weights_not_summing_to_one() -> None:
    """Attempt 1: non-unit-sum product water weights must be rejected before solving."""
    with pytest.raises(ConservationError):
        MacroModel("huo2019", overrides={"electrochem.product_water_weights": (0.6, 0.3, 0.2)})


def test_bypass_negative_product_water_weight_cancelling_to_one() -> None:
    """Attempt 2: negative weight cancelling >1 weight to sum=1 must still be rejected."""
    with pytest.raises(ParameterError):
        MacroModel("huo2019", overrides={"electrochem.product_water_weights": (1.2, -0.2, 0.0)})


def test_bypass_non_monotonic_custom_capillary_curve_caught_by_linter() -> None:
    """Attempt 3: non-monotonic custom capillary curve is caught as an error by lint_model."""

    def bad_pc(
        sl: float, si: float, th: float, eps: float, perm: float, sig: float, p: object = None
    ) -> float:
        return 5000.0 * sl * (1.0 - sl)  # peaks at 0.5 then decreases

    preset = load_preset("huo2019").with_overrides({"capillary.pc_curve": bad_pc})
    report = lint_model(preset)
    assert not report.ok
    assert any(f.key == "capillary.pc_curve" and f.check == "monotonicity" for f in report.errors)


def test_bypass_custom_discontinuous_closure_caught_by_linter() -> None:
    """Attempt 4: user-injected discontinuous lambda in ionomer.diffusivity is caught by lint_model."""

    def jumpy(lam: float, temp: float, p: object = None) -> float:
        return 1e-10 if lam < 5.0 else 5e-9

    preset = load_preset("huo2019").with_overrides({"ionomer.diffusivity": jumpy})
    report = lint_model(preset)
    assert not report.is_smooth
    assert any(f.key == "ionomer.diffusivity" and f.check == "smoothness" for f in report.warnings)


def test_bypass_negative_heat_capacity_rejected_by_schema_and_linter() -> None:
    """Attempt 5: non-positive heat capacity is rejected by ParameterSet bounds and linter."""
    with pytest.raises(BoundsError):
        load_preset("huo2019").with_overrides({"thermal.cp.liquid": -100.0})

    # Even via callable bypass returning negative cp, lint_model catches it as error
    preset = load_preset("huo2019").with_overrides({"thermal.cp.liquid": lambda: -50.0})
    report = lint_model(preset)
    assert not report.ok
    assert any(f.key == "thermal.cp.liquid" and f.check == "positivity" for f in report.errors)


def test_bypass_empty_donor_inventory_never_drains_negative() -> None:
    """Attempt 6: huge phase-change driving force on zero/negative inventory cannot drain further."""
    for rate in (1.0, 1e6, 1e12):
        assert float(ops.smooth_donor(rate, 0.0, 100.0, ref=10.0, rel_eps=1e-6)) == 0.0
        assert float(ops.smooth_donor(rate, -1e-9, 100.0, ref=10.0, rel_eps=1e-6)) == 0.0


def test_bypass_single_run_never_claims_spatial_convergence() -> None:
    """Attempt 7: single macro run always reports convergence='not_established_by_single_run'."""
    res = solve_macro("huo2019", t_end_s=5.0)
    assert res.convergence == "not_established_by_single_run"


def test_decoupled_melting_gate_prevents_subzero_ice_melting_and_bypasses() -> None:
    """Thermodynamic melting gate prevents subzero ice loss under nucleation barriers and resists bypasses."""
    import numpy as np

    from pemfrost.physics.phase_change import (
        PhaseChangeGraph,
        melting_smooth_gate,
        nucleation_cnt_heterogeneous,
        nucleation_smooth_gate,
        nucleation_supercooling_trigger,
    )
    from pemfrost.physics.thermo import p_sat_murphy_koop_ice

    graph = PhaseChangeGraph.default()
    t_f = 273.15

    # Trigger case: subzero T = 270.15 K with nucleation barriers (supercooling_trigger / cnt) and existing ice
    t_sub = 270.15
    for fg in (
        float(nucleation_supercooling_trigger(t_sub, t_f, supercooling_threshold_k=5.0)),
        float(nucleation_cnt_heterogeneous(t_sub, t_f)),
    ):
        assert fg < 1e-2
        state_sub = {
            "T": t_sub,
            "t_freeze": t_f,
            "eps": 0.3,
            "eps_gas": 0.24,
            "s_l": 0.1,
            "s_i": 0.2,
            "p_v": 2.0 * float(p_sat_murphy_koop_ice(t_sub)),
            "p_sat_l": 490.0,
            "p_sat_i": float(p_sat_murphy_koop_ice(t_sub)),
            "lam": 10.0,
            "lam_eq": 10.0,
            "lam_liq_eq": 14.0,
            "lam_sat": 7.0,
            "c_ion_site": 500.0,
            "freeze_gate": fg,
            "melt_gate": float(melting_smooth_gate(t_sub, t_f)),
            "subzero_gate": float(nucleation_smooth_gate(t_sub, t_f)),
            "q_n": 5000.0,
            "q_f": 1000.0,
            "q_v": 0.5,
            "q_l": 1600.0,
            "q_i": 3000.0,
            "k_nv": 1.0,
            "k_nl": 1.0,
            "k_vl_cond": 1.0,
            "k_vl_evap": 1.0,
            "k_li_freeze": 1.0,
            "k_li_melt": 1.0,
            "k_nf_freeze": 1.0,
            "k_nf_melt": 1.0,
            "k_vi_desub": 1.0,
            "k_vi_sub": 1.0,
        }
        rates_cl, _ = graph.evaluate("CL", state_sub)
        rates_mem, _ = graph.evaluate("MEM", state_sub)
        assert float(rates_cl["li"]) >= 0.0
        assert float(rates_mem["nf"]) >= 0.0
        # Bypass 3: ice-seeded vapor desublimation still runs below T_f even when nucleation gate == 0
        assert float(rates_cl["vi"]) > 0.0

    # Non-trigger case 1: above T_f (+2 K) ice melts cleanly on both li (CL) and nf (MEM) edges
    t_warm = 275.15
    state_warm = {
        **state_sub,
        "T": t_warm,
        "freeze_gate": 0.0,
        "melt_gate": float(melting_smooth_gate(t_warm, t_f)),
        "subzero_gate": float(nucleation_smooth_gate(t_warm, t_f)),
    }
    rates_warm_cl, _ = graph.evaluate("CL", state_warm)
    rates_warm_mem, _ = graph.evaluate("MEM", state_warm)
    assert float(rates_warm_cl["li"]) < 0.0
    assert float(rates_warm_mem["nf"]) < 0.0

    # Non-trigger case 2: zero-ice supercooled liquid above supercooling trigger remains metastable
    state_metastable = {
        **state_sub,
        "s_i": 0.0,
        "q_i": 0.0,
        "q_f": 0.0,
        "freeze_gate": float(
            nucleation_supercooling_trigger(t_sub, t_f, supercooling_threshold_k=5.0)
        ),
    }
    rates_meta, _ = graph.evaluate("CL", state_metastable)
    assert abs(float(rates_meta["li"])) < 1e-6

    # Bypass 1: omitting melt_gate / subzero_gate keys still falls back to thermodynamic T vs t_freeze
    state_no_keys = {k: v for k, v in state_sub.items() if k not in ("melt_gate", "subzero_gate")}
    state_no_keys["freeze_gate"] = 0.0
    rates_nokeys_cl, _ = graph.evaluate("CL", state_no_keys)
    rates_nokeys_mem, _ = graph.evaluate("MEM", state_no_keys)
    assert float(rates_nokeys_cl["li"]) >= 0.0
    assert float(rates_nokeys_mem["nf"]) >= 0.0

    # Bypass 2: Gibbs-Thomson depressed t_freeze = 268 K melts ice at T = 270 K (< 273.15 K)
    state_gt = {
        **state_no_keys,
        "T": 270.0,
        "t_freeze": 268.0,
    }
    rates_gt_cl, _ = graph.evaluate("CL", state_gt)
    rates_gt_mem, _ = graph.evaluate("MEM", state_gt)
    assert float(rates_gt_cl["li"]) < 0.0
    assert float(rates_gt_mem["nf"]) < 0.0

    # Bypass 4: macro tajiri2007_supercooled run starting at 270.15 K with pre-existing ice never melts it
    model_taj = MacroModel(
        "tajiri2007_supercooled",
        overrides={"macro.t_init": 270.15, "macro.t_ambient": 270.15, "macro.lambda_init": 5.0},
    )
    x0 = model_taj.initial_differential_state()
    qi_slice = model_taj.registry.diff_fields["q_i"]
    for loc, g in enumerate(qi_slice.cell_indices):
        if model_taj.stack.is_cathode_cl[g]:
            x0[qi_slice.start + loc] = (
                0.25 * float(model_taj.stack.porosity[g]) * (917.0 / 0.01801528)
            )
    from pemfrost.macro import MacroSolver

    res_taj = MacroSolver(model_taj).solve(t_end_s=5.0, x0=x0)
    assert np.all(res_taj.scalars["max_ccl_ice"] >= 0.249)


def test_strict_huo2019_vs_standard_preset_contract_and_eq11_branches() -> None:
    """Verify strict Huo (2019) Table 1-3/Eq.6/Eq.11 preset separation from standard preset."""
    import numpy as np

    from pemfrost.macro import LayerStack
    from pemfrost.physics.electrochem import ecsa_availability_combined_saturation
    from pemfrost.physics.transport import (
        ionomer_diffusivity_huo2019_eq11_literal,
        ionomer_diffusivity_huo2019_eq11_smooth,
    )

    p_huo = load_preset("huo2019")
    p_std = load_preset("standard")
    assert p_huo.default_stack_kind == "huo2019"
    assert p_std.default_stack_kind == "default"

    # Huo (2019) Table 2 operating & rate constants
    assert p_huo.params.get_constant("macro.t_init") == pytest.approx(253.15)
    assert p_huo.params.get_constant("macro.p_anode") == pytest.approx(101325.0)
    assert p_huo.params.get_constant("macro.p_cathode") == pytest.approx(101325.0)
    assert p_huo.params.get_constant("macro.lambda_init") == pytest.approx(2.9)
    for k in ("phase.rate.vl_cond", "phase.rate.vi_desub", "phase.rate.li_freeze"):
        assert p_huo.params.get_constant(k) == pytest.approx(1.0)

    # Huo (2019) Table 1 geometry (omega=0.40, k_dry=0.95/1.0/1.0/1.0/20, GDL 270 / MPL 30 / CL 10 / MEM 30 um)
    m_huo = MacroModel("huo2019")
    assert m_huo.stack.layers == LayerStack.huo2019_mea().layers
    assert np.allclose(m_huo.stack.omega_ion[m_huo.stack.is_cathode_cl], 0.40)

    # Huo (2019) Table 3 gas diffusivity uses T_ref = 333.15 K
    d_o2_huo = float(p_huo.params.evaluate("gas.diffusivity.o2", 333.15, 101325.0))
    assert d_o2_huo == pytest.approx(2.652e-5, rel=1e-12)
    d_h2_huo = float(p_huo.params.evaluate("gas.diffusivity.h2", 333.15, 101325.0))
    assert d_h2_huo == pytest.approx(1.005e-4, rel=1e-12)

    # Huo (2019) Eq. (6) combined (1 - s_l - s_i) ECSA availability
    assert float(ecsa_availability_combined_saturation(0.25, 0.15, beta=1.0)) == pytest.approx(0.60)
    assert p_huo.params["electrochem.ecsa_availability"] == "combined_saturation"

    # Huo (2019) Eq. (11) 4-branch diffusivity: literal triggers linter smoothness warning; smooth passes
    rep_huo = lint_model(MacroModel("huo2019"))
    rep_lit = lint_model(MacroModel("huo2019_literal"))
    rep_std = lint_model(MacroModel("standard"))
    assert rep_huo.ok and rep_huo.is_smooth
    assert rep_std.ok and rep_std.is_smooth
    assert rep_lit.ok and not rep_lit.is_smooth

    # Smooth vs literal agreement away from transition thresholds
    for lam_val in (1.0, 2.5, 3.5, 8.0):
        d_lit = float(ionomer_diffusivity_huo2019_eq11_literal(lam_val, 303.15))
        d_sm = float(ionomer_diffusivity_huo2019_eq11_smooth(lam_val, 303.15))
        assert d_lit > 0.0 and d_sm > 0.0
        assert d_sm == pytest.approx(d_lit, rel=0.05)


def test_smooth_relu_c2_smoothness_and_darcy_liquid_gas_pressure_coupling() -> None:
    """Verify C2 zero-exact ops.smooth_relu and two-phase Darcy grad(P_gas + p_c) liquid transport."""
    import casadi as ca
    import numpy as np

    from pemfrost.diagnostics import audit_conservation
    from pemfrost.physics.phase_change import (
        PhaseChangeGraph,
        cnt_heterogeneous_nucleation_rate_m2_s,
        nucleation_cnt_barrier_gate,
    )

    # 1. ops.smooth_relu exactness & CasADi AD derivative continuity
    w = 1.0e-2
    assert float(ops.smooth_relu(-1.0, w)) == 0.0
    assert float(ops.smooth_relu(0.0, w)) == 0.0
    assert float(ops.smooth_relu(w, w)) == pytest.approx(w)
    assert float(ops.smooth_relu(2.5, w)) == pytest.approx(2.5)
    with pytest.raises(ValueError, match="positive"):
        ops.smooth_relu(1.0, 0.0)

    x_sym = ca.SX.sym("x")
    y_sym = ops.smooth_relu(x_sym, w)
    dy_fn = ca.Function("dy", [x_sym], [ca.jacobian(y_sym, x_sym)])
    assert float(dy_fn(-1e-4)) == 0.0
    assert float(dy_fn(0.0)) == 0.0
    assert float(dy_fn(w)) == pytest.approx(1.0)
    assert float(dy_fn(2.0 * w)) == pytest.approx(1.0)
    # Strictly monotone across the transition band
    xs = np.linspace(-w, 2.0 * w, 50)
    ys = np.asarray(ops.smooth_relu(xs, w), dtype=float)
    assert np.all(np.diff(ys) >= -1e-15)

    # 2. PhaseChangeGraph vl driving force has continuous derivative across p_v == p_sat_l
    graph = PhaseChangeGraph.default()
    pv_sym = ca.SX.sym("pv")
    st_sym = {
        "T": 263.15,
        "t_freeze": 273.15,
        "eps": 0.3,
        "eps_gas": 0.25,
        "s_l": 0.1,
        "s_i": 0.05,
        "p_v": pv_sym,
        "p_sat_l": 286.0,
        "p_sat_i": 260.0,
        "lam": 8.0,
        "lam_eq": 8.0,
        "lam_liq_eq": 14.0,
        "lam_sat": 7.0,
        "c_ion_site": 500.0,
        "freeze_gate": 1.0,
        "melt_gate": 0.0,
        "subzero_gate": 1.0,
        "q_n": 4000.0,
        "q_f": 0.0,
        "q_v": 5.0,
        "q_l": 1000.0,
        "q_i": 500.0,
        "k_nv": 1.0,
        "k_nl": 1.0,
        "k_vl_cond": 1.0,
        "k_vl_evap": 1.0,
        "k_vi_desub": 1.0,
        "k_vi_sub": 1.0,
        "k_li_freeze": 1.0,
        "k_li_melt": 1.0,
        "k_nf_freeze": 1.0,
        "k_nf_melt": 1.0,
    }
    rates_sym, _ = graph.evaluate("CL", st_sym)
    dr_dpv = ca.Function("dr_dpv", [pv_sym], [ca.jacobian(rates_sym["vl"], pv_sym)])
    # Zero slope on both sides of p_v == p_sat_l -> C1 continuous (no kink!)
    assert abs(float(dr_dpv(286.0 - 1e-6))) < 1e-6
    assert abs(float(dr_dpv(286.0 + 1e-6))) < 1e-6

    # 3. Dual CNT Mode (a) continuum barrier gate & physical SI J_s(T)
    assert float(cnt_heterogeneous_nucleation_rate_m2_s(273.15, 273.15)) == 0.0
    assert float(cnt_heterogeneous_nucleation_rate_m2_s(275.0, 273.15)) == 0.0
    js_vals = [
        float(cnt_heterogeneous_nucleation_rate_m2_s(273.15 - dt, 273.15))
        for dt in (2, 5, 8, 12, 16)
    ]
    assert all(b >= a for a, b in zip(js_vals[:-1], js_vals[1:], strict=True))
    assert js_vals[-1] > 1e15
    assert float(nucleation_cnt_barrier_gate(270.15, 273.15)) < 1e-3
    assert float(nucleation_cnt_barrier_gate(261.15, 273.15)) > 0.9
    rep_cnt = lint_model(
        MacroModel("standard", overrides={"phase.nucleation_model": "cnt_barrier_gate"})
    )
    assert rep_cnt.ok and rep_cnt.is_smooth

    # 4. Macro Darcy liquid flux includes grad(P_gas) under darcy_pressure (and conserves budgets)
    res_darcy = solve_macro(
        "standard",
        t_end_s=15.0,
        overrides={"macro.gas_transport": "darcy_pressure", "macro.lambda_init": 6.5},
    )
    assert res_darcy.termination.classification == "physical"
    audit_conservation(
        res_darcy, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    # Direct flux-sensitivity proof: equal s_l across cathode CL cells with imposed P_gas gradient
    # drives nonzero liquid flux in darcy_pressure mode vs zero flux in isobaric_fick mode.
    m_darcy = MacroModel("standard", overrides={"macro.gas_transport": "darcy_pressure"})
    m_fick = MacroModel("standard", overrides={"macro.gas_transport": "isobaric_fick"})
    x_test = m_darcy.initial_differential_state()
    z_test = m_darcy.initial_algebraic_guess(x_test)
    # Place uniform liquid saturation in cathode CL & MPL (zero grad(p_c)) and perturb q_n2 in cell 12
    ql_fs = m_darcy.registry.diff_fields["q_l"]
    qn2_fs = m_darcy.registry.diff_fields["q_n2"]
    for loc, g in enumerate(ql_fs.cell_indices):
        if m_darcy.stack.is_cathode_cl[g]:
            x_test[ql_fs.start + loc] = (
                0.25 * float(m_darcy.stack.porosity[g]) * (998.0 / 0.01801528)
            )
    # Boost N2 inventory in the first cathode CL cell to create a pure grad(P_gas) with grad(p_c) == 0
    ccl_first = int(np.flatnonzero(m_darcy.stack.is_cathode_cl)[0])
    for loc, g in enumerate(qn2_fs.cell_indices):
        if g == ccl_first:
            x_test[qn2_fs.start + loc] *= 1.15
    ode_darcy = np.asarray(m_darcy.evaluate_system(0.0, x_test, z_test).ode, dtype=float)
    ode_fick = np.asarray(m_fick.evaluate_system(0.0, x_test, z_test).ode, dtype=float)
    # Extract dq_l in ccl_first: darcy_pressure drains liquid down grad(P_gas), unlike isobaric_fick
    loc_ccl0 = next(loc for loc, g in enumerate(ql_fs.cell_indices) if g == ccl_first)
    dql_darcy = float(ode_darcy[ql_fs.start + loc_ccl0])
    dql_fick = float(ode_fick[ql_fs.start + loc_ccl0])
    assert abs(dql_darcy - dql_fick) > 1.0
    assert dql_darcy < dql_fick  # elevated P_gas pushes liquid out of ccl_first


def test_fixed_t_eval_substepping_darcy_and_precipitation_onset() -> None:
    """Adaptive substepping under t_eval_s resolves Darcy initial stiffness and precipitation onset."""
    import numpy as np

    from pemfrost.diagnostics import audit_conservation

    # Trigger 1: darcy_pressure on coarse fixed t_eval_s (1..10 s) previously failed at t=0
    t_grid = np.arange(1.0, 11.0, 1.0)
    res_darcy = solve_macro(
        "huo2019",
        t_end_s=10.0,
        t_eval_s=t_grid,
        overrides={"macro.gas_transport": "darcy_pressure"},
    )
    assert res_darcy.termination.status == "completed"
    assert res_darcy.termination.classification == "physical"
    np.testing.assert_allclose(res_darcy.times_s, np.concatenate(([0.0], t_grid)), atol=1e-9)
    audit_conservation(
        res_darcy, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    # Trigger 2: alpha=0.55, a_j0_ref=1.54e7, lam0=3.4 on 5 s fixed grid crossing 8.985 s liquid onset
    t_coarse = np.arange(5.0, 25.0, 5.0)
    res_onset = solve_macro(
        "huo2019",
        t_end_s=20.0,
        t_eval_s=t_coarse,
        overrides={
            "electrochem.cathode.alpha": 0.55,
            "electrochem.cathode.a_j0_ref": 1.54e7,
            "macro.lambda_init": 3.4,
        },
    )
    assert res_onset.termination.status == "completed"
    assert res_onset.termination.classification == "physical"
    np.testing.assert_allclose(res_onset.times_s, np.concatenate(([0.0], t_coarse)), atol=1e-9)
    audit_conservation(
        res_onset, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    # Non-trigger / bypass: unsorted duplicate t_eval_s entries are normalized without crashing
    res_dup = solve_macro(
        "standard",
        t_end_s=5.0,
        t_eval_s=np.array([3.0, 1.0, 3.0, 5.0]),
    )
    assert res_dup.termination.status == "completed"
    np.testing.assert_allclose(res_dup.times_s, np.array([0.0, 1.0, 3.0, 5.0]), atol=1e-9)


def test_pore_overflow_domain_guard_and_energy_budget_heat_flags_and_thermal_c2() -> None:
    """Verify domain_guard_pore_overflow, heat_source_flags budget sync, isothermal thermostat, and C2 k_th."""
    import casadi as ca
    import numpy as np

    from pemfrost.diagnostics import audit_conservation
    from pemfrost.macro import MacroSolver, default_events
    from pemfrost.physics.thermal import thermal_conductivity_volume_mixture

    # 1. Bypass: disabling pore_blockage + floored closures triggers domain_guard_pore_overflow (not s>1)
    events_no_block = [ev for ev in default_events() if ev.name != "pore_blockage"]
    assert any(ev.name == "domain_guard_pore_overflow" for ev in events_no_block)

    def floored_ecsa(si: object, sl: object = 0.0, p: object = None) -> object:
        return ops.maximum(1.0 - si - sl, 0.2)

    def floored_diff(
        eps: object, sl: object, si: object, r_p: object = None, p: object = None
    ) -> object:
        return ops.power(eps, 1.5) * ops.maximum(1.0 - sl - si, 0.2)

    m_ov = MacroModel(
        "standard",
        overrides={
            "macro.t_init": 253.15,
            "macro.t_ambient": 253.15,
            "macro.lambda_init": 8.0,
            "macro.bc.cathode.vapor": "dead_end",
            "electrochem.ecsa_availability": floored_ecsa,
            "gas.effective_diffusivity_factor": floored_diff,
        },
        events=events_no_block,
    )
    res_ov = MacroSolver(m_ov).solve(t_end_s=80.0)
    assert res_ov.termination.status == "event:domain_guard_pore_overflow"
    assert res_ov.termination.classification == "domain_guard"
    assert float(np.max(res_ov.fields["s_i_all"][-1] + res_ov.fields["s_l_all"][-1])) <= 1.01

    # 2. Heat-source flag toggles keep energy conservation residual < 1e-8 for every disabled term
    for flag_off in ("activation", "ohmic", "reversible", "latent"):
        flags = {"activation": True, "ohmic": True, "reversible": True, "latent": True}
        flags[flag_off] = False
        res_f = solve_macro(
            "standard",
            t_end_s=15.0,
            overrides={"thermal.heat_source_flags": flags, "macro.lambda_init": 6.5},
        )
        assert res_f.termination.classification == "physical"
        audit_conservation(
            res_f, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
        )

    # 3. Isothermal mode reports explicit non-zero thermostat heat extraction
    res_iso = solve_macro("standard", t_end_s=15.0, overrides={"macro.thermal_mode": "isothermal"})
    assert res_iso.budget.energy_rel_residual == 0.0
    assert res_iso.budget.details["thermostat_heat_j_per_m2"] > 1000.0

    # 4. thermal_conductivity_volume_mixture is C2 smooth across s=0 and s=1 (no clip kink)
    s_sym = ca.SX.sym("s")
    k_expr = thermal_conductivity_volume_mixture(1.0, 0.3, 0.0, s_sym)
    dk_fn = ca.Function("dk", [s_sym], [ca.jacobian(k_expr, s_sym)])
    assert float(dk_fn(-1e-6)) == 0.0
    assert float(dk_fn(0.0)) == 0.0
    assert float(dk_fn(1.0 + 2e-4)) == 0.0
    assert float(thermal_conductivity_volume_mixture(1.0, 0.3, 0.0, 0.0)) == pytest.approx(1.0)
    assert float(thermal_conductivity_volume_mixture(1.0, 0.3, 0.0, 0.5)) == pytest.approx(
        1.0 + 0.3 * 0.5 * (2.22 - 0.024)
    )


def test_huo2019_provenance_anode_vapor_bc_and_digitized_benchmarks() -> None:
    """Verify honest provenance, anode H2O-H2 diffusivity, dead_end BC, and Huo/Tajiri benchmarks."""
    from pemfrost.benchmarks import (
        HUO2019_FIG4A_LAM34_MODEL,
        HUO2019_FIG5A_LAM29_MODEL,
        TAJIRI2007_FIG9_LAM29_EXP,
        TAJIRI2007_FIG9_LAM34_EXP,
        run_huo2019_tajiri2007_benchmark,
    )

    # 1. Provenance audit: unpublished kinetics must never claim "Huo et al. 2019 Table 2"
    p_huo = load_preset("huo2019")
    assert p_huo.calibration_status == "direct_prediction"
    manifest_huo = p_huo.params.to_manifest_dict()
    for k in (
        "electrochem.anode.a_j0_ref",
        "electrochem.cathode.a_j0_ref",
        "electrochem.anode.c_ref",
        "electrochem.cathode.c_ref",
        "electrochem.t_ref",
    ):
        src = str(manifest_huo[k]["source"])
        assert "Table 2" not in src
        assert "Huo et al. 2019 Table" not in src
    assert "Table 5" in str(manifest_huo["thermal.convection_h"]["source"])

    # 2. Huo Table 3 anode H2O-H2 vapor diffusivity (1.055e-4) vs cathode H2O-N2 (2.982e-5)
    d_vap_an = float(p_huo.params.evaluate("gas.diffusivity.vapor_anode", 333.15, 101325.0))
    d_vap_ca = float(p_huo.params.evaluate("gas.diffusivity.vapor", 333.15, 101325.0))
    assert d_vap_an == pytest.approx(1.055e-4, rel=1e-12)
    assert d_vap_ca == pytest.approx(2.982e-5, rel=1e-12)
    # Standard preset retains cathode_match on anode for zero baseline drift and
    # dynamically tracks cathode gas.diffusivity.vapor overrides (constant or named model)
    p_std = load_preset("standard")
    assert p_std.params["gas.diffusivity.vapor_anode"] == "cathode_match"
    assert p_std.params["macro.bc.cathode.vapor"] == "dirichlet_reservoir"
    for override_val in (1.23e-5, "fuller"):
        p_ov = p_std.params.with_overrides({"gas.diffusivity.vapor": override_val})
        assert float(
            p_ov.evaluate("gas.diffusivity.vapor_anode", 253.15, 101325.0, p_ov)
        ) == pytest.approx(
            float(p_ov.evaluate("gas.diffusivity.vapor", 253.15, 101325.0, p_ov)),
            rel=1e-12,
        )

    # 3. huo2019 defaults to cathode vapor dead_end (reproducing ~90 s blockage) with override escape hatch
    assert p_huo.params["macro.bc.cathode.vapor"] == "dead_end"
    for ref in (
        HUO2019_FIG5A_LAM29_MODEL,
        HUO2019_FIG4A_LAM34_MODEL,
        TAJIRI2007_FIG9_LAM29_EXP,
        TAJIRI2007_FIG9_LAM34_EXP,
    ):
        assert ref.data_provenance == "digitized"
        assert ref.voltage_uncertainty_v > 0.0 and ref.time_uncertainty_s > 0.0

    # 4. Benchmark comparison: direct-prediction huo2019 vs calibrated tajiri2007_minus20c_calibrated
    rep_direct = run_huo2019_tajiri2007_benchmark("huo2019")
    assert len(rep_direct) == 2
    assert rep_direct[0].termination_status == "event:pore_blockage"
    assert 70.0 <= rep_direct[0].stop_time_s <= 95.0
    assert rep_direct[0].water_rel_residual < 1e-8
    assert rep_direct[0].energy_rel_residual < 1e-8
    assert rep_direct[1].termination_status == "event:pore_blockage"
    assert 65.0 <= rep_direct[1].stop_time_s <= 90.0
    assert rep_direct[1].stop_time_s < rep_direct[0].stop_time_s
    assert rep_direct[1].water_rel_residual < 1e-8
    assert rep_direct[1].energy_rel_residual < 1e-8

    p_cal20 = load_preset("tajiri2007_minus20c_calibrated")
    assert p_cal20.calibration_status == "calibrated"
    assert p_cal20.default_stack_kind == "huo2019"
    assert "validity_temperature_range_k" in p_cal20.notes
    # Calibrated preset must not inherit the direct-prediction "+56-78 mV offset" disclaimer
    cal_notes_text = " ".join(str(x) for x in p_cal20.notes.get("documented_corrections", ()))
    assert "+56-78 mV" not in cal_notes_text
    rep_cal = run_huo2019_tajiri2007_benchmark("tajiri2007_minus20c_calibrated")
    assert rep_cal[0].rmse_voltage_v < 0.025
    assert rep_cal[1].rmse_voltage_v < 0.030
    assert rep_cal[0].rmse_voltage_v < 0.4 * rep_direct[0].rmse_voltage_v
    assert rep_cal[0].water_rel_residual < 1e-8
    assert rep_cal[0].energy_rel_residual < 1e-8
    assert rep_cal[1].water_rel_residual < 1e-8
    assert rep_cal[1].energy_rel_residual < 1e-8

    # Bypass: overriding huo2019 back to literal dirichlet_reservoir delays blockage past 100 s
    res_dir = solve_macro(
        "huo2019",
        t_end_s=95.0,
        overrides={"macro.bc.cathode.vapor": "dirichlet_reservoir"},
    )
    assert res_dir.termination.status == "completed"


def test_t_eval_s_numerical_failure_preserves_exact_accepted_state_and_budget() -> None:
    """When t_eval_s fails mid-interval, solver appends final accepted substep so budget stays exact."""
    import numpy as np

    from pemfrost.diagnostics import audit_conservation
    from pemfrost.macro import MacroSolver, default_events

    ev_no_pb = [ev for ev in default_events() if ev.name != "pore_blockage"]
    mod = MacroModel("huo2019", events=ev_no_pb)

    res_grid = MacroSolver(mod).solve(t_end_s=105.0, t_eval_s=np.arange(1.0, 106.0, 1.0))
    assert res_grid.termination.status == "numerical_failure"
    assert res_grid.termination.classification == "numerical"
    assert res_grid.termination.time_s > 85.0
    # Final saved state must match termination time (not lag at last integer output knot)
    assert res_grid.times_s[-1] == pytest.approx(res_grid.termination.time_s, abs=1e-9)
    audit_conservation(res_grid, water_tol=1e-8, energy_tol=1e-8, charge_tol=1e-8, species_tol=1e-7)


def test_init_rf_conductance_row_scaling_and_bypasses() -> None:
    """Conductance-scaled algebraic init resists float64 ULP floor and never masks real failure."""
    from dataclasses import replace

    import numpy as np

    from pemfrost.core import SolverConvergenceError
    from pemfrost.diagnostics import audit_conservation
    from pemfrost.macro import ConstantPower, LayerStack, MacroSolver, PiecewiseProfile

    # Trigger case: refined CL grid where unscaled phi_s ULP floor exceeds 1e-8 A/m^2
    fine_stack = LayerStack.huo2019_mea(n_cl=12, cl_grading_ratio=2.0)
    m_fine = MacroModel(
        "huo2019",
        stack=fine_stack,
        protocol=ConstantPower(650.0),
        overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15},
    )
    s_fine = MacroSolver(m_fine)
    x0_f = m_fine.initial_differential_state()
    z0_f = s_fine.initialize_algebraic(x0_f)
    ev_f = m_fine.evaluate_system(0.0, x0_f, z0_f)
    assert float(np.max(np.abs(ev_f.alg / s_fine._alg_row_scales))) < 1e-8
    assert abs(float(ev_f.voltage_v * ev_f.current_a_per_m2) - 650.0) < 1e-8

    # Bypass 1: 100x higher electronic conductivity + fine CL (unscaled ULP floor ~1e-6 A/m^2)
    high_sig_layers = tuple(
        replace(layer, sigma_s=layer.sigma_s * 100.0 if layer.sigma_s > 0 else 0.0)
        for layer in fine_stack.layers
    )
    m_hs = MacroModel(
        "huo2019",
        stack=LayerStack(high_sig_layers),
        protocol=ConstantPower(650.0),
        overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15},
    )
    s_hs = MacroSolver(m_hs)
    x0_hs = m_hs.initial_differential_state()
    z0_hs = s_hs.initialize_algebraic(x0_hs)
    ev_hs = m_hs.evaluate_system(0.0, x0_hs, z0_hs)
    assert float(np.max(np.abs(ev_hs.alg / s_hs._alg_row_scales))) < 1e-8
    assert abs(float(ev_hs.voltage_v * ev_hs.current_a_per_m2) - 650.0) < 1e-8

    # Bypass 2: physically infeasible power demand must still fail loudly (no masking)
    m_infeasible = MacroModel(
        "huo2019",
        protocol=ConstantPower(5.0e5),
        overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15},
    )
    with pytest.raises(SolverConvergenceError):
        MacroSolver(m_infeasible).initialize_algebraic(m_infeasible.initial_differential_state())

    # Bypass 3: power ramp starting at 0 W/m^2 with non-zero contact resistance
    res_pr = solve_macro(
        "huo2019",
        t_end_s=5.0,
        protocol=PiecewiseProfile((0.0, 2.0, 5.0), (0.0, 500.0, 500.0), mode="power"),
        overrides={
            "macro.t_init": 263.15,
            "macro.t_ambient": 263.15,
            "electrochem.contact_resistance": 1.0e-4,
        },
    )
    assert res_pr.termination.classification == "physical"
    audit_conservation(res_pr, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9, species_tol=1e-7)

    # Bypass 4: reinitialize_algebraic at t_s > 0 converges to exact algebraic root
    z_re = s_fine.reinitialize_algebraic(x0_f, z0_f * 0.95, t_s=2.0)
    assert float(np.max(np.abs(z_re[:-1] - z0_f[:-1]))) < 1e-12
    assert abs(float(z_re[-1] - z0_f[-1])) / abs(float(z0_f[-1])) < 1e-12
