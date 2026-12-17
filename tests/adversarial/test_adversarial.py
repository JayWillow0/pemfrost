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
