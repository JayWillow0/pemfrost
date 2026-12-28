"""Conservation, physical-invariance, and adversarial tests for online two-way coupling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pemfrost.bridge import (
    OnlineCouplingConfig,
    OnlineMacroMicroCoupler,
    build_spatial_slice_map,
    run_online_coupled_cold_start,
)
from pemfrost.core.exceptions import ParameterError
from pemfrost.diagnostics import audit_conservation
from pemfrost.macro import (
    ConstantCurrent,
    ExternalCellFieldSpec,
    MacroModel,
    MacroSolver,
    solve_macro,
)
from pemfrost.micro import build_cl_mpl_composite, build_cl_standard


def test_zero_ice_online_coupling_matches_uncoupled_macro() -> None:
    """Under zero-ice warm conditions (+20 C), relative_to_dry online coupling matches macro exactly."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    overrides = {
        "macro.t_init": 293.15,
        "macro.t_ambient": 293.15,
        "macro.lambda_init": 6.0,
    }
    res_unc = solve_macro(
        "standard",
        t_end_s=4.0,
        overrides=overrides,
        protocol=ConstantCurrent(1000.0),
    )
    res_onl = run_online_coupled_cold_start(
        "standard",
        net,
        t_end_s=4.0,
        overrides=overrides,
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=1.0,
            zero_ice_calibration_mode="relative_to_dry",
        ),
    )
    v_diff_mv = (
        abs(
            float(res_unc.scalars["voltage_v"][-1])
            - float(res_onl.macro_result.scalars["voltage_v"][-1])
        )
        * 1e3
    )
    assert v_diff_mv < 0.1
    audit_conservation(
        res_onl.macro_result,
        water_tol=1e-7,
        energy_tol=1e-7,
        charge_tol=1e-7,
        species_tol=1e-6,
    )


def test_online_explicit_and_picard_conservation_and_slice_isolation() -> None:
    """Both explicit_event and picard_tight conserve mass/energy/O2 and isolate CL vs MPL slices."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    sm = build_spatial_slice_map(model.stack, net, couple_mpl=True)

    # CL pores map strictly to CL slices and MPL pores strictly to MPL slices
    cl_mask = net.region_mask("CL")
    mpl_mask = net.region_mask("MPL")
    assert sm.n_ccl_slices == 3
    assert len(sm.cmpl_cell_indices) == 2
    assert sm.n_slices == 5
    for k in range(sm.n_slices):
        p_idx = sm.slice_pore_indices[k]
        assert p_idx.size > 0
        if sm.slice_is_cl[k]:
            assert bool(np.all(cl_mask[p_idx]))
        else:
            assert bool(np.all(mpl_mask[p_idx]))

    res_exp = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net,
        t_end_s=25.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            dt_step_s=1.0,
            relax_alpha=0.5,
            ice_trigger_tol=0.005,
        ),
    )
    res_pic = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net,
        t_end_s=25.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=1.0,
            relax_alpha=0.5,
            picard_max_iter=8,
            picard_tol=1e-3,
            snapshot_times_s=(0.0, 12.0, 25.0),
        ),
    )
    assert len(res_pic.snapshots) >= 3
    snap_end = res_pic.snapshots[sorted(res_pic.snapshots.keys())[-1]]
    assert snap_end.c_o2_pore.shape == (net.n_pores,)
    assert snap_end.s_i_pore.shape == (net.n_pores,)
    assert snap_end.transport.percolation.pore_pt_activity.shape == (net.n_pores,)

    for res in (res_exp, res_pic):
        m = res.macro_result
        assert m.termination.classification == "physical"
        assert res.n_micro_updates >= 2
        assert res.micro_o2_max_rel_residual < 1e-8
        assert res.d_o2_rel_history.shape == (m.times_s.size, sm.n_slices)
        assert res.f_ecsa_history.shape == (m.times_s.size, sm.n_ccl_slices)
        # Exact Rayleigh monotonicity: freezing must never inflate total series or global D_eff
        dz = sm.slice_thickness_m
        d_ser = float(np.sum(dz)) / np.sum(dz[None, :] / res.d_o2_rel_history, axis=1)
        assert float(np.max(d_ser / max(float(d_ser[0]), 1e-12))) <= 1.0 + 1e-6
        assert (
            float(
                np.max(
                    res.micro_d_global_history / max(float(res.micro_d_global_history[0]), 1e-12)
                )
            )
            <= 1.0 + 1e-6
        )
        # Individual slice Dirichlet diffusivity stays bounded (allowing tiny 3D lateral redistribution)
        d_norm = res.d_o2_rel_history / np.maximum(res.d_o2_rel_history[0:1, :], 1e-12)
        assert float(np.max(d_norm)) <= 1.0 + 1e-2
        audit_conservation(
            m,
            water_tol=1e-7,
            energy_tol=1e-7,
            charge_tol=1e-7,
            species_tol=1e-6,
        )

    assert res_pic.n_picard_iters_total >= 1
    assert float(np.mean(res_pic.picard_iters_per_step[1:])) < 5.0
    # Both coupling modes agree closely on voltage and ice trajectory over 25 s
    v_gap_mv = (
        abs(
            float(res_exp.macro_result.scalars["voltage_v"][-1])
            - float(res_pic.macro_result.scalars["voltage_v"][-1])
        )
        * 1e3
    )
    assert v_gap_mv < 5.0


def test_online_coupling_bypasses_monotonic_freezing_ice_wall_and_guards() -> None:
    """Adversarial bypass checks: hysteresis-free freezing, ice-wall cutoff, and input guards."""
    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            use_gibbs_thomson=False,
        ),
    )
    sm = coupler.slice_map
    t_cold = np.full(sm.n_slices, 253.15, dtype=float)
    sl_zero = np.zeros(sm.n_slices, dtype=float)

    # Bypass 1: Deterministic monotonic freezing (no pore unfreezes when s_i increases)
    _, si_low = coupler._assign_slice_saturations(
        t_cold, sl_zero, np.full(sm.n_slices, 0.25, dtype=float)
    )
    _, si_high = coupler._assign_slice_saturations(
        t_cold, sl_zero, np.full(sm.n_slices, 0.55, dtype=float)
    )
    assert bool(np.all(si_high >= si_low - 1e-12))

    # Bypass 2: Interfacial MPL ice-wall blocks upstream CL slices even when CL slices have s_i = 0
    si_wall = np.zeros(sm.n_slices, dtype=float)
    si_wall[sm.n_ccl_slices :] = 1.0  # completely freeze MPL slices while CL slices remain 0
    d_wall, f_wall, d_glob_wall, _, _ = coupler._evaluate_micro_raw(
        t_slice=t_cold,
        p_slice=np.full(sm.n_slices, 101325.0, dtype=float),
        s_l_slice=sl_zero,
        s_i_slice=si_wall,
        eta_ccl_slice=np.full(sm.n_ccl_slices, -0.3, dtype=float),
        c_o2_gdl_mpl=5.0,
        solve_reactive=False,
    )
    assert d_glob_wall == 0.0
    assert float(np.max(f_wall)) == 0.0
    assert float(np.max(d_wall[: sm.n_ccl_slices])) == 0.0

    # Bypass 3: CL-only absolute mode works cleanly on single-layer CL network
    cl_only = build_cl_standard(n_pores=250, seed=11)
    res_abs = run_online_coupled_cold_start(
        "standard",
        cl_only,
        t_end_s=5.0,
        overrides={"macro.t_init": 263.15, "macro.t_ambient": 263.15, "macro.lambda_init": 5.5},
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            dt_step_s=1.0,
            couple_mpl=False,
            zero_ice_calibration_mode="absolute",
        ),
    )
    assert res_abs.slice_map.cmpl_cell_indices == ()
    audit_conservation(
        res_abs.macro_result,
        water_tol=1e-7,
        energy_tol=1e-7,
        charge_tol=1e-7,
        species_tol=1e-6,
    )

    # Bypass 4: Strict parameter & ext_params length guards (no silent fallback)
    with pytest.raises(ParameterError):
        OnlineCouplingConfig(relax_alpha=0.0)
    with pytest.raises(ParameterError):
        OnlineCouplingConfig(coupling_mode="invalid")  # type: ignore[arg-type]

    spec = ExternalCellFieldSpec(fields=(("ecsa_c", sm.ccl_cell_indices),))
    solver_ext = MacroSolver(model, ext_param_spec=spec)
    x0 = model.initial_differential_state()
    with pytest.raises(ValueError, match="ext_params"):
        solver_ext.initialize_algebraic(x0)
    with pytest.raises(ValueError, match="Expected ext_params"):
        solver_ext.initialize_algebraic(x0, ext_params=np.ones(1))
    solver_plain = MacroSolver(model)
    with pytest.raises(ValueError, match="without ext_param_spec"):
        solver_plain.initialize_algebraic(x0, ext_params=np.ones(1))


def test_online_coupling_picard_nonconvergence_dirichlet_equivalence_and_overflow_resilience() -> (
    None
):
    """Adversarial checks for non-silent Picard convergence, Dirichlet slice D_eff, and overflow."""
    from pemfrost.macro import SolverOptions, default_events

    net = build_cl_mpl_composite(n_pores_cl=300, n_pores_mpl=450, seed=42)
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            use_gibbs_thomson=True,
            zero_ice_calibration_mode="relative_to_dry",
        ),
    )
    sm = coupler.slice_map
    lz_tot = float(sm.slice_z_edges_m[-1] - sm.slice_z_edges_m[0])

    # 1. Exact Dirichlet series equivalence: 1D slice series diffusivity == 3D Laplacian d_global
    t_cold = np.full(sm.n_slices, 253.15, dtype=float)
    p_cold = np.full(sm.n_slices, 101325.0, dtype=float)
    eta_c = np.full(sm.n_ccl_slices, -0.45, dtype=float)
    for si_vec in (
        np.zeros(sm.n_slices, dtype=float),
        np.array([0.65, 0.45, 0.25, 0.0, 0.0], dtype=float),
    ):
        d_raw, _, d_glob, _, _ = coupler._evaluate_micro_raw(
            t_slice=t_cold,
            p_slice=p_cold,
            s_l_slice=np.zeros(sm.n_slices, dtype=float),
            s_i_slice=si_vec,
            eta_ccl_slice=eta_c,
            c_o2_gdl_mpl=10.0,
            solve_reactive=False,
        )
        d_series = lz_tot / float(np.sum(sm.slice_thickness_m / d_raw))
        assert d_series == pytest.approx(d_glob, rel=1e-9)

    # 2. Direct invalid saturation inputs raise ParameterError (no silent clipping)
    with pytest.raises(ParameterError, match="exceeded 1.0"):
        coupler._assign_slice_saturations(
            t_cold, np.full(sm.n_slices, 0.6), np.full(sm.n_slices, 0.5)
        )
    with pytest.raises(ParameterError, match="Negative slice saturation"):
        coupler._assign_slice_saturations(
            t_cold, np.full(sm.n_slices, -0.05), np.zeros(sm.n_slices)
        )

    # 3. Gibbs-Thomson warm-subzero conservation: unfrozen excess converts to supercooled
    #    liquid with exact water mass conservation (rho_i / rho_l) and real audited residual.
    from pemfrost.physics.transport import (
        water_density_ice_constant,
        water_density_liquid_constant,
    )

    t_warm_sub = np.full(sm.n_slices, 273.05, dtype=float)  # -0.1 C: only largest pores can freeze
    si_req = np.array([0.65, 0.65, 0.65, 0.0, 0.0], dtype=float)
    sl_p, si_p = coupler._assign_slice_saturations(t_warm_sub, np.zeros(sm.n_slices), si_req)
    assert coupler._last_gt_unfrozen_fraction > 0.25
    assert coupler._last_projection_mass_rel_residual < 1e-12
    rho_l_w = float(water_density_liquid_constant(273.05))
    rho_i_w = float(water_density_ice_constant(273.05))
    for k in range(sm.n_ccl_slices):
        p_idx = sm.slice_pore_indices[k]
        v_k = net.pore_volume[p_idx]
        m_act = float(np.sum(v_k * (rho_i_w * si_p[p_idx] + rho_l_w * sl_p[p_idx])))
        m_req = float(np.sum(v_k) * rho_i_w * si_req[k])
        assert m_act == pytest.approx(m_req, rel=1e-12)
        tot_sat_k = float(np.sum(v_k * (si_p[p_idx] + sl_p[p_idx])) / np.sum(v_k))
        assert tot_sat_k < float(si_req[k])  # liquid occupies less volume than equal-mass ice

    # Fully non-freezable temperature (273.15 K) and near-zero negative BDF noise sanitization
    t_melt = np.full(sm.n_slices, 273.15, dtype=float)
    sl_m, si_m = coupler._assign_slice_saturations(
        t_melt, np.full(sm.n_slices, -1e-9), np.array([0.5, 0.5, 0.5, 0.0, 0.0])
    )
    assert float(np.max(si_m)) == 0.0
    assert coupler._last_projection_mass_rel_residual < 1e-12
    assert float(np.sum(net.pore_volume * sl_m) * rho_l_w) == pytest.approx(
        float(
            sum(
                np.sum(net.pore_volume[sm.slice_pore_indices[k]]) * 0.5 * rho_i_w
                for k in range(sm.n_ccl_slices)
            )
        ),
        rel=1e-12,
    )

    # 4. Forced mid-run unrecoverable Picard non-convergence stops with numerical_failure
    #    and returns all prior valid states with exact conservation budgets
    res_nc = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net,
        t_end_s=60.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=2.0,
            picard_max_iter=1,
            picard_tol=5e-3,
        ),
        solver_options=SolverOptions(dt_min_s=0.5),
    )
    m_nc = res_nc.macro_result
    assert m_nc.termination.status == "numerical_failure"
    assert m_nc.termination.classification == "numerical"
    assert "Picard failed to converge" in m_nc.termination.message
    assert res_nc.n_picard_backoffs >= 1
    assert m_nc.times_s.size >= 5
    assert m_nc.times_s[-1] == pytest.approx(m_nc.termination.time_s, abs=1e-9)
    assert res_nc.max_picard_residual <= 5e-3
    audit_conservation(m_nc, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    # 5. Normal dt=2.0 s run backs off on stiff step instead of silently accepting unconverged Picard,
    #    records full micro manifest metadata, and keeps aligned reactive O2 diagnostic near 1000 A/m^2
    res_dt2 = run_online_coupled_cold_start(
        "tajiri2007_minus20c_calibrated",
        net,
        t_end_s=100.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=2.0,
            picard_max_iter=8,
            picard_tol=1e-3,
        ),
    )
    m_dt2 = res_dt2.macro_result
    assert m_dt2.termination.status == "event:pore_blockage"
    assert m_dt2.termination.classification == "physical"
    assert res_dt2.max_picard_residual <= 1e-3
    # Aligned reactive O2 diagnostic at t=0 matches macro current (no 10x dry basis mismatch)
    assert 900.0 <= float(res_dt2.micro_reactive_current_history[0]) <= 1100.0
    assert m_dt2.manifest.seed == 42
    assert m_dt2.manifest.closures["micro_geometry_hash"] == net.geometry_hash()
    assert m_dt2.manifest.closures["micro_region_names"] == list(net.region_names)
    audit_conservation(m_dt2, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)

    # 6. Mid-run overflow resilience: disabling pore_blockage triggers domain_guard_pore_overflow
    #    (never crashes with uncaught ParameterError) and returns all valid pre-overflow states
    ev_no_pb = [ev for ev in default_events() if ev.name != "pore_blockage"]
    m_ov = MacroModel(
        "standard",
        overrides={
            "macro.t_init": 253.15,
            "macro.t_ambient": 253.15,
            "macro.lambda_init": 8.0,
            "macro.bc.cathode.vapor": "dead_end",
        },
        events=ev_no_pb,
    )
    res_ov = OnlineMacroMicroCoupler(
        m_ov,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=1.0,
            ecsa_floor=0.2,
            d_rel_floor=0.05,
        ),
    ).run(t_end_s=80.0)
    assert res_ov.macro_result.termination.classification in ("domain_guard", "numerical")
    assert res_ov.macro_result.times_s.size >= 5
    audit_conservation(
        res_ov.macro_result, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )


def test_joint_event_refinement_replay_snapshot_and_manifest_provenance() -> None:
    """Terminal event state must simultaneously satisfy event root, Picard tolerance, and snapshot parity."""
    from pemfrost.macro import SolverOptions

    net = build_cl_mpl_composite(n_pores_cl=250, n_pores_mpl=350, mpl_thickness_m=30.0e-6, seed=42)
    cfg = OnlineCouplingConfig(
        coupling_mode="picard_tight",
        dt_step_s=2.0,
        picard_max_iter=8,
        picard_tol=1e-3,
        zero_ice_calibration_mode="relative_to_dry",
        snapshot_times_s=(0.0, 30.0),
    )
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=cfg,
        solver_options=SolverOptions(dt_max_s=1.0),
    )
    res = coupler.run(t_end_s=110.0)
    m = res.macro_result
    assert m.termination.status == "event:pore_blockage"
    assert m.termination.classification == "physical"
    assert res.max_picard_residual <= cfg.picard_tol

    # Manifest carries a valid 64-hex-char SHA-256 package source hash
    assert len(m.manifest.source_hash) == 64
    assert all(ch in "0123456789abcdef" for ch in m.manifest.source_hash)

    # Independent replay at terminal state satisfies Picard tolerance (not just history overwrite)
    t_end = float(m.times_s[-1])
    snap_end = res.snapshots[t_end]
    assert snap_end.transport.relative_diffusivity == pytest.approx(
        float(res.micro_d_global_history[-1]), rel=1e-12
    )
    assert snap_end.freezing.initial_mass_kg > 0.0
    assert snap_end.freezing.mass_rel_residual < 1e-12

    # Re-evaluate micro feedback directly at terminal macro diagnostics
    sm = coupler.slice_map
    idx_all = np.asarray(sm.coupled_cell_indices, dtype=np.int64)
    idx_ccl = np.asarray(sm.ccl_cell_indices, dtype=np.int64)
    d_replay, f_replay, d_glob_replay, _, _ = coupler.evaluate_micro_feedback(
        {
            "T": m.fields["T_all"][-1],
            "P_gas": np.full(model.stack.n_cells, model.params.get_constant("macro.p_cathode")),
            "s_l": m.fields["s_l_all"][-1],
            "s_i": m.fields["s_i_all"][-1],
            "eta_cell": np.full(model.stack.n_cells, -0.45),
            "c_o2": m.fields["c_o2_all"][-1],
        }
    )
    d_stored = res.d_o2_rel_history[-1]
    f_stored = res.f_ecsa_history[-1]
    res_d = float(
        np.max(
            np.abs(d_replay - d_stored)
            / np.maximum(np.maximum(d_replay, d_stored), cfg.d_rel_floor)
        )
    )
    res_f = float(
        np.max(
            np.abs(f_replay - f_stored) / np.maximum(np.maximum(f_replay, f_stored), cfg.ecsa_floor)
        )
    )
    assert max(res_d, res_f) <= cfg.picard_tol
    assert d_glob_replay == pytest.approx(float(res.micro_d_global_history[-1]), rel=1e-12)
    max_sat_end = float(np.max(m.fields["s_i_all"][-1, idx_ccl] + m.fields["s_l_all"][-1, idx_ccl]))
    assert 0.98 - 1e-6 <= max_sat_end <= 0.98 + 1e-3
    assert idx_all.size == sm.n_slices
    audit_conservation(m, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)


def test_event_refinement_fault_injection_preserves_order_and_never_silently_falls_back() -> None:
    """Fault injection on MacroSolver and OnlineMacroMicroCoupler must never swap events or fake convergence."""
    from pemfrost.macro import EventSpec, SolverOptions

    def _make_events(reverse: bool = False) -> list[EventSpec]:
        ev1 = EventSpec(
            name="early_root",
            description="Analytical root at t=0.15 s",
            indicator=lambda d: 0.15 - float(d["time_s"]),
            classification="physical",
            terminal=True,
        )
        ev2 = EventSpec(
            name="late_root",
            description="Analytical root at t=0.37 s",
            indicator=lambda d: 0.37 - float(d["time_s"]),
            classification="physical",
            terminal=True,
        )
        return [ev2, ev1] if reverse else [ev1, ev2]

    # 1. MacroSolver: normal case returns early_root regardless of registration order
    for rev in (False, True):
        m = MacroModel("standard", events=_make_events(reverse=rev))
        s = MacroSolver(m, options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5))
        res = s.solve(t_end_s=1.0)
        assert res.termination.status == "event:early_root"
        assert res.termination.time_s == pytest.approx(0.15, abs=5e-4)

    # 2. MacroSolver: exception on early_root MUST NOT let late_root win
    m_f1 = MacroModel("standard", events=_make_events(reverse=False))
    s_f1 = MacroSolver(m_f1, options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5))
    orig_ref = s_f1._refine_event

    def _fail_early(t_lo, x_lo, z_lo, dt_full, event):
        if event.name == "early_root":
            raise RuntimeError("Injected failure on earliest event")
        return orig_ref(t_lo, x_lo, z_lo, dt_full, event)

    s_f1._refine_event = _fail_early  # type: ignore[method-assign]
    res_f1 = s_f1.solve(t_end_s=1.0)
    assert res_f1.termination.status == "numerical_failure"
    assert res_f1.termination.classification == "numerical"
    assert res_f1.termination.event_name is None

    # 3. MacroSolver: bisection midpoint failure at dt_min_s MUST NOT silently return 0.5 s as physical
    m_f2 = MacroModel("standard", events=_make_events(reverse=False))
    s_f2 = MacroSolver(m_f2, options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5))
    orig_step = s_f2._step_idas

    def _fail_mid(t_start, dt, x, z, *, ext_params=None):
        if abs(t_start + dt - 0.25) < 1e-9:
            raise RuntimeError("Injected bisection midpoint failure")
        return orig_step(t_start, dt, x, z, ext_params=ext_params)

    s_f2._step_idas = _fail_mid  # type: ignore[method-assign]
    res_f2 = s_f2.solve(t_end_s=1.0)
    assert res_f2.termination.status == "numerical_failure"
    assert res_f2.termination.classification == "numerical"

    # 4. OnlineMacroMicroCoupler (picard_tight & explicit_event): same guarantees
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, seed=42)
    for mode in ("picard_tight", "explicit_event"):
        m_on = MacroModel("standard", events=_make_events(reverse=False))
        coupler = OnlineMacroMicroCoupler(
            m_on,
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5),
        )
        res_ok = coupler.run(t_end_s=1.0)
        assert res_ok.macro_result.termination.status == "event:early_root"
        assert res_ok.macro_result.termination.time_s == pytest.approx(0.15, abs=5e-4)

        # Inject failure on early_root -> must return numerical_failure, never late_root
        coupler_bad = OnlineMacroMicroCoupler(
            m_on,
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5),
        )
        if mode == "picard_tight":
            orig_ce = coupler_bad._refine_coupled_event

            def _fail_ce(t_lo, x_lo, z_lo, diag_lo, dt_full, ev, p_lo, full_sub, _orig=orig_ce):
                if ev.name == "early_root":
                    raise RuntimeError("Injected coupled failure on early_root")
                return _orig(t_lo, x_lo, z_lo, diag_lo, dt_full, ev, p_lo, full_sub)

            coupler_bad._refine_coupled_event = _fail_ce  # type: ignore[method-assign]
        else:
            orig_re = coupler_bad.solver.refine_event

            def _fail_re(t_lo, x_lo, z_lo, dt_full, ev, *, ext_params=None, _orig=orig_re):
                if ev.name == "early_root":
                    raise RuntimeError("Injected explicit failure on early_root")
                return _orig(t_lo, x_lo, z_lo, dt_full, ev, ext_params=ext_params)

            coupler_bad.solver.refine_event = _fail_re  # type: ignore[method-assign]

        res_bad = coupler_bad.run(t_end_s=1.0)
        assert res_bad.macro_result.termination.status == "numerical_failure"
        assert res_bad.macro_result.termination.classification == "numerical"
        assert res_bad.macro_result.termination.event_name is None


def test_aligned_mpl_thickness_and_shared_d_o2_exact_series_resistance_identity() -> None:
    """When network MPL thickness matches macro stack (30 um), 1D macro resistance equals 3D PNM resistance."""
    net = build_cl_mpl_composite(
        n_pores_cl=250, n_pores_mpl=350, cl_thickness_m=10.0e-6, mpl_thickness_m=30.0e-6, seed=42
    )
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            zero_ice_calibration_mode="absolute",
            solve_reactive_o2_diagnostic=False,
        ),
    )
    sm = coupler.slice_map
    t_val = 253.15
    p_val = 101325.0
    d_mol_macro = float(model.params.evaluate("gas.diffusivity.o2", t_val, p_val, model.params))
    slab_area = float(net.domain_size_m[0] * net.domain_size_m[1])
    lz_net = float(net.domain_size_m[2])
    dx_macro = model.stack.dx_m[np.asarray(sm.coupled_cell_indices, dtype=int)]
    assert np.allclose(dx_macro, sm.slice_thickness_m, rtol=1e-12)

    for si_level in (0.0, 0.35):
        d_raw, _, d_glob, _, _ = coupler._evaluate_micro_raw(
            t_slice=np.full(sm.n_slices, t_val),
            p_slice=np.full(sm.n_slices, p_val),
            s_l_slice=np.zeros(sm.n_slices),
            s_i_slice=np.full(sm.n_slices, si_level),
            eta_ccl_slice=np.full(sm.n_ccl_slices, -0.4),
            c_o2_gdl_mpl=10.0,
            solve_reactive=False,
        )
        r_macro_series = float(np.sum(dx_macro / (slab_area * d_mol_macro * d_raw)))
        r_3d_net = lz_net / (slab_area * d_mol_macro * d_glob)
        assert r_macro_series / r_3d_net == pytest.approx(1.0, rel=1e-10)


def test_cathode_cl_mpl_scoped_closures_do_not_alter_anode_or_gdl() -> None:
    """Scoped cathode_cl_mpl_closures must leave anode and GDL diffusivity/ECSA untouched."""
    base = MacroModel("tajiri2007_minus20c_calibrated")
    scoped = MacroModel(
        "tajiri2007_minus20c_calibrated",
        cathode_cl_mpl_closures={
            "gas.effective_diffusivity_factor": lambda eps, sl, si, r_p=None, params=None: 0.01,
            "electrochem.ecsa_availability": lambda si, sl=0.0, params=None: 0.25,
        },
    )
    x0 = base.initial_differential_state()
    z0_b = MacroSolver(base).initialize_algebraic(x0)
    z0_s = MacroSolver(scoped).initialize_algebraic(x0)
    ev_b = base.evaluate_system(0.0, x0, z0_b)
    ev_s = scoped.evaluate_system(0.0, x0, z0_s)
    # Anode H2 transport rate and anode Faradaic current are unaffected because
    # anode cells keep base Bruggeman & ECSA closures
    h2_slc = base.registry.diff_fields["q_h2"].slc
    np.testing.assert_allclose(ev_b.ode[h2_slc], ev_s.ode[h2_slc], rtol=1e-12, atol=1e-12)
    an_cl = np.flatnonzero(base.stack.is_anode_cl)
    np.testing.assert_allclose(
        np.asarray([float(ev_b.observables["j_rxn"][j]) for j in an_cl]),
        np.asarray([float(ev_s.observables["j_rxn"][j]) for j in an_cl]),
        rtol=1e-10,
        atol=1e-10,
    )
    # Cathode voltage shifts because cathode CL/MPL closures were applied
    assert abs(float(ev_b.voltage_v) - float(ev_s.voltage_v)) > 0.01


def test_explicit_event_post_sync_voltage_cutoff_not_missed() -> None:
    """Explicit online coupling must catch voltage_cutoff crossings occurring during algebraic sync."""
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    model = MacroModel(
        "tajiri2007_minus20c_calibrated",
        overrides={"macro.lambda_init": 2.9},
        protocol=ConstantCurrent(3025.0),
    )
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event",
            dt_step_s=1.0,
            relax_alpha=1.0,
            ice_trigger_tol=0.005,
            temp_trigger_tol_k=0.5,
            zero_ice_calibration_mode="absolute",
            solve_reactive_o2_diagnostic=False,
        ),
    )
    res = coupler.run(t_end_s=40.0)
    mres = res.macro_result
    assert mres.termination.status == "event:voltage_cutoff"
    assert mres.termination.classification == "physical"
    assert "post-step micro-macro algebraic sync" in mres.termination.message
    assert float(mres.times_s[-1]) == pytest.approx(32.0, abs=1e-9)
    assert float(mres.scalars["voltage_v"][-1]) <= 0.30
    assert float(mres.scalars["voltage_v"][-2]) > 0.30
    # No post-cutoff steps were accepted after crossing 0.30 V
    assert np.all(mres.scalars["voltage_v"][:-1] > 0.30)
    audit_conservation(mres, water_tol=1e-8, energy_tol=1e-8, charge_tol=1e-8, species_tol=1e-8)


def test_nonfinite_event_indicator_rejected_across_solvers() -> None:
    """A NaN event indicator must trigger numerical_failure and never allow a later event to win."""
    from pemfrost.macro.events import EventSpec
    from pemfrost.macro.solver import SolverOptions

    def _make_nan_events() -> list[EventSpec]:
        ev_nan = EventSpec(
            name="nan_early",
            description="Corrupted NaN indicator after t=0.05 s",
            indicator=lambda d: float("nan") if float(d["time_s"]) > 0.05 else 1.0,
            classification="physical",
            terminal=True,
        )
        ev_late = EventSpec(
            name="late_valid",
            description="Valid later event at t=0.30 s",
            indicator=lambda d: 0.30 - float(d["time_s"]),
            classification="physical",
            terminal=True,
        )
        return [ev_nan, ev_late]

    # 1. MacroSolver
    m_macro = MacroModel("standard", events=_make_nan_events())
    s_macro = MacroSolver(
        m_macro, options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5)
    )
    res_m = s_macro.solve(t_end_s=1.0)
    assert res_m.termination.status == "numerical_failure"
    assert res_m.termination.classification == "numerical"
    assert res_m.termination.event_name is None

    # 2. OnlineMacroMicroCoupler in both picard_tight and explicit_event
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, seed=42)
    for mode in ("picard_tight", "explicit_event"):
        m_on = MacroModel("standard", events=_make_nan_events())
        coupler = OnlineMacroMicroCoupler(
            m_on,
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5),
        )
        res_on = coupler.run(t_end_s=1.0)
        assert res_on.macro_result.termination.status == "numerical_failure"
        assert res_on.macro_result.termination.classification == "numerical"
        assert res_on.macro_result.termination.event_name is None


def test_online_event_reversed_order_midpoint_failure_and_left_state_consistency() -> None:
    """Online modes must obey reversed registration, reject midpoint failures, and match left-state re-integration."""
    from pemfrost.macro.events import EventSpec
    from pemfrost.macro.solver import SolverOptions

    def _make_reversed_events() -> list[EventSpec]:
        ev_early = EventSpec(
            name="early_root",
            description="Analytical root at t=0.15 s",
            indicator=lambda d: 0.15 - float(d["time_s"]),
            classification="physical",
            terminal=True,
        )
        ev_late = EventSpec(
            name="late_root",
            description="Analytical root at t=0.37 s",
            indicator=lambda d: 0.37 - float(d["time_s"]),
            classification="physical",
            terminal=True,
        )
        return [ev_late, ev_early]

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, seed=42)
    for mode in ("picard_tight", "explicit_event"):
        # Reversed registration still resolves early_root cleanly
        m_rev = MacroModel("standard", events=_make_reversed_events())
        coupler = OnlineMacroMicroCoupler(
            m_rev,
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5),
        )
        res = coupler.run(t_end_s=1.0)
        mres = res.macro_result
        assert mres.termination.status == "event:early_root"
        assert mres.termination.time_s == pytest.approx(0.15, abs=5e-4)

        # Verify committed terminal state matches direct re-integration from left state (t=0)
        x0 = m_rev.initial_differential_state()
        p_term = coupler._pack_ext_params(res.d_o2_rel_history[-1], res.f_ecsa_history[-1])
        z0 = coupler.solver.initialize_algebraic(x0, ext_params=p_term, t_s=0.0)
        _, _, _, diag_re = coupler.solver.step_once(
            0.0, float(mres.times_s[-1]), x0, z0, ext_params=p_term
        )
        assert float(mres.scalars["voltage_v"][-1]) == pytest.approx(
            float(diag_re["voltage_v"]), abs=5e-4
        )

        # Injected bisection midpoint failure at dt_min_s must return numerical_failure
        m_mid = MacroModel("standard", events=_make_reversed_events())
        coupler_mid = OnlineMacroMicroCoupler(
            m_mid,
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=0.5),
        )
        orig_step = coupler_mid.solver._step_idas

        def _fail_midpoint(t_start, dt, x, z, *, ext_params=None, _orig=orig_step):
            if abs(t_start + dt - 0.25) < 1e-9:
                raise RuntimeError("Injected bisection midpoint failure")
            return _orig(t_start, dt, x, z, ext_params=ext_params)

        coupler_mid.solver._step_idas = _fail_midpoint  # type: ignore[method-assign]
        res_mid = coupler_mid.run(t_end_s=1.0)
        assert res_mid.macro_result.termination.status == "numerical_failure"
        assert res_mid.macro_result.termination.classification == "numerical"


def test_online_micro_update_counter_exact_on_failed_refinement_and_snapshots() -> None:
    """n_micro_updates must match exact external evaluation count even after failed refinement retries."""
    from pemfrost.macro.events import EventSpec
    from pemfrost.macro.solver import SolverOptions

    ev = EventSpec(
        name="target_root",
        description="Synthetic root at t=0.65 s",
        indicator=lambda d: 0.65 - float(d["time_s"]),
        classification="physical",
        terminal=True,
    )
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, seed=42)
    model = MacroModel("standard", events=[ev])
    coupler = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            dt_step_s=1.0,
            solve_reactive_o2_diagnostic=False,
            snapshot_times_s=(0.0,),
        ),
        solver_options=SolverOptions(dt_initial_s=1.0, dt_max_s=1.0, dt_min_s=0.25),
    )

    # Spy on actual evaluate_micro_feedback invocations
    external_calls = 0
    orig_eval = coupler.evaluate_micro_feedback

    def _counted_eval(diag):
        nonlocal external_calls
        external_calls += 1
        return orig_eval(diag)

    coupler.evaluate_micro_feedback = _counted_eval  # type: ignore[method-assign]

    # Inject a deterministic refinement failure at the second midpoint (t=0.75 s) of the
    # coarse dt=1.0 s bracket after midpoint t=0.5 s already ran micro evaluations, forcing
    # _refine_coupled_event to raise, back off to dt=0.5 s, and record failed-refinement updates.
    orig_step = coupler.solver._step_idas

    def _fail_second_mid(t_start, dt, x, z, *, ext_params=None):
        if abs(t_start) < 1e-12 and abs(dt - 0.75) < 1e-9:
            raise RuntimeError("Injected refinement midpoint failure on coarse bracket")
        return orig_step(t_start, dt, x, z, ext_params=ext_params)

    coupler.solver._step_idas = _fail_second_mid  # type: ignore[method-assign]
    res = coupler.run(t_end_s=1.0)
    assert res.macro_result.termination.status == "event:target_root"
    assert res.n_micro_updates == external_calls
    assert res.n_failed_refinements >= 1
    assert res.n_failed_refinement_updates > 0
    assert res.n_picard_backoffs >= 1
    assert res.n_step_backoffs >= res.n_picard_backoffs
    assert 0.0 in res.snapshots


def test_empty_slice_raises_parameter_error_no_duplicate_pores() -> None:
    """Fine macro stacks that leave a micro slice with zero pores must raise ParameterError."""
    from pemfrost.macro import LayerStack

    net = build_cl_standard(n_pores=50, seed=7)
    fine_stack = LayerStack.default_mea(n_cl=48)
    with pytest.raises(ParameterError, match="contains 0 pores"):
        build_spatial_slice_map(fine_stack, net, couple_mpl=False)


def test_manifest_distinguishes_stack_geometry_and_cathode_scoped_closures() -> None:
    """Non-output RunManifest must distinguish mesh refinements and cathode_cl_mpl_closures."""
    from pemfrost.macro import LayerStack

    res_base = solve_macro("tajiri2007_minus20c_calibrated", t_end_s=0.5)
    res_fine = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        stack=LayerStack.default_mea(n_cl=5, cl_grading_ratio=1.5),
    )
    res_scoped_a = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={
            "gas.effective_diffusivity_factor": lambda eps, sl, si, r_p=None, params=None: 0.05,
        },
    )
    res_scoped_b = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={
            "gas.effective_diffusivity_factor": lambda eps, sl, si, r_p=None, params=None: 0.02,
        },
    )

    assert res_base.manifest.config_hash != res_fine.manifest.config_hash
    assert (
        res_base.manifest.closures["stack_n_cells"] != res_fine.manifest.closures["stack_n_cells"]
    )
    assert (
        res_base.manifest.closures["stack_geometry_hash"]
        != res_fine.manifest.closures["stack_geometry_hash"]
    )
    assert res_base.manifest.config_hash != res_scoped_a.manifest.config_hash
    assert res_scoped_a.manifest.config_hash != res_scoped_b.manifest.config_hash
    assert res_scoped_a.manifest.closures["cathode_cl_mpl_closures"] != {}
    assert (
        res_scoped_a.manifest.closures["cathode_cl_mpl_closures"]
        != res_scoped_b.manifest.closures["cathode_cl_mpl_closures"]
    )


def test_localize_cl_slices_exact_uniform_parity_and_gradient_isolation() -> None:
    """Localized CL slice parity mode must match full 3D online identically on uniform CL states."""
    net = build_cl_mpl_composite(
        n_pores_cl=250, n_pores_mpl=350, cl_thickness_m=10.0e-6, mpl_thickness_m=30.0e-6, seed=42
    )
    model = MacroModel("tajiri2007_minus20c_calibrated", overrides={"macro.lambda_init": 2.9})
    c_full = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            localize_cl_slices=False,
            solve_reactive_o2_diagnostic=False,
        ),
    )
    c_loc = OnlineMacroMicroCoupler(
        model,
        net,
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight",
            localize_cl_slices=True,
            solve_reactive_o2_diagnostic=False,
        ),
    )
    sm = c_full.slice_map
    t_arr = np.full(sm.n_slices, 253.15)
    p_arr = np.full(sm.n_slices, 101325.0)
    eta_arr = np.full(sm.n_ccl_slices, -0.4)

    # 1. Uniform CL saturation -> bit-for-bit identical diffusivity and ECSA
    si_unif = np.zeros(sm.n_slices)
    si_unif[: sm.n_ccl_slices] = 0.48
    d_full_u, f_full_u, _, _, _ = c_full._evaluate_micro_raw(
        t_slice=t_arr,
        p_slice=p_arr,
        s_l_slice=np.zeros(sm.n_slices),
        s_i_slice=si_unif,
        eta_ccl_slice=eta_arr,
        c_o2_gdl_mpl=10.0,
        solve_reactive=False,
    )
    d_loc_u, f_loc_u, _, _, _ = c_loc._evaluate_micro_raw(
        t_slice=t_arr,
        p_slice=p_arr,
        s_l_slice=np.zeros(sm.n_slices),
        s_i_slice=si_unif,
        eta_ccl_slice=eta_arr,
        c_o2_gdl_mpl=10.0,
        solve_reactive=False,
    )
    np.testing.assert_allclose(d_loc_u, d_full_u, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(f_loc_u, f_full_u, rtol=0.0, atol=1e-15)

    # 2. Strongly graded CL saturation -> localized mode eliminates nonlocal shadowing
    si_grad = np.zeros(sm.n_slices)
    si_grad[: sm.n_ccl_slices] = np.linspace(0.05, 0.78, sm.n_ccl_slices)
    d_full_g, _, _, _, _ = c_full._evaluate_micro_raw(
        t_slice=t_arr,
        p_slice=p_arr,
        s_l_slice=np.zeros(sm.n_slices),
        s_i_slice=si_grad,
        eta_ccl_slice=eta_arr,
        c_o2_gdl_mpl=10.0,
        solve_reactive=False,
    )
    d_loc_g, _, _, _, _ = c_loc._evaluate_micro_raw(
        t_slice=t_arr,
        p_slice=p_arr,
        s_l_slice=np.zeros(sm.n_slices),
        s_i_slice=si_grad,
        eta_ccl_slice=eta_arr,
        c_o2_gdl_mpl=10.0,
        solve_reactive=False,
    )
    assert not np.allclose(d_loc_g[: sm.n_ccl_slices], d_full_g[: sm.n_ccl_slices], rtol=1e-2)


def test_initial_state_already_violated_event_terminates_at_t0() -> None:
    """An initial-state voltage cutoff must terminate at t=0 across MacroSolver and online modes."""
    from pemfrost.macro import PiecewiseProfile, SolverOptions

    # Initial current 3900 A/m^2 drops V(0) below 0.30 V before ramping down to 500 A/m^2
    proto_viol = PiecewiseProfile(times_s=(0.0, 0.5, 1.0), values=(3900.0, 500.0, 500.0))
    proto_ok = PiecewiseProfile(times_s=(0.0, 0.5, 1.0), values=(3400.0, 500.0, 500.0))
    opts = SolverOptions(dt_initial_s=0.5, dt_max_s=0.5)

    res_m = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=1.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=proto_viol,
        solver_options=opts,
    )
    assert res_m.termination.status == "event:voltage_cutoff"
    assert res_m.termination.time_s == 0.0
    assert res_m.times_s.size == 1
    assert float(res_m.scalars["voltage_v"][0]) <= 0.30

    res_m_ok = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=1.0,
        overrides={"macro.lambda_init": 2.9},
        protocol=proto_ok,
        solver_options=opts,
    )
    assert res_m_ok.termination.status == "completed"

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    for mode in ("picard_tight", "explicit_event"):
        res_on = run_online_coupled_cold_start(
            "tajiri2007_minus20c_calibrated",
            net,
            t_end_s=1.0,
            overrides={"macro.lambda_init": 2.9},
            protocol=proto_viol,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        assert res_on.macro_result.termination.status == "event:voltage_cutoff"
        assert res_on.macro_result.termination.time_s == 0.0
        assert res_on.macro_result.times_s.size == 1


def test_piecewise_profile_knot_excursion_detected_across_solvers() -> None:
    """PiecewiseProfile interior knots must be respected so V-shaped excursions are not skipped."""
    from pemfrost.macro import PiecewiseProfile, SolverOptions

    # V-shaped voltage dip: 0.50 -> 0.28 -> 0.50 V with exact analytical crossing at 5/22 ~= 0.22727 s
    proto_dip = PiecewiseProfile(
        times_s=(0.0, 0.25, 0.50),
        values=(0.50, 0.28, 0.50),
        mode="voltage",
    )
    opts = SolverOptions(dt_initial_s=0.5, dt_max_s=0.5)

    res_m = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        overrides={"macro.lambda_init": 2.9},
        protocol=proto_dip,
        solver_options=opts,
    )
    assert res_m.termination.status == "event:voltage_cutoff"
    assert res_m.termination.time_s == pytest.approx(5.0 / 22.0, abs=1.0e-3)

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    for mode in ("picard_tight", "explicit_event"):
        res_on = run_online_coupled_cold_start(
            "tajiri2007_minus20c_calibrated",
            net,
            t_end_s=0.5,
            overrides={"macro.lambda_init": 2.9},
            protocol=proto_dip,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode,
                dt_step_s=0.5,
                solve_reactive_o2_diagnostic=False,
            ),
            solver_options=opts,
        )
        assert res_on.macro_result.termination.status == "event:voltage_cutoff"
        assert res_on.macro_result.termination.time_s == pytest.approx(5.0 / 22.0, abs=1.0e-3)


def test_manifest_distinguishes_ecsa_liquid_weight_and_tags_custom_probe_scope() -> None:
    """Built-in closure metadata must distinguish ecsa_liquid_weight and tag probe-only user closures."""
    from pemfrost.bridge import homogenize_effective_properties, to_macro_closures
    from pemfrost.micro import run_mode_a_sweep

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.15, 0.35, 0.60),
        compute_in_plane=False,
        save_snapshots=False,
    )
    table = homogenize_effective_properties(sweep, saturation_basis="cl", n_grid=21)
    b_w0 = to_macro_closures(table, ecsa_liquid_weight=0.0, include_capillary=False)
    b_w0_rep = to_macro_closures(table, ecsa_liquid_weight=0.0, include_capillary=False)
    b_w1 = to_macro_closures(table, ecsa_liquid_weight=1.0, include_capillary=False)

    res_w0 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures=b_w0.closures,
    )
    res_w0_rep = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures=b_w0_rep.closures,
    )
    res_w1 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures=b_w1.closures,
    )

    assert res_w0.manifest.config_hash == res_w0_rep.manifest.config_hash
    assert res_w0.manifest.config_hash != res_w1.manifest.config_hash
    ecsa_meta_0 = res_w0.manifest.closures["cathode_cl_mpl_closures"][
        "electrochem.ecsa_availability"
    ]
    ecsa_meta_1 = res_w1.manifest.closures["cathode_cl_mpl_closures"][
        "electrochem.ecsa_availability"
    ]
    assert ecsa_meta_0["fingerprint_scope"] == "metadata+tables+probes"
    assert ecsa_meta_0["metadata"]["ecsa_liquid_weight"] == 0.0
    assert ecsa_meta_1["metadata"]["ecsa_liquid_weight"] == 1.0

    # Custom unannotated closures differing in porosity dependence are distinguished and tagged probe_only
    def _make_custom(a: float):
        def _fn(eps, sl, si, r_p=None, params=None):
            return 0.05 + a * (eps - 0.30) ** 2

        return _fn

    res_c0 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _make_custom(0.0)},
    )
    res_c1 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _make_custom(0.8)},
    )
    assert res_c0.manifest.config_hash != res_c1.manifest.config_hash
    assert (
        res_c0.manifest.closures["cathode_cl_mpl_closures"]["gas.effective_diffusivity_factor"][
            "fingerprint_scope"
        ]
        == "probe_only"
    )


def test_initial_state_nonfinite_event_not_masked_by_earlier_cutoff() -> None:
    """At t=0, a non-finite terminal event must trigger numerical_failure regardless of order."""
    from pemfrost.macro import PiecewiseProfile, SolverOptions
    from pemfrost.macro.events import EventSpec, default_events

    proto_viol = PiecewiseProfile(times_s=(0.0, 0.5, 1.0), values=(3900.0, 500.0, 500.0))
    opts = SolverOptions(dt_initial_s=0.5, dt_max_s=0.5)
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    base_events = list(default_events())

    def _run_all_paths(events: list[EventSpec], proto: PiecewiseProfile) -> list[Any]:
        out = []
        m_macro = MacroModel(
            "tajiri2007_minus20c_calibrated",
            overrides={"macro.lambda_init": 2.9},
            protocol=proto,
            events=events,
        )
        out.append(MacroSolver(m_macro, options=opts).solve(t_end_s=0.5))
        for mode in ("picard_tight", "explicit_event"):
            m_on = MacroModel(
                "tajiri2007_minus20c_calibrated",
                overrides={"macro.lambda_init": 2.9},
                protocol=proto,
                events=events,
            )
            coupler = OnlineMacroMicroCoupler(
                m_on,
                net,
                coupling_config=OnlineCouplingConfig(
                    coupling_mode=mode,
                    dt_step_s=0.5,
                    solve_reactive_o2_diagnostic=False,
                ),
                solver_options=opts,
            )
            out.append(coupler.run(t_end_s=0.5).macro_result)
        return out

    # 1. Eighteen runs: 3 paths x {nan, +inf, -inf} x {first, last} registration order
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for place_first in (True, False):
            calls = {"n": 0}

            def _bad_ind(_diag: dict[str, Any], _v: float = bad_val, _c: dict[str, int] = calls):
                _c["n"] += 1
                return _v

            bad_ev = EventSpec(
                name="bad_domain_guard",
                description="Non-finite terminal domain guard",
                indicator=_bad_ind,
                classification="domain_guard",
                terminal=True,
            )
            ev_list = [bad_ev, *base_events] if place_first else [*base_events, bad_ev]
            for res in _run_all_paths(ev_list, proto_viol):
                assert res.termination.status == "numerical_failure"
                assert res.termination.classification == "numerical"
                assert res.termination.event_name is None
                assert res.termination.time_s == 0.0
            assert calls["n"] >= 3

    # 2. Two finite violated events follow registration order deterministically
    ev_a = EventSpec(
        name="finite_first",
        description="First finite initial violation",
        indicator=lambda _d: -0.2,
        classification="physical",
        terminal=True,
    )
    ev_b = EventSpec(
        name="finite_second",
        description="Second finite initial violation",
        indicator=lambda _d: -0.1,
        classification="physical",
        terminal=True,
    )
    for res in _run_all_paths([ev_a, ev_b], proto_viol):
        assert res.termination.status == "event:finite_first"
        assert res.termination.time_s == 0.0
    for res in _run_all_paths([ev_b, ev_a], proto_viol):
        assert res.termination.status == "event:finite_second"
        assert res.termination.time_s == 0.0

    # 3. Non-terminal NaN event does not mask a valid t=0 cutoff or break zero-time conservation
    nonterm_nan = EventSpec(
        name="nonterm_nan",
        description="Non-terminal diagnostic returning NaN",
        indicator=lambda _d: float("nan"),
        classification="domain_guard",
        terminal=False,
    )
    for res in _run_all_paths([nonterm_nan, *base_events], proto_viol):
        assert res.termination.status == "event:voltage_cutoff"
        assert res.termination.time_s == 0.0
        assert res.times_s.size == 1
        assert res.budget is not None
        assert abs(res.budget.water_rel_residual) == 0.0
        assert abs(res.budget.energy_rel_residual) == 0.0
        audit_conservation(res, water_tol=1e-12, energy_tol=1e-12, charge_tol=1e-12)

    # 4. Immediate exit on first non-finite value without invoking subsequent terminal callbacks
    call_log: list[str] = []

    def _c1(_d: dict[str, Any]) -> float:
        call_log.append("e1")
        return -0.1

    def _c2(_d: dict[str, Any]) -> float:
        call_log.append("e2")
        return float("nan")

    def _c3(_d: dict[str, Any]) -> float:
        call_log.append("e3")
        return -0.2

    tri = [
        EventSpec(
            name="e1",
            description="Finite violated",
            indicator=_c1,
            classification="physical",
            terminal=True,
        ),
        EventSpec(
            name="e2",
            description="First non-finite",
            indicator=_c2,
            classification="domain_guard",
            terminal=True,
        ),
        EventSpec(
            name="e3",
            description="Trailing callback",
            indicator=_c3,
            classification="physical",
            terminal=True,
        ),
    ]
    for res in _run_all_paths(tri, proto_viol):
        assert res.termination.status == "numerical_failure"
        assert res.termination.time_s == 0.0
    assert call_log == ["e1", "e2", "e1", "e2", "e1", "e2"]


def test_partial_and_total_probe_failure_preserves_valid_samples_and_scope() -> None:
    """Partial probe failures must retain succeeded samples and report accurate scope and metadata."""
    from pemfrost.bridge import homogenize_effective_properties, to_macro_closures
    from pemfrost.micro import run_mode_a_sweep

    # 1. Partial probe failure on ECSA closure (fails only at si >= 0.9)
    def _make_partial_ecsa(scale: float):
        def _ecsa(si, sl, params=None):
            if isinstance(si, (int, float)) and si >= 0.9:
                raise ValueError("scalar probe out of custom domain")
            return scale * (1.0 - si)

        return _ecsa

    res_e1 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"electrochem.ecsa_availability": _make_partial_ecsa(0.85)},
    )
    res_e1_rep = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"electrochem.ecsa_availability": _make_partial_ecsa(0.85)},
    )
    res_e2 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"electrochem.ecsa_availability": _make_partial_ecsa(0.97)},
    )
    assert res_e1.manifest.config_hash == res_e1_rep.manifest.config_hash
    assert res_e1.manifest.config_hash != res_e2.manifest.config_hash
    ecsa_entry = res_e1.manifest.closures["cathode_cl_mpl_closures"][
        "electrochem.ecsa_availability"
    ]
    assert ecsa_entry["fingerprint_scope"] == "probe_partial"
    assert ecsa_entry["probe_succeeded"] == 6
    assert ecsa_entry["probe_total"] == 7

    # 2. Partial probe failure on gas diffusivity closure (fails only at si > 0.8)
    def _make_partial_gas(offset: float):
        def _gas(eps, sl, si, r_p=None, params=None):
            if isinstance(si, (int, float)) and si > 0.8:
                raise ValueError("scalar probe out of custom domain")
            return offset + 0.001 * si

        return _gas

    res_g1 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _make_partial_gas(0.04)},
    )
    res_g2 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _make_partial_gas(0.12)},
    )
    assert res_g1.manifest.config_hash != res_g2.manifest.config_hash
    gas_entry = res_g1.manifest.closures["cathode_cl_mpl_closures"][
        "gas.effective_diffusivity_factor"
    ]
    assert gas_entry["fingerprint_scope"] == "probe_partial"
    assert gas_entry["probe_succeeded"] == 7
    assert gas_entry["probe_total"] == 8

    # 3. All scalar probes failing must tag probe_failed with probe_succeeded == 0
    def _all_fail_gas(eps, sl, si, r_p=None, params=None):
        if isinstance(si, (int, float)):
            raise ValueError("scalar probe unsupported")
        return 0.08 + 0.0 * si

    res_fail = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _all_fail_gas},
    )
    fail_entry = res_fail.manifest.closures["cathode_cl_mpl_closures"][
        "gas.effective_diffusivity_factor"
    ]
    assert fail_entry["fingerprint_scope"] == "probe_failed"
    assert fail_entry["probe_succeeded"] == 0
    assert fail_entry["probe_total"] == 8

    # 4. Non-finite probe result is tracked as probe_partial and distinguished
    def _nonfinite_probe_gas(bad_scalar: float):
        def _gas(eps, sl, si, r_p=None, params=None):
            if isinstance(si, (int, float)) and si >= 0.9:
                return bad_scalar
            return 0.06 + 0.0 * si

        return _gas

    res_nf1 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={
            "gas.effective_diffusivity_factor": _nonfinite_probe_gas(float("nan"))
        },
    )
    res_nf2 = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={
            "gas.effective_diffusivity_factor": _nonfinite_probe_gas(float("inf"))
        },
    )
    assert res_nf1.manifest.config_hash != res_nf2.manifest.config_hash
    assert (
        res_nf1.manifest.closures["cathode_cl_mpl_closures"]["gas.effective_diffusivity_factor"][
            "fingerprint_scope"
        ]
        == "probe_partial"
    )

    # 5. Built-in to_macro_closures records include_capillary & capillary_exported explicitly
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.25, 0.60),
        compute_in_plane=False,
        save_snapshots=False,
    )
    table = homogenize_effective_properties(sweep, saturation_basis="cl", n_grid=21)
    with pytest.warns(UserWarning, match="full_slab_effective"):
        b_true = to_macro_closures(table, include_capillary=True)
    b_false = to_macro_closures(table, include_capillary=False)
    b_auto = to_macro_closures(table, include_capillary="auto")

    for bundle, req_str, exported in (
        (b_true, "True", True),
        (b_false, "False", False),
        (b_auto, "auto", False),
    ):
        meta = bundle.closures["gas.effective_diffusivity_factor"]._pemfrost_closure_metadata
        assert meta["include_capillary"] == req_str
        assert meta["capillary_exported"] is exported

    from pemfrost.macro.solver import _fingerprint_cathode_closures
    from pemfrost.presets import load_preset

    fp_true = _fingerprint_cathode_closures(
        b_true.closures, load_preset("tajiri2007_minus20c_calibrated").params
    )
    pc_entry = fp_true["capillary.pc_curve"]
    assert pc_entry["fingerprint_scope"] == "metadata+tables"
    assert pc_entry["metadata"]["include_capillary"] == "True"
    assert pc_entry["metadata"]["capillary_exported"] is True

    res_cap_true = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures={
            k: b_true.closures[k]
            for k in ("gas.effective_diffusivity_factor", "electrochem.ecsa_availability")
        },
    )
    res_cap_false = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.5,
        cathode_cl_mpl_closures=b_false.closures,
    )
    assert res_cap_true.manifest.config_hash != res_cap_false.manifest.config_hash
    gas_meta_true = res_cap_true.manifest.closures["cathode_cl_mpl_closures"][
        "gas.effective_diffusivity_factor"
    ]["metadata"]
    assert gas_meta_true["include_capillary"] == "True"
    assert gas_meta_true["capillary_exported"] is True


def test_explicit_and_picard_failed_refinements_counted_consistently() -> None:
    """Both explicit_event and picard_tight must increment n_failed_refinements on refinement errors."""
    from pemfrost.macro.events import EventSpec
    from pemfrost.macro.solver import SolverOptions

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)

    for mode in ("explicit_event", "picard_tight"):
        for n_fail_events in (0, 1, 2):
            for allow_backoff in (False, True):
                events: list[EventSpec] = []
                if n_fail_events == 0:
                    events.append(
                        EventSpec(
                            name="clean_ev",
                            description="Clean event at t=0.25 s",
                            indicator=lambda d: 0.25 - float(d["time_s"]),
                            classification="physical",
                            terminal=True,
                        )
                    )
                else:
                    for idx in range(n_fail_events):
                        events.append(
                            EventSpec(
                                name=f"fail_ev_{idx}",
                                description="Event whose midpoint refinement fails",
                                indicator=lambda d, _i=idx: (
                                    0.30 + 0.01 * _i - float(d["time_s"])
                                    if abs(float(d["time_s"]) - 0.5) < 1e-9
                                    or float(d["time_s"]) == 0.0
                                    else float("nan")
                                ),
                                classification="physical",
                                terminal=True,
                            )
                        )
                m = MacroModel("standard", events=events)
                dt_min = 0.25 if allow_backoff else 0.5
                coupler = OnlineMacroMicroCoupler(
                    m,
                    net,
                    coupling_config=OnlineCouplingConfig(
                        coupling_mode=mode,
                        dt_step_s=0.5,
                        solve_reactive_o2_diagnostic=False,
                    ),
                    solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=dt_min),
                )
                res = coupler.run(t_end_s=0.5)
                if n_fail_events == 0:
                    assert res.macro_result.termination.status == "event:clean_ev"
                    assert res.n_failed_refinements == 0
                    assert res.macro_result.manifest.closures["n_failed_refinements"] == 0
                else:
                    if not allow_backoff:
                        assert res.macro_result.termination.status == "numerical_failure"
                        assert res.n_failed_refinements == n_fail_events
                        assert (
                            res.macro_result.manifest.closures["n_failed_refinements"]
                            == n_fail_events
                        )
                    else:
                        assert res.n_failed_refinements >= n_fail_events
                        assert (
                            res.macro_result.manifest.closures["n_failed_refinements"]
                            == res.n_failed_refinements
                        )
                    if mode == "explicit_event":
                        assert res.n_failed_refinement_updates == 0


def test_piecewise_profile_strict_threshold_crossing_margin() -> None:
    """Strict 1 uV crossings below and above 0.30 V must agree across all three solver paths."""
    from pemfrost.macro import PiecewiseProfile, SolverOptions

    opts = SolverOptions(dt_initial_s=0.5, dt_max_s=0.5)
    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    for dip_v, expect_cutoff in ((0.299999, True), (0.300001, False)):
        proto = PiecewiseProfile(
            times_s=(0.0, 0.25, 0.50),
            values=(0.50, dip_v, 0.50),
            mode="voltage",
        )
        res_m = solve_macro(
            "tajiri2007_minus20c_calibrated",
            t_end_s=0.5,
            overrides={"macro.lambda_init": 2.9},
            protocol=proto,
            solver_options=opts,
        )
        expected_status = "event:voltage_cutoff" if expect_cutoff else "completed"
        assert res_m.termination.status == expected_status
        for mode in ("picard_tight", "explicit_event"):
            res_on = run_online_coupled_cold_start(
                "tajiri2007_minus20c_calibrated",
                net,
                t_end_s=0.5,
                overrides={"macro.lambda_init": 2.9},
                protocol=proto,
                coupling_config=OnlineCouplingConfig(
                    coupling_mode=mode,
                    dt_step_s=0.5,
                    solve_reactive_o2_diagnostic=False,
                ),
                solver_options=opts,
            )
            assert res_on.macro_result.termination.status == expected_status


def test_refined_terminal_endpoint_checks_all_other_terminal_guards() -> None:
    """Refined event endpoints must check finiteness of all terminal guards before committing."""
    from pemfrost.macro import PiecewiseProfile, SolverOptions
    from pemfrost.macro.events import EventSpec, default_events

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)

    def _run_three_paths(
        events: list[EventSpec],
        *,
        preset: str = "standard",
        overrides: dict[str, Any] | None = None,
        protocol: Any = None,
        dt_min_s: float = 0.5,
        t_end_s: float = 0.5,
    ) -> list[Any]:
        opts = SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=dt_min_s)
        m_macro = MacroModel(preset, overrides=overrides, protocol=protocol, events=events)
        out = [MacroSolver(m_macro, options=opts).solve(t_end_s=t_end_s)]
        for mode in ("picard_tight", "explicit_event"):
            m_on = MacroModel(preset, overrides=overrides, protocol=protocol, events=events)
            coupler = OnlineMacroMicroCoupler(
                m_on,
                net,
                coupling_config=OnlineCouplingConfig(
                    coupling_mode=mode,
                    dt_step_s=0.5,
                    solve_reactive_o2_diagnostic=False,
                ),
                solver_options=opts,
            )
            out.append(coupler.run(t_end_s=t_end_s).macro_result)
        return out

    # 1. Time-window guard returning NaN/+inf/-inf strictly near t=0.317 s across 36 runs
    ev_phys = EventSpec(
        name="phys_317",
        description="Physical crossing at t=0.317 s",
        indicator=lambda d: 0.317 - float(d["time_s"]),
        classification="physical",
        terminal=True,
    )
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for place_first in (True, False):
            for dt_min in (0.5, 0.125):
                seen_times: list[float] = []

                def _window_guard(
                    d: dict[str, Any],
                    _v: float = bad_val,
                    _seen: list[float] = seen_times,
                ) -> float:
                    t = float(d["time_s"])
                    _seen.append(t)
                    return _v if abs(t - 0.317) < 0.003 else 1.0

                guard = EventSpec(
                    name="endpoint_guard",
                    description="Terminal guard non-finite near refined endpoint",
                    indicator=_window_guard,
                    classification="domain_guard",
                    terminal=True,
                )
                ev_list = [guard, ev_phys] if place_first else [ev_phys, guard]
                for res in _run_three_paths(ev_list, dt_min_s=dt_min):
                    assert res.termination.status == "numerical_failure"
                    assert res.termination.classification == "numerical"
                    assert res.termination.event_name is None
                    assert float(res.times_s[-1]) == pytest.approx(
                        res.termination.time_s, abs=1e-12
                    )
                    assert float(res.times_s[-1]) < 0.317
                    audit_conservation(res, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9)
                assert any(abs(t - 0.317) < 0.003 for t in seen_times)

    # Controls: constant +1 guard and non-terminal NaN guard still terminate physically at ~0.317 s
    for ctrl_guard in (
        EventSpec(
            name="pos_guard",
            description="Always positive guard",
            indicator=lambda _d: 1.0,
            classification="domain_guard",
            terminal=True,
        ),
        EventSpec(
            name="nonterm_window_nan",
            description="Non-terminal NaN near endpoint",
            indicator=lambda d: float("nan") if abs(float(d["time_s"]) - 0.317) < 0.003 else 1.0,
            classification="domain_guard",
            terminal=False,
        ),
    ):
        for res in _run_three_paths([ev_phys, ctrl_guard], dt_min_s=0.5):
            assert res.termination.status == "event:phys_317"
            assert res.termination.time_s == pytest.approx(0.317, abs=5e-4)

    # 2. Voltage-window guard on V-shaped 0.50 -> 0.28 -> 0.50 V dip (all 3 paths)
    proto_dip = PiecewiseProfile(
        times_s=(0.0, 0.25, 0.50), values=(0.50, 0.28, 0.50), mode="voltage"
    )
    v_guard = EventSpec(
        name="volt_window_guard",
        description="Non-finite near 0.30 V cutoff",
        indicator=lambda d: float("nan") if abs(float(d["voltage_v"]) - 0.30) < 0.001 else 1.0,
        classification="domain_guard",
        terminal=True,
    )
    for res in _run_three_paths(
        [*default_events(), v_guard],
        preset="tajiri2007_minus20c_calibrated",
        overrides={"macro.lambda_init": 2.9},
        protocol=proto_dip,
        dt_min_s=0.25,
    ):
        assert res.termination.status == "numerical_failure"
        assert float(res.times_s[-1]) == pytest.approx(res.termination.time_s, abs=1e-12)
        audit_conservation(res, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9)

    # 3. Backoff-and-recover control: for root 0.31705 s, coarse dt=0.5 upper bracket is
    #    0.31713867 s (inside bad band [0.317130, 0.317150]), whereas halved dt=0.25 lands at
    #    0.31707764 s (cleanly outside) and recovers to physical termination.
    ev_phys_rec = EventSpec(
        name="phys_31705",
        description="Physical crossing at t=0.31705 s",
        indicator=lambda d: 0.31705 - float(d["time_s"]),
        classification="physical",
        terminal=True,
    )
    narrow_guard = EventSpec(
        name="narrow_coarse_bracket_guard",
        description="Non-finite only on the coarse dt=0.5 refined upper bracket",
        indicator=lambda d: float("nan") if 0.317130 <= float(d["time_s"]) <= 0.317150 else 1.0,
        classification="domain_guard",
        terminal=True,
    )
    for res in _run_three_paths([ev_phys_rec, narrow_guard], dt_min_s=0.125):
        assert res.termination.status == "event:phys_31705"
        assert res.termination.time_s == pytest.approx(0.31705, abs=5e-4)
        assert not (0.317130 <= res.termination.time_s <= 0.317150)
        audit_conservation(res, water_tol=1e-9, energy_tol=1e-9, charge_tol=1e-9)


def test_metadata_without_tables_scope_and_callable_protocol_manifest_determinism() -> None:
    """Metadata-annotated table-free callables omit 'tables'; CallableProtocol & config_hash are deterministic."""
    from pemfrost.macro import CallableProtocol, SolverOptions

    # 1. Metadata-annotated custom callables without Tabulated1D must NOT claim 'tables' in scope
    def _custom_gas_ok(eps, sl, si, r_p=None, params=None):
        return 0.08 + 0.0 * si

    _custom_gas_ok._pemfrost_closure_metadata = {"source": "user_custom", "version": 1}  # type: ignore[attr-defined]

    def _custom_gas_partial(eps, sl, si, r_p=None, params=None):
        if isinstance(si, (int, float)) and si >= 0.9:
            raise ValueError("probe outside custom domain")
        return 0.08 + 0.0 * si

    _custom_gas_partial._pemfrost_closure_metadata = {"source": "user_custom", "version": 1}  # type: ignore[attr-defined]

    res_meta_ok = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.2,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _custom_gas_ok},
    )
    res_meta_part = solve_macro(
        "tajiri2007_minus20c_calibrated",
        t_end_s=0.2,
        cathode_cl_mpl_closures={"gas.effective_diffusivity_factor": _custom_gas_partial},
    )
    e_ok = res_meta_ok.manifest.closures["cathode_cl_mpl_closures"][
        "gas.effective_diffusivity_factor"
    ]
    e_part = res_meta_part.manifest.closures["cathode_cl_mpl_closures"][
        "gas.effective_diffusivity_factor"
    ]
    assert e_ok["tables"] == []
    assert e_ok["fingerprint_scope"] == "metadata+probes"
    assert e_part["tables"] == []
    assert e_part["fingerprint_scope"] == "metadata+probe_partial"

    # 2. Equivalent CallableProtocol factories produce deterministic manifest protocol & config_hash
    def _make_proto():
        return CallableProtocol(fn=lambda t, _s: 1000.0 + 0.0 * t, mode="current")

    opts = SolverOptions(dt_initial_s=0.1, dt_max_s=0.1)
    r_p1 = solve_macro("standard", t_end_s=0.1, protocol=_make_proto(), solver_options=opts)
    r_p2 = solve_macro("standard", t_end_s=0.1, protocol=_make_proto(), solver_options=opts)
    assert "0x" not in r_p1.manifest.closures["protocol"]
    assert r_p1.manifest.closures["protocol"] == r_p2.manifest.closures["protocol"]
    assert r_p1.manifest.config_hash == r_p2.manifest.config_hash

    # Explicit label overrides qualname deterministically and changes config_hash
    p_lbl = CallableProtocol(
        fn=lambda t, _s: 1000.0 + 0.0 * t, mode="current", label="custom_const_1k"
    )
    r_lbl = solve_macro("standard", t_end_s=0.1, protocol=p_lbl, solver_options=opts)
    assert r_lbl.manifest.closures["protocol"] == (
        "CallableProtocol(label='custom_const_1k', mode='current')"
    )
    assert r_lbl.manifest.config_hash != r_p1.manifest.config_hash

    # 3. Different ConstantCurrent protocols and different coupling modes yield distinct config_hash
    r_i1 = solve_macro(
        "standard", t_end_s=0.1, protocol=ConstantCurrent(1000.0), solver_options=opts
    )
    r_i2 = solve_macro(
        "standard", t_end_s=0.1, protocol=ConstantCurrent(2000.0), solver_options=opts
    )
    assert r_i1.manifest.config_hash != r_i2.manifest.config_hash

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    r_exp = run_online_coupled_cold_start(
        "standard",
        net,
        t_end_s=0.1,
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="explicit_event", dt_step_s=0.1, solve_reactive_o2_diagnostic=False
        ),
        solver_options=opts,
    )
    r_pic = run_online_coupled_cold_start(
        "standard",
        net,
        t_end_s=0.1,
        protocol=ConstantCurrent(1000.0),
        coupling_config=OnlineCouplingConfig(
            coupling_mode="picard_tight", dt_step_s=0.1, solve_reactive_o2_diagnostic=False
        ),
        solver_options=opts,
    )
    assert (
        len(
            {
                r_i1.manifest.config_hash,
                r_exp.macro_result.manifest.config_hash,
                r_pic.macro_result.manifest.config_hash,
            }
        )
        == 3
    )

    # 4. Same-factory unannotated closures capturing different currents share config_hash,
    #    whereas parameterized labels distinguish them and yield identical full JSON on repeat
    def _make_captured(j_val: float, label: str | None = None) -> CallableProtocol:
        return CallableProtocol(fn=lambda t, _s: j_val + 0.0 * t, mode="current", label=label)

    r_cap_a = solve_macro(
        "standard", t_end_s=0.1, protocol=_make_captured(1000.0), solver_options=opts
    )
    r_cap_b = solve_macro(
        "standard", t_end_s=0.1, protocol=_make_captured(1500.0), solver_options=opts
    )
    assert r_cap_a.manifest.config_hash == r_cap_b.manifest.config_hash
    assert (
        r_cap_a.manifest.output_hashes["voltage_v"] != r_cap_b.manifest.output_hashes["voltage_v"]
    )

    r_lbl_a1 = solve_macro(
        "standard", t_end_s=0.1, protocol=_make_captured(1000.0, "j=1000"), solver_options=opts
    )
    r_lbl_a2 = solve_macro(
        "standard", t_end_s=0.1, protocol=_make_captured(1000.0, "j=1000"), solver_options=opts
    )
    r_lbl_b = solve_macro(
        "standard", t_end_s=0.1, protocol=_make_captured(1500.0, "j=1500"), solver_options=opts
    )
    assert r_lbl_a1.manifest.config_hash != r_lbl_b.manifest.config_hash
    assert r_lbl_a1.manifest.to_json() == r_lbl_a2.manifest.to_json()


def test_endpoint_rejected_picard_refinement_attributes_micro_updates() -> None:
    """Endpoint-rejected Picard candidates must attribute their micro evaluations to n_failed_refinement_updates."""
    from pemfrost.macro import SolverOptions
    from pemfrost.macro.events import EventSpec

    net = build_cl_mpl_composite(n_pores_cl=150, n_pores_mpl=200, mpl_thickness_m=30.0e-6, seed=42)
    ev_early = EventSpec(
        name="early_31705",
        description="Early root at t=0.31705 s",
        indicator=lambda d: 0.31705 - float(d["time_s"]),
        classification="physical",
        terminal=True,
    )
    ev_late = EventSpec(
        name="late_411",
        description="Later root at t=0.411 s",
        indicator=lambda d: 0.411 - float(d["time_s"]),
        classification="physical",
        terminal=True,
    )
    wide_guard = EventSpec(
        name="wide_guard",
        description="Non-finite near 0.31705 s",
        indicator=lambda d: float("nan") if abs(float(d["time_s"]) - 0.31705) < 0.003 else 1.0,
        classification="domain_guard",
        terminal=True,
    )
    narrow_guard = EventSpec(
        name="narrow_guard",
        description="Non-finite only on coarse dt=0.5 upper bracket",
        indicator=lambda d: float("nan") if 0.317130 <= float(d["time_s"]) <= 0.317150 else 1.0,
        classification="domain_guard",
        terminal=True,
    )
    pos_guard = EventSpec(
        name="pos_guard",
        description="Always positive guard",
        indicator=lambda _d: 1.0,
        classification="domain_guard",
        terminal=True,
    )

    def _run(mode: str, events: list[EventSpec], dt_min: float):
        coupler = OnlineMacroMicroCoupler(
            MacroModel("standard", events=events),
            net,
            coupling_config=OnlineCouplingConfig(
                coupling_mode=mode, dt_step_s=0.5, solve_reactive_o2_diagnostic=False
            ),
            solver_options=SolverOptions(dt_initial_s=0.5, dt_max_s=0.5, dt_min_s=dt_min),
        )
        return coupler.run(t_end_s=0.5)

    # 1. Wide window, dt_min=0.5 (1 rejection -> 13 micro evals)
    r1 = _run("picard_tight", [ev_early, wide_guard], 0.5)
    assert r1.n_failed_refinements == 1
    assert r1.n_failed_refinement_updates == 13
    assert r1.macro_result.manifest.closures["n_failed_refinement_updates"] == 13

    # 2. Wide window, dt_min=0.125 (3 rejections -> 39 micro evals)
    r2 = _run("picard_tight", [ev_early, wide_guard], 0.125)
    assert r2.n_failed_refinements == 3
    assert r2.n_failed_refinement_updates == 39
    assert r2.macro_result.manifest.closures["n_failed_refinement_updates"] == 39

    # 3. Narrow window backoff-and-recover (1 rejection -> 13 micro evals, physical termination)
    r3 = _run("picard_tight", [ev_early, narrow_guard], 0.125)
    assert r3.macro_result.termination.status == "event:early_31705"
    assert r3.n_failed_refinements == 1
    assert r3.n_failed_refinement_updates == 13

    # 4. Two competing candidates in both registration orders: only rejected earliest candidate counted (13)
    for evs in ([ev_early, ev_late, wide_guard], [ev_late, ev_early, wide_guard]):
        r_pair = _run("picard_tight", evs, 0.5)
        assert r_pair.n_failed_refinements == 1
        assert r_pair.n_failed_refinement_updates == 13

    # 5. Constant positive control (0 failed updates) & explicit_event control (0 failed micro updates)
    r_pos = _run("picard_tight", [ev_early, pos_guard], 0.5)
    assert r_pos.n_failed_refinements == 0
    assert r_pos.n_failed_refinement_updates == 0

    r_exp = _run("explicit_event", [ev_early, wide_guard], 0.5)
    assert r_exp.n_failed_refinements == 1
    assert r_exp.n_failed_refinement_updates == 0
