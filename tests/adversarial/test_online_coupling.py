"""Conservation, physical-invariance, and adversarial tests for online two-way coupling."""

from __future__ import annotations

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

    # 3. Gibbs-Thomson warm-subzero conservation: unfrozen excess stays as supercooled liquid
    t_warm_sub = np.full(sm.n_slices, 273.05, dtype=float)  # -0.1 C: only largest pores can freeze
    si_req = np.array([0.65, 0.65, 0.65, 0.0, 0.0], dtype=float)
    sl_p, si_p = coupler._assign_slice_saturations(t_warm_sub, np.zeros(sm.n_slices), si_req)
    assert coupler._last_gt_unfrozen_fraction > 0.25
    for k in range(sm.n_ccl_slices):
        p_idx = sm.slice_pore_indices[k]
        v_k = net.pore_volume[p_idx]
        tot_sat_k = float(np.sum(v_k * (si_p[p_idx] + sl_p[p_idx])) / np.sum(v_k))
        assert tot_sat_k == pytest.approx(float(si_req[k]), rel=1e-12)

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
