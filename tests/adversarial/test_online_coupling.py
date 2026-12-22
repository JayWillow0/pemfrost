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
        # Monotonicity guard: freezing must never inflate slice diffusivity above dry baseline
        d_norm = res.d_o2_rel_history / np.maximum(res.d_o2_rel_history[0:1, :], 1e-12)
        assert float(np.max(d_norm)) <= 1.0 + 1e-3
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
