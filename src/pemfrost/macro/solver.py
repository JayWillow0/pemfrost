"""Monolithic CasADi + SUNDIALS IDAS solver pipeline for :class:`MacroModel`."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from pemfrost.core.exceptions import OptionalDependencyError, SolverConvergenceError
from pemfrost.core.manifest import (
    BudgetReport,
    RunManifest,
    SimulationResult,
    TerminationInfo,
    array_sha256,
)
from pemfrost.macro.events import EventSpec
from pemfrost.macro.model import MacroModel


def _import_casadi() -> Any:
    try:
        import casadi as ca
    except ImportError as exc:
        raise OptionalDependencyError(
            "CasADi is required for pemfrost.macro. Install with `pip install pemfrost[macro]`."
        ) from exc
    return ca


_FIELD_ABSTOL_SCALES: dict[str, float] = {
    "q_n": 1.0e4,
    "q_f": 1.0e4,
    "q_l": 1.0e3,
    "q_i": 1.0e3,
    "q_v": 1.0,
    "q_h2": 10.0,
    "q_o2": 10.0,
    "q_n2": 10.0,
    "T": 100.0,
}


@dataclass(frozen=True)
class SolverOptions:
    """Numerical configuration for the CasADi + SUNDIALS IDAS solver."""

    reltol: float = 1.0e-10
    abstol: float = 1.0e-12
    use_scaled_abstol: bool = True
    max_num_steps: int = 5000
    linear_solver: str = "csparse"
    homotopy_steps: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
    event_refine_iters: int = 12
    dt_initial_s: float = 0.5
    dt_max_s: float = 5.0
    dt_min_s: float = 1.0e-5

    def to_dict(self) -> dict[str, Any]:
        return {
            "reltol": self.reltol,
            "abstol": self.abstol,
            "use_scaled_abstol": self.use_scaled_abstol,
            "max_num_steps": self.max_num_steps,
            "linear_solver": self.linear_solver,
            "homotopy_steps": list(self.homotopy_steps),
            "event_refine_iters": self.event_refine_iters,
            "dt_initial_s": self.dt_initial_s,
            "dt_max_s": self.dt_max_s,
            "dt_min_s": self.dt_min_s,
        }


class MacroSolver:
    """Compiles and integrates a :class:`MacroModel` using CasADi AD + SUNDIALS IDAS."""

    def __init__(self, model: MacroModel, options: SolverOptions | None = None) -> None:
        self.model = model
        self.options = options if options is not None else SolverOptions()
        self._ca = _import_casadi()
        self._compile()

    def _compile(self) -> None:
        ca = self._ca
        reg = self.model.registry
        opts = self.options

        # Symbolic vectors
        t_tau = ca.SX.sym("tau")  # normalized step time in [0, 1]
        p_time = ca.SX.sym("p_time", 2)  # [t_start, dt]
        t_phys = p_time[0] + p_time[1] * t_tau

        x_sym = ca.SX.sym("x", reg.nx)
        z_sym = ca.SX.sym("z", reg.nz)
        load_scale_sym = ca.SX.sym("load_scale")

        # 1. Compile algebraic rootfinder for homotopy consistent initialization
        sys_init = self.model.evaluate_system(0.0, x_sym, z_sym, load_scale=load_scale_sym)
        alg_fn = ca.Function("alg_init", [z_sym, x_sym, load_scale_sym], [sys_init.alg])
        self._rootfinder = ca.rootfinder(
            "init_rf",
            "newton",
            alg_fn,
            {
                "linear_solver": opts.linear_solver,
                "abstol": 1.0e-8,
                "abstolStep": 1.0e-12,
                "max_iter": 100,
                "line_search": True,
                "error_on_fail": True,
            },
        )

        # Per-variable physical-magnitude diagonal scaling vector for IDAS abstol
        x_scale = np.ones(reg.nx, dtype=float)
        if opts.use_scaled_abstol:
            for name, fs in reg.diff_fields.items():
                x_scale[fs.slc] = _FIELD_ABSTOL_SCALES.get(name, 1.0)
        self._x_scale: np.ndarray = x_scale
        x_scale_dm = ca.DM(x_scale)

        # 2. Compile full DAE + conservation quadratures over normalized tau in [0, 1]
        x_scaled_sym = ca.SX.sym("x_s", reg.nx)
        x_phys_expr = x_scaled_sym * x_scale_dm
        sys_dae = self.model.evaluate_system(t_phys, x_phys_expr, z_sym, load_scale=1.0)
        dae_dict = {
            "x": x_scaled_sym,
            "z": z_sym,
            "p": p_time,
            "t": t_tau,
            "ode": (p_time[1] * sys_dae.ode) / x_scale_dm,
            "alg": sys_dae.alg,
            "quad": p_time[1] * sys_dae.quad,
        }
        idas_opts: dict[str, Any] = {
            "reltol": opts.reltol,
            "abstol": opts.abstol,
            "max_num_steps": opts.max_num_steps,
            "linear_solver": opts.linear_solver,
            "calc_ic": True,
            "quad_err_con": True,
        }
        self._integrator = ca.integrator("idas_step", "idas", dae_dict, 0.0, 1.0, idas_opts)

        # 3. Fast compiled observable evaluator (V_cell, I_load, T, s_l, s_i, lam, P_gas)
        t_obs = ca.SX.sym("t_obs")
        sys_obs = self.model.evaluate_system(t_obs, x_sym, z_sym, load_scale=1.0)
        obs = sys_obs.observables
        self._obs_fn = ca.Function(
            "obs_eval",
            [t_obs, x_sym, z_sym],
            [
                sys_obs.voltage_v,
                sys_obs.current_a_per_m2,
                ca.vertcat(*obs["T"]),
                ca.vertcat(*obs["s_l"]),
                ca.vertcat(*obs["s_i"]),
                ca.vertcat(*obs["lam"]),
                ca.vertcat(*obs["P_gas"]),
            ],
        )

    def initialize_algebraic(self, x0: np.ndarray) -> np.ndarray:
        """Solve ``F_alg(0, x0, z0) = 0`` via load homotopy continuation."""
        z_curr = self.model.initial_algebraic_guess(x0)
        steps = self.options.homotopy_steps if self.model.protocol.mode != "voltage" else (1.0,)
        try:
            for frac in steps:
                z_sol = self._rootfinder(z_curr, x0, float(frac))
                z_curr = np.asarray(z_sol, dtype=float).ravel()
        except Exception as exc:
            raise SolverConvergenceError(
                f"Consistent algebraic initialization failed during load homotopy: {exc}"
            ) from exc
        if not np.all(np.isfinite(z_curr)):
            raise SolverConvergenceError(
                "Consistent initialization produced non-finite algebraic states."
            )
        return z_curr

    def _eval_diagnostics(self, t_s: float, x: np.ndarray, z: np.ndarray) -> dict[str, Any]:
        s = self.model.stack
        out = self._obs_fn(t_s, x, z)
        v_cell = float(out[0])
        i_load = float(out[1])
        t_arr = np.asarray(out[2], dtype=float).ravel()
        sl_arr = np.asarray(out[3], dtype=float).ravel()
        si_arr = np.asarray(out[4], dtype=float).ravel()
        lam_arr = np.asarray(out[5], dtype=float).ravel()
        pgas_arr = np.asarray(out[6], dtype=float).ravel()

        ccl = s.is_cathode_cl
        cl_both = s.is_anode_cl | s.is_cathode_cl
        gas_mask = s.has_gas
        return {
            "time_s": t_s,
            "voltage_v": v_cell,
            "current_a_per_m2": i_load,
            "T": t_arr,
            "s_l": sl_arr,
            "s_i": si_arr,
            "lam": lam_arr,
            "P_gas": pgas_arr,
            "max_ccl_ice": float(np.max(si_arr[ccl])),
            "max_ccl_liquid": float(np.max(sl_arr[ccl])),
            "max_ccl_total_sat": float(np.max(si_arr[ccl] + sl_arr[ccl])),
            "max_total_sat": float(np.max(si_arr[gas_mask] + sl_arr[gas_mask])),
            "min_cl_temp_k": float(np.min(t_arr[cl_both])),
            "mean_temp_k": float(np.sum(s.dx_m * t_arr) / s.total_thickness_m),
            "min_temp_k": float(np.min(t_arr)),
            "max_temp_k": float(np.max(t_arr)),
            "min_pressure_pa": float(np.min(pgas_arr[gas_mask])),
            "max_pressure_pa": float(np.max(pgas_arr[gas_mask])),
        }

    def _step_idas(
        self, t_start: float, dt: float, x: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        res = self._integrator(x0=x / self._x_scale, z0=z, p=[t_start, dt])
        xf = np.asarray(res["xf"], dtype=float).ravel() * self._x_scale
        zf = np.asarray(res["zf"], dtype=float).ravel()
        qf = np.asarray(res["qf"], dtype=float).ravel()
        if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(zf)) and np.all(np.isfinite(qf))):
            raise SolverConvergenceError(
                f"Non-finite state returned by IDAS at t={t_start + dt:.6g}s."
            )
        return xf, zf, qf

    def _refine_event(
        self,
        t_lo: float,
        x_lo: np.ndarray,
        z_lo: np.ndarray,
        dt_full: float,
        event: EventSpec,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Refine the exact event crossing in ``(t_lo, t_lo + dt_full]`` via bisection."""
        a = 0.0
        b = dt_full
        x_best, z_best, q_best = self._step_idas(t_lo, b, x_lo, z_lo)
        diag_best = self._eval_diagnostics(t_lo + b, x_best, z_best)

        for _ in range(self.options.event_refine_iters):
            mid = 0.5 * (a + b)
            if mid <= 1e-12:
                break
            xm, zm, qm = self._step_idas(t_lo, mid, x_lo, z_lo)
            dm = self._eval_diagnostics(t_lo + mid, xm, zm)
            if event.indicator(dm) <= 0.0:
                b = mid
                x_best, z_best, q_best, diag_best = xm, zm, qm, dm
            else:
                a = mid
        return t_lo + b, x_best, z_best, q_best, diag_best

    def solve(
        self,
        t_end_s: float,
        *,
        t_eval_s: np.ndarray | None = None,
        x0: np.ndarray | None = None,
    ) -> SimulationResult:
        """Integrate the macro cold-start DAE from ``t = 0`` to ``t_end_s``."""
        t_wall_start = time.perf_counter()
        if t_end_s <= 0.0:
            raise ValueError(f"t_end_s must be positive, got {t_end_s}.")

        x_curr = (
            self.model.initial_differential_state()
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )
        z_curr = self.initialize_algebraic(x_curr)
        t_curr = 0.0
        quad_cum = np.zeros(12, dtype=float)

        inv0 = self.model.stored_inventories(x_curr)
        diag0 = self._eval_diagnostics(0.0, x_curr, z_curr)

        # Check if any terminal domain guard is already violated at t = 0
        times: list[float] = [0.0]
        x_hist: list[np.ndarray] = [x_curr.copy()]
        z_hist: list[np.ndarray] = [z_curr.copy()]
        diag_hist: list[dict[str, Any]] = [diag0]

        # Build sorted, deduplicated step targets
        if t_eval_s is not None:
            grid = np.asarray(t_eval_s, dtype=float)
            raw_targets = sorted({float(v) for v in grid if 0.0 < v <= t_end_s})
            targets = raw_targets
            if not targets or targets[-1] < t_end_s - 1e-12:
                targets.append(float(t_end_s))
        else:
            targets = []

        dt = min(self.options.dt_initial_s, t_end_s)
        target_idx = 0
        last_diag = diag0
        termination: TerminationInfo | None = None

        while t_curr < t_end_s - 1e-12:
            if targets:
                next_t = targets[target_idx]
                rem = next_t - t_curr
                step_dt = min(dt, rem)
            else:
                next_t = t_end_s
                rem = t_end_s - t_curr
                step_dt = min(dt, rem)

            try:
                x_next, z_next, q_step = self._step_idas(t_curr, step_dt, x_curr, z_curr)
            except Exception as exc:
                # Adaptive substep backoff on stiff transients in both free-step and t_eval_s modes
                if step_dt > self.options.dt_min_s * 2.0:
                    dt = max(step_dt * 0.5, self.options.dt_min_s)
                    continue
                termination = TerminationInfo(
                    status="numerical_failure",
                    classification="numerical",
                    event_name=None,
                    time_s=t_curr,
                    message=f"IDAS step failed at t={t_curr:.4f}s (dt={step_dt:.4g}s): {exc}",
                )
                break

            diag_next = self._eval_diagnostics(t_curr + step_dt, x_next, z_next)

            # Check terminal events for zero-crossing (positive -> <= 0) against previous substep
            triggered: list[EventSpec] = []
            for ev in self.model.events:
                if not ev.terminal:
                    continue
                g_prev = ev.indicator(last_diag)
                g_next = ev.indicator(diag_next)
                if g_next <= 0.0 and (g_prev > 0.0 or t_curr == 0.0):
                    triggered.append(ev)

            if triggered:
                # Refine earliest crossing among all triggered terminal events
                best_t = t_curr + step_dt + 1.0
                best_ev = triggered[0]
                best_bundle = (t_curr + step_dt, x_next, z_next, q_step, diag_next)
                for ev in triggered:
                    bundle = self._refine_event(t_curr, x_curr, z_curr, step_dt, ev)
                    if bundle[0] < best_t:
                        best_t = bundle[0]
                        best_ev = ev
                        best_bundle = bundle
                t_ev, x_ev, z_ev, q_ev, diag_ev = best_bundle
                t_curr = t_ev
                x_curr = x_ev
                z_curr = z_ev
                quad_cum = quad_cum + q_ev
                times.append(t_curr)
                x_hist.append(x_curr.copy())
                z_hist.append(z_curr.copy())
                diag_hist.append(diag_ev)
                termination = TerminationInfo(
                    status=f"event:{best_ev.name}",
                    classification=best_ev.classification,
                    event_name=best_ev.name,
                    time_s=t_curr,
                    message=best_ev.description,
                )
                break

            # Accept substep
            t_curr += step_dt
            x_curr = x_next
            z_curr = z_next
            quad_cum = quad_cum + q_step
            last_diag = diag_next

            if targets:
                if t_curr >= next_t - 1e-11:
                    times.append(t_curr)
                    x_hist.append(x_curr.copy())
                    z_hist.append(z_curr.copy())
                    diag_hist.append(diag_next)
                    target_idx += 1
                    if target_idx >= len(targets):
                        break
                if step_dt >= 0.99 * dt:
                    dt = min(dt * 1.4, self.options.dt_max_s)
            else:
                times.append(t_curr)
                x_hist.append(x_curr.copy())
                z_hist.append(z_curr.copy())
                diag_hist.append(diag_next)
                dt = min(step_dt * 1.4, self.options.dt_max_s)

        if termination is None:
            termination = TerminationInfo(
                status="completed",
                classification="physical",
                event_name=None,
                time_s=t_curr,
                message=f"Reached target end time t = {t_curr:.3f} s.",
            )

        wall_s = time.perf_counter() - t_wall_start
        times_arr = np.asarray(times, dtype=float)
        x_mat = np.vstack(x_hist)
        z_mat = np.vstack(z_hist)

        # Assemble fields & scalar time series
        reg = self.model.registry
        fields: dict[str, np.ndarray] = {}
        for name, fs in reg.diff_fields.items():
            fields[name] = x_mat[:, fs.slc]
        for name, fs in reg.alg_fields.items():
            fields[name] = z_mat[:, fs.slc]
        fields["T_all"] = np.vstack([d["T"] for d in diag_hist])
        fields["s_l_all"] = np.vstack([d["s_l"] for d in diag_hist])
        fields["s_i_all"] = np.vstack([d["s_i"] for d in diag_hist])
        fields["lam_all"] = np.vstack([d["lam"] for d in diag_hist])
        fields["P_gas_all"] = np.vstack([d["P_gas"] for d in diag_hist])

        scalars: dict[str, np.ndarray] = {
            "voltage_v": np.asarray([d["voltage_v"] for d in diag_hist], dtype=float),
            "current_a_per_m2": np.asarray([d["current_a_per_m2"] for d in diag_hist], dtype=float),
            "max_ccl_ice": np.asarray([d["max_ccl_ice"] for d in diag_hist], dtype=float),
            "max_ccl_liquid": np.asarray([d["max_ccl_liquid"] for d in diag_hist], dtype=float),
            "mean_temp_k": np.asarray([d["mean_temp_k"] for d in diag_hist], dtype=float),
            "min_cl_temp_k": np.asarray([d["min_cl_temp_k"] for d in diag_hist], dtype=float),
            "max_pressure_pa": np.asarray([d["max_pressure_pa"] for d in diag_hist], dtype=float),
        }

        # Conservation budget audit from exact IDAS quadratures
        inv_end = self.model.stored_inventories(x_curr)
        budget = _build_budget_report(inv0, inv_end, quad_cum, self.model.thermal_coupled)

        # Build RunManifest with output hashes
        output_hashes = {
            "times_s": array_sha256(times_arr),
            "voltage_v": array_sha256(scalars["voltage_v"]),
            "max_ccl_ice": array_sha256(scalars["max_ccl_ice"]),
        }
        closures = {
            "phase_edges": [f"{e.donor}->{e.acceptor}" for e in self.model.phase_graph.edges],
            "gas_transport": self.model.gas_transport_mode,
            "thermal_mode": "coupled" if self.model.thermal_coupled else "isothermal",
            "protocol": self.model.protocol.description(),
            "preset": self.model.preset.name,
        }
        manifest = RunManifest.create(
            model_protocol=self.model.preset.model_protocol,
            resolved_parameters=self.model.params.to_manifest_dict(),
            closures=closures,
            solver_options=self.options.to_dict(),
            config_hash=self.model.params.config_hash(),
            calibration_status=self.model.preset.calibration_status,
            output_hashes=output_hashes,
        )

        return SimulationResult(
            times_s=times_arr,
            x_centers_m=self.model.stack.x_centers_m.copy(),
            fields=fields,
            scalars=scalars,
            termination=termination,
            budget=budget,
            manifest=manifest,
            wall_time_s=wall_s,
            convergence="not_established_by_single_run",
        )


def _rel_residual(delta_stored: float, expected_change: float, scale_floor: float) -> float:
    denom = max(abs(delta_stored), abs(expected_change), scale_floor)
    return abs(delta_stored - expected_change) / denom


def _build_budget_report(
    inv0: dict[str, float],
    inv_end: dict[str, float],
    q: np.ndarray,
    thermal_coupled: bool,
) -> BudgetReport:
    """Compare stored inventory changes against exact IDAS integrated fluxes/sources."""
    q_w_bdry, q_w_rxn = float(q[0]), float(q[1])
    q_h2_bdry, q_h2_rxn = float(q[2]), float(q[3])
    q_o2_bdry, q_o2_rxn = float(q[4]), float(q[5])
    q_n2_bdry = float(q[6])
    q_e_bdry, q_e_rxn, q_e_elec = float(q[7]), float(q[8]), float(q[9])
    q_chg_an, q_chg_ca = float(q[10]), float(q[11])

    dw = inv_end["water_mol_per_m2"] - inv0["water_mol_per_m2"]
    w_res = _rel_residual(dw, q_w_bdry + q_w_rxn, max(abs(inv0["water_mol_per_m2"]), 1e-6))

    dh2 = inv_end["h2_mol_per_m2"] - inv0["h2_mol_per_m2"]
    h2_res = _rel_residual(dh2, q_h2_bdry + q_h2_rxn, max(abs(inv0["h2_mol_per_m2"]), 1e-6))

    do2 = inv_end["o2_mol_per_m2"] - inv0["o2_mol_per_m2"]
    o2_res = _rel_residual(do2, q_o2_bdry + q_o2_rxn, max(abs(inv0["o2_mol_per_m2"]), 1e-6))

    dn2 = inv_end["n2_mol_per_m2"] - inv0["n2_mol_per_m2"]
    n2_res = _rel_residual(dn2, q_n2_bdry, max(abs(inv0["n2_mol_per_m2"]), 1e-6))

    dE = inv_end["enthalpy_j_per_m2"] - inv0["enthalpy_j_per_m2"]
    e_expected_raw = q_e_bdry + q_e_rxn - q_e_elec
    if thermal_coupled:
        e_expected = e_expected_raw
        e_scale = max(abs(inv0["enthalpy_j_per_m2"]), abs(q_e_rxn), 1.0)
        e_res = _rel_residual(dE, e_expected, e_scale)
        thermostat_heat = 0.0
    else:
        # In isothermal mode the thermostat extracts (e_expected_raw - dE) to hold T constant
        thermostat_heat = e_expected_raw - dE
        e_expected = dE
        e_res = 0.0

    chg_res = abs(q_chg_an - q_chg_ca) / max(abs(q_chg_an), abs(q_chg_ca), 1e-6)

    return BudgetReport(
        water_rel_residual=w_res,
        species_rel_residuals={"h2": h2_res, "o2": o2_res, "n2": n2_res},
        energy_rel_residual=e_res,
        charge_rel_residual=chg_res,
        details={
            "delta_water_mol_per_m2": dw,
            "expected_water_mol_per_m2": q_w_bdry + q_w_rxn,
            "water_rxn_mol_per_m2": q_w_rxn,
            "water_bdry_mol_per_m2": q_w_bdry,
            "delta_enthalpy_j_per_m2": dE,
            "expected_enthalpy_j_per_m2": e_expected,
            "energy_bdry_j_per_m2": q_e_bdry,
            "energy_rxn_j_per_m2": q_e_rxn,
            "energy_elec_j_per_m2": q_e_elec,
            "thermostat_heat_j_per_m2": thermostat_heat,
            "charge_anode_c_per_m2": q_chg_an,
            "charge_cathode_c_per_m2": q_chg_ca,
        },
    )


def solve_macro(
    preset: str = "standard",
    *,
    t_end_s: float = 300.0,
    overrides: dict[str, Any] | None = None,
    stack: Any = None,
    protocol: Any = None,
    phase_graph: Any = None,
    events: list[EventSpec] | None = None,
    solver_options: SolverOptions | None = None,
    t_eval_s: np.ndarray | None = None,
) -> SimulationResult:
    """Convenience one-liner to build and solve a 1D macro cold-start simulation."""
    model = MacroModel(
        preset=preset,
        overrides=overrides,
        stack=stack,
        protocol=protocol,
        phase_graph=phase_graph,
        events=events,
    )
    solver = MacroSolver(model, options=solver_options)
    return solver.solve(t_end_s=t_end_s, t_eval_s=t_eval_s)
