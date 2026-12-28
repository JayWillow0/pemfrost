"""Monolithic CasADi + SUNDIALS IDAS solver pipeline for :class:`MacroModel`."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping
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
from pemfrost.core.tabulated import Tabulated1D, Tabulated2D
from pemfrost.macro.events import EventSpec
from pemfrost.macro.model import MacroModel
from pemfrost.macro.protocols import PiecewiseProfile


def _eval_event_indicator(
    event: EventSpec,
    diag: dict[str, Any],
    *,
    context: str,
) -> float:
    """Evaluate an event indicator and reject non-finite values explicitly."""
    g = float(event.indicator(diag))
    if not math.isfinite(g):
        raise SolverConvergenceError(
            f"Non-finite event indicator for '{event.name}' {context}: {g!r}."
        )
    return g


def _fingerprint_cathode_closures(
    closures_map: Mapping[str, Any],
    params: Any,
) -> dict[str, Any]:
    """Build a deterministic manifest fingerprint for layer-scoped cathode closures."""
    if not closures_map:
        return {}
    out: dict[str, Any] = {}
    gas_probes = (
        (0.30, 0.0, 0.0),
        (0.30, 0.0, 0.25),
        (0.30, 0.10, 0.25),
        (0.30, 0.0, 0.50),
        (0.30, 0.0, 0.75),
        (0.30, 0.0, 0.90),
        (0.40, 0.0, 0.25),
        (0.40, 0.10, 0.50),
    )
    ecsa_probes = (
        (0.0, 0.0),
        (0.25, 0.0),
        (0.25, 0.10),
        (0.50, 0.0),
        (0.50, 0.15),
        (0.75, 0.0),
        (0.90, 0.0),
    )
    for key in sorted(closures_map):
        fn = closures_map[key]
        h = hashlib.sha256()
        qualname = getattr(fn, "__qualname__", type(fn).__name__)
        h.update(f"{key}:{qualname}".encode())

        # Include explicit constructor metadata when declared by built-in or user closures
        raw_meta = getattr(fn, "_pemfrost_closure_metadata", None)
        explicit_meta: dict[str, Any] | None = None
        if isinstance(raw_meta, Mapping):
            explicit_meta = dict(raw_meta)
            h.update(
                json.dumps(explicit_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
            )

        # Hash any embedded Tabulated1D / Tabulated2D closure cells deterministically
        fn_closure = getattr(fn, "__closure__", None) or ()
        tab_names: list[str] = []
        for cell in fn_closure:
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, Tabulated1D):
                tab_names.append(val.name)
                h.update(val.name.encode("utf-8"))
                h.update(val.interp.encode("utf-8"))
                h.update(array_sha256(val.x).encode("utf-8"))
                h.update(array_sha256(val.y).encode("utf-8"))
            elif isinstance(val, Tabulated2D):
                tab_names.append(val.name)
                h.update(val.name.encode("utf-8"))
                h.update(val.interp.encode("utf-8"))
                h.update(array_sha256(val.x).encode("utf-8"))
                h.update(array_sha256(val.y).encode("utf-8"))
                h.update(array_sha256(val.z).encode("utf-8"))
        # Multi-point scalar probes (fault-isolated per probe slot)
        probe_records: list[tuple[int, str, str]] = []
        probe_succeeded = 0
        probe_total = 0
        if key == "gas.effective_diffusivity_factor":
            probe_total = len(gas_probes)
            for idx, (eps_val, sl_val, si_val) in enumerate(gas_probes):
                try:
                    val = float(fn(eps_val, sl_val, si_val, 5.0e-8, params))
                except Exception as exc:
                    probe_records.append((idx, "error", type(exc).__name__))
                else:
                    if math.isfinite(val):
                        norm_val = 0.0 if val == 0.0 else val
                        probe_succeeded += 1
                        probe_records.append((idx, "ok", repr(norm_val)))
                    else:
                        probe_records.append((idx, "nonfinite", repr(val)))
        elif key == "electrochem.ecsa_availability":
            probe_total = len(ecsa_probes)
            for idx, (si_val, sl_val) in enumerate(ecsa_probes):
                try:
                    val = float(fn(si_val, sl_val, params))
                except Exception as exc:
                    probe_records.append((idx, "error", type(exc).__name__))
                else:
                    if math.isfinite(val):
                        norm_val = 0.0 if val == 0.0 else val
                        probe_succeeded += 1
                        probe_records.append((idx, "ok", repr(norm_val)))
                    else:
                        probe_records.append((idx, "nonfinite", repr(val)))
        if probe_records:
            h.update(json.dumps(probe_records, separators=(",", ":")).encode("utf-8"))

        scope_parts: list[str] = []
        if explicit_meta is not None:
            scope_parts.append("metadata")
        if tab_names:
            scope_parts.append("tables")
        if probe_total > 0:
            if probe_succeeded == probe_total:
                scope_parts.append("probes" if scope_parts else "probe_only")
            elif probe_succeeded > 0:
                scope_parts.append("probe_partial")
            else:
                scope_parts.append("probe_failed")
        if not scope_parts:
            scope = "unprobed"
        elif scope_parts == ["tables"]:
            scope = "tables_only"
        else:
            scope = "+".join(scope_parts)

        entry: dict[str, Any] = {
            "callable": qualname,
            "tables": tab_names,
            "fingerprint_scope": scope,
            "probe_succeeded": probe_succeeded,
            "probe_total": probe_total,
            "digest": h.hexdigest(),
        }
        if explicit_meta is not None:
            entry["metadata"] = explicit_meta
        out[key] = entry
    return out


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
        """Serialize solver options to a JSON-safe dictionary for manifests."""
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


@dataclass(frozen=True)
class ExternalCellFieldSpec:
    """Specification of runtime cell-level override parameters compiled into the CasADi DAE.

    Each entry in ``fields`` pairs an override key accepted by
    :meth:`MacroModel.evaluate_system` (e.g. ``"d_o2_rel_mol"``, ``"ecsa_c"``)
    with an ordered tuple of global 1D cell indices. Values are packed flat in
    the exact order declared by ``fields``.
    """

    fields: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def n_params(self) -> int:
        """Total number of flat scalar external cell-field parameters."""
        return sum(len(idxs) for _, idxs in self.fields)


class MacroSolver:
    """Compiles and integrates a :class:`MacroModel` using CasADi AD + SUNDIALS IDAS."""

    def __init__(
        self,
        model: MacroModel,
        options: SolverOptions | None = None,
        *,
        ext_param_spec: ExternalCellFieldSpec | None = None,
    ) -> None:
        self.model = model
        self.options = options if options is not None else SolverOptions()
        self.ext_param_spec: ExternalCellFieldSpec | None = ext_param_spec
        self._n_ext: int = ext_param_spec.n_params if ext_param_spec is not None else 0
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
        t_init_sym = ca.SX.sym("t_init")

        p_ext_sym: Any = None
        cell_overrides: dict[str, dict[int, Any]] | None = None
        if self._n_ext > 0 and self.ext_param_spec is not None:
            p_ext_sym = ca.SX.sym("p_ext", self._n_ext)
            cell_overrides = {}
            cursor = 0
            for field_name, idxs in self.ext_param_spec.fields:
                bucket = cell_overrides.setdefault(field_name, {})
                for cid in idxs:
                    bucket[int(cid)] = p_ext_sym[cursor]
                    cursor += 1

        # 1. Compile algebraic rootfinder for homotopy consistent initialization & re-sync
        sys_init = self.model.evaluate_system(
            t_init_sym,
            x_sym,
            z_sym,
            load_scale=load_scale_sym,
            cell_overrides=cell_overrides,
        )
        rf_inputs = (
            [z_sym, x_sym, load_scale_sym, t_init_sym, p_ext_sym]
            if p_ext_sym is not None
            else [z_sym, x_sym, load_scale_sym, t_init_sym]
        )
        alg_row_scales = self._compute_alg_row_scales()
        self._alg_row_scales: np.ndarray = alg_row_scales
        alg_fn = ca.Function("alg_init", rf_inputs, [sys_init.alg / ca.DM(alg_row_scales)])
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
        sys_dae = self.model.evaluate_system(
            t_phys,
            x_phys_expr,
            z_sym,
            load_scale=1.0,
            cell_overrides=cell_overrides,
        )
        p_dae = ca.vertcat(p_time, p_ext_sym) if p_ext_sym is not None else p_time
        dae_dict = {
            "x": x_scaled_sym,
            "z": z_sym,
            "p": p_dae,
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

        # 3. Fast compiled observable evaluator (V_cell, I_load, T, s_l, s_i, lam, P_gas, c_o2, eta_cell)
        t_obs = ca.SX.sym("t_obs")
        sys_obs = self.model.evaluate_system(
            t_obs, x_sym, z_sym, load_scale=1.0, cell_overrides=cell_overrides
        )
        obs = sys_obs.observables
        obs_inputs = (
            [t_obs, x_sym, z_sym, p_ext_sym] if p_ext_sym is not None else [t_obs, x_sym, z_sym]
        )
        self._obs_fn = ca.Function(
            "obs_eval",
            obs_inputs,
            [
                sys_obs.voltage_v,
                sys_obs.current_a_per_m2,
                ca.vertcat(*obs["T"]),
                ca.vertcat(*obs["s_l"]),
                ca.vertcat(*obs["s_i"]),
                ca.vertcat(*obs["lam"]),
                ca.vertcat(*obs["P_gas"]),
                ca.vertcat(*obs["c_o2"]),
                ca.vertcat(*obs["eta_cell"]),
            ],
        )

    def _compute_alg_row_scales(self) -> np.ndarray:
        """Compute fixed positive physical conductance row scales for ``init_rf``.

        High-conductivity electronic cells (``sigma_s / dx_m ~ 1e8 A/(m^2*V)``)
        have an irreducible IEEE-754 float64 residual floor of
        ``O(eps_mach * G_s * 1 V) ~ 2e-8 A/m^2`` on the unscaled current balance.
        Dividing each row by ``max(G_row * 1e-6, 1.0)`` keeps ``D^-1 F_alg = 0``
        mathematically equivalent to ``F_alg = 0``, keeps the scaled ULP floor
        near ``2e-10 << abstol = 1e-8`` across CPU architectures and grid
        refinements, and guarantees potential accuracy ``<= 1e-14 V``.
        """
        s = self.model.stack
        reg = self.model.registry
        scales: list[float] = []
        for name, fs in reg.alg_fields.items():
            if name == "phi_s":
                for g in fs.cell_indices:
                    gi = int(g)
                    diag = 0.0
                    if gi == 0:
                        diag += 2.0 * float(s.sigma_s[gi]) / float(s.dx_m[gi])
                    elif s.has_electronic[gi - 1]:
                        diag += 1.0 / (
                            0.5 * float(s.dx_m[gi - 1]) / float(s.sigma_s[gi - 1])
                            + 0.5 * float(s.dx_m[gi]) / float(s.sigma_s[gi])
                        )
                    if gi < s.n_cells - 1 and s.has_electronic[gi + 1]:
                        diag += 1.0 / (
                            0.5 * float(s.dx_m[gi]) / float(s.sigma_s[gi])
                            + 0.5 * float(s.dx_m[gi + 1]) / float(s.sigma_s[gi + 1])
                        )
                    scales.append(max(diag * 1.0e-6, 1.0))
            elif name == "phi_m":
                for g in fs.cell_indices:
                    gi = int(g)
                    scales.append(max((1.0 / float(s.dx_m[gi])) * 1.0e-6, 1.0))
            elif name == "I_load":
                if self.model.protocol.mode == "power":
                    proto = self.model.protocol
                    if hasattr(proto, "values"):
                        p_ref = max(abs(float(v)) for v in proto.values)
                    else:
                        p_ref = abs(float(proto.evaluate(0.0)))
                    scales.append(max(p_ref * 1.0e-6, 1.0))
                else:
                    scales.append(1.0)
            else:
                scales.extend([1.0] * fs.size)
        return np.asarray(scales, dtype=float)

    def _validate_ext_params(self, ext_params: np.ndarray | None) -> np.ndarray | None:
        if self._n_ext == 0:
            if ext_params is not None and len(ext_params) > 0:
                raise ValueError("ext_params passed to MacroSolver without ext_param_spec.")
            return None
        if ext_params is None:
            raise ValueError(
                f"ext_params of length {self._n_ext} is required when ext_param_spec is set."
            )
        arr = np.asarray(ext_params, dtype=float).ravel()
        if arr.size != self._n_ext:
            raise ValueError(f"Expected ext_params of length {self._n_ext}, got {arr.size}.")
        return arr

    def initialize_algebraic(
        self,
        x0: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
        t_s: float = 0.0,
    ) -> np.ndarray:
        """Solve ``F_alg(t_s, x0, z0) = 0`` via load homotopy continuation."""
        p_ext = self._validate_ext_params(ext_params)
        z_curr = self.model.initial_algebraic_guess(x0)
        steps = self.options.homotopy_steps if self.model.protocol.mode != "voltage" else (1.0,)
        try:
            for frac in steps:
                if p_ext is not None:
                    z_sol = self._rootfinder(z_curr, x0, float(frac), float(t_s), p_ext)
                else:
                    z_sol = self._rootfinder(z_curr, x0, float(frac), float(t_s))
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

    def reinitialize_algebraic(
        self,
        x: np.ndarray,
        z_guess: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
        t_s: float = 0.0,
    ) -> np.ndarray:
        """Re-synchronize algebraic state ``z`` after runtime external-parameter updates."""
        p_ext = self._validate_ext_params(ext_params)
        try:
            if p_ext is not None:
                z_sol = self._rootfinder(z_guess, x, 1.0, float(t_s), p_ext)
            else:
                z_sol = self._rootfinder(z_guess, x, 1.0, float(t_s))
            z_out = np.asarray(z_sol, dtype=float).ravel()
            if np.all(np.isfinite(z_out)):
                return z_out
        except Exception:
            pass
        return self.initialize_algebraic(x, ext_params=p_ext, t_s=t_s)

    def eval_diagnostics(
        self,
        t_s: float,
        x: np.ndarray,
        z: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Evaluate physical diagnostics and per-cell observables at ``(t_s, x, z)``."""
        p_ext = self._validate_ext_params(ext_params)
        s = self.model.stack
        out = self._obs_fn(t_s, x, z, p_ext) if p_ext is not None else self._obs_fn(t_s, x, z)
        v_cell = float(out[0])
        i_load = float(out[1])
        t_arr = np.asarray(out[2], dtype=float).ravel()
        sl_arr = np.asarray(out[3], dtype=float).ravel()
        si_arr = np.asarray(out[4], dtype=float).ravel()
        lam_arr = np.asarray(out[5], dtype=float).ravel()
        pgas_arr = np.asarray(out[6], dtype=float).ravel()
        co2_arr = np.asarray(out[7], dtype=float).ravel()
        eta_arr = np.asarray(out[8], dtype=float).ravel()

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
            "c_o2": co2_arr,
            "eta_cell": eta_arr,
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

    def _eval_diagnostics(
        self,
        t_s: float,
        x: np.ndarray,
        z: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
    ) -> dict[str, Any]:
        return self.eval_diagnostics(t_s, x, z, ext_params=ext_params)

    def _step_idas(
        self,
        t_start: float,
        dt: float,
        x: np.ndarray,
        z: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_ext = self._validate_ext_params(ext_params)
        p_vec: Any = np.concatenate(([t_start, dt], p_ext)) if p_ext is not None else [t_start, dt]
        res = self._integrator(x0=x / self._x_scale, z0=z, p=p_vec)
        xf = np.asarray(res["xf"], dtype=float).ravel() * self._x_scale
        zf = np.asarray(res["zf"], dtype=float).ravel()
        qf = np.asarray(res["qf"], dtype=float).ravel()
        if not (np.all(np.isfinite(xf)) and np.all(np.isfinite(zf)) and np.all(np.isfinite(qf))):
            raise SolverConvergenceError(
                f"Non-finite state returned by IDAS at t={t_start + dt:.6g}s."
            )
        return xf, zf, qf

    def step_once(
        self,
        t_start: float,
        dt: float,
        x: np.ndarray,
        z: np.ndarray,
        *,
        ext_params: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance the compiled DAE by ``dt`` seconds with optional external parameters."""
        x_next, z_next, q_step = self._step_idas(t_start, dt, x, z, ext_params=ext_params)
        diag_next = self.eval_diagnostics(t_start + dt, x_next, z_next, ext_params=ext_params)
        return x_next, z_next, q_step, diag_next

    def refine_event(
        self,
        t_lo: float,
        x_lo: np.ndarray,
        z_lo: np.ndarray,
        dt_full: float,
        event: EventSpec,
        *,
        ext_params: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Refine the exact event crossing in ``(t_lo, t_lo + dt_full]`` via bisection.

        Raises :class:`SolverConvergenceError` if any bisection trial fails instead of
        silently returning an unrefined step endpoint.
        """
        a = 0.0
        b = dt_full
        try:
            x_best, z_best, q_best = self._step_idas(t_lo, b, x_lo, z_lo, ext_params=ext_params)
            diag_best = self.eval_diagnostics(t_lo + b, x_best, z_best, ext_params=ext_params)
            _eval_event_indicator(event, diag_best, context=f"at upper bracket t={t_lo + b:.6f} s")
        except (RuntimeError, ValueError, ArithmeticError, SolverConvergenceError) as exc:
            raise SolverConvergenceError(
                f"Event refinement endpoint evaluation failed for '{event.name}' "
                f"in ({t_lo:.6f}, {t_lo + dt_full:.6f}] s: {exc}"
            ) from exc

        for _ in range(self.options.event_refine_iters):
            mid = 0.5 * (a + b)
            if mid <= 1e-12:
                break
            try:
                xm, zm, qm = self._step_idas(t_lo, mid, x_lo, z_lo, ext_params=ext_params)
                dm = self.eval_diagnostics(t_lo + mid, xm, zm, ext_params=ext_params)
            except (RuntimeError, ValueError, ArithmeticError, SolverConvergenceError) as exc:
                raise SolverConvergenceError(
                    f"Event refinement failed for '{event.name}' at t={t_lo + mid:.6f} s "
                    f"within confirmed bracket ({t_lo + a:.6f}, {t_lo + b:.6f}] s: {exc}"
                ) from exc
            if not (np.isfinite(dm["voltage_v"]) and np.isfinite(dm["max_total_sat"])):
                raise SolverConvergenceError(
                    f"Non-finite diagnostics during event refinement for '{event.name}' "
                    f"at t={t_lo + mid:.6f} s within ({t_lo + a:.6f}, {t_lo + b:.6f}] s."
                )
            g_mid = _eval_event_indicator(
                event,
                dm,
                context=f"during event refinement at t={t_lo + mid:.6f} s",
            )
            if g_mid <= 0.0:
                b = mid
                x_best, z_best, q_best, diag_best = xm, zm, qm, dm
            else:
                a = mid
        return t_lo + b, x_best, z_best, q_best, diag_best

    def _refine_event(
        self,
        t_lo: float,
        x_lo: np.ndarray,
        z_lo: np.ndarray,
        dt_full: float,
        event: EventSpec,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        return self.refine_event(t_lo, x_lo, z_lo, dt_full, event)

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

        # Check if any terminal event or domain guard is already violated at t = 0
        times: list[float] = [0.0]
        x_hist: list[np.ndarray] = [x_curr.copy()]
        z_hist: list[np.ndarray] = [z_curr.copy()]
        diag_hist: list[dict[str, Any]] = [diag0]
        termination: TerminationInfo | None = None
        try:
            initial_triggered: list[EventSpec] = []
            for ev in self.model.events:
                if not ev.terminal:
                    continue
                if _eval_event_indicator(ev, diag0, context="at initial state t=0.0 s") <= 0.0:
                    initial_triggered.append(ev)
            if initial_triggered:
                first_ev = initial_triggered[0]
                termination = TerminationInfo(
                    status=f"event:{first_ev.name}",
                    classification=first_ev.classification,
                    event_name=first_ev.name,
                    time_s=0.0,
                    message=f"{first_ev.description} (already satisfied at initial state t = 0 s).",
                )
        except SolverConvergenceError as exc:
            termination = TerminationInfo(
                status="numerical_failure",
                classification="numerical",
                event_name=None,
                time_s=0.0,
                message=str(exc),
            )

        # Build sorted, deduplicated step targets and piecewise protocol knots
        if t_eval_s is not None:
            grid = np.asarray(t_eval_s, dtype=float)
            raw_targets = sorted({float(v) for v in grid if 0.0 < v <= t_end_s})
            targets = raw_targets
            if not targets or targets[-1] < t_end_s - 1e-12:
                targets.append(float(t_end_s))
        else:
            targets = []

        proto_knots: list[float] = (
            sorted(
                {
                    float(tk)
                    for tk in self.model.protocol.times_s
                    if 0.0 < float(tk) < t_end_s - 1e-12
                }
            )
            if isinstance(self.model.protocol, PiecewiseProfile)
            else []
        )
        knot_idx = 0

        dt = min(self.options.dt_initial_s, t_end_s)
        target_idx = 0
        last_diag = diag0
        n_substep_backoffs = 0

        while termination is None and t_curr < t_end_s - 1e-12:
            while knot_idx < len(proto_knots) and proto_knots[knot_idx] <= t_curr + 1e-12:
                knot_idx += 1
            if targets:
                next_t = targets[target_idx]
                rem = next_t - t_curr
                step_dt = min(dt, rem)
            else:
                next_t = t_end_s
                rem = t_end_s - t_curr
                step_dt = min(dt, rem)
            if knot_idx < len(proto_knots):
                step_dt = min(step_dt, proto_knots[knot_idx] - t_curr)

            try:
                x_next, z_next, q_step = self._step_idas(t_curr, step_dt, x_curr, z_curr)
                diag_next = self._eval_diagnostics(t_curr + step_dt, x_next, z_next)
                if not (
                    np.isfinite(diag_next["voltage_v"]) and np.isfinite(diag_next["max_total_sat"])
                ):
                    raise SolverConvergenceError(
                        f"Non-finite diagnostics at t={t_curr + step_dt:.6g}s."
                    )
            except Exception as exc:
                # Adaptive substep backoff on stiff transients in both free-step and t_eval_s modes
                if step_dt > self.options.dt_min_s * 1.01:
                    dt = max(step_dt * 0.5, self.options.dt_min_s)
                    n_substep_backoffs += 1
                    continue
                if t_curr > times[-1] + 1e-12:
                    # Append final accepted substep so budget inventories match quad_cum & termination time
                    times.append(t_curr)
                    x_hist.append(x_curr.copy())
                    z_hist.append(z_curr.copy())
                    diag_hist.append(last_diag)
                termination = TerminationInfo(
                    status="numerical_failure",
                    classification="numerical",
                    event_name=None,
                    time_s=t_curr,
                    message=f"IDAS step failed at t={t_curr:.4f}s (dt={step_dt:.4g}s): {exc}",
                )
                break

            # Check terminal events for zero-crossing (positive -> <= 0) against previous substep
            triggered: list[EventSpec] = []
            try:
                for ev in self.model.events:
                    if not ev.terminal:
                        continue
                    g_prev = _eval_event_indicator(ev, last_diag, context=f"at t={t_curr:.6f} s")
                    g_next = _eval_event_indicator(
                        ev, diag_next, context=f"at t={t_curr + step_dt:.6f} s"
                    )
                    if g_next <= 0.0 and (g_prev > 0.0 or t_curr == 0.0):
                        triggered.append(ev)
            except SolverConvergenceError as exc:
                if step_dt > self.options.dt_min_s * 1.01:
                    dt = max(step_dt * 0.5, self.options.dt_min_s)
                    n_substep_backoffs += 1
                    continue
                if t_curr > times[-1] + 1e-12:
                    times.append(t_curr)
                    x_hist.append(x_curr.copy())
                    z_hist.append(z_curr.copy())
                    diag_hist.append(last_diag)
                termination = TerminationInfo(
                    status="numerical_failure",
                    classification="numerical",
                    event_name=None,
                    time_s=t_curr,
                    message=str(exc),
                )
                break

            if triggered:
                # Refine all triggered terminal events without silent fallback: if any candidate
                # root fails to refine, back off dt to isolate the earliest crossing cleanly,
                # or terminate with numerical_failure preserving 0..t_curr if unrecoverable.
                refined_candidates: list[
                    tuple[
                        float,
                        EventSpec,
                        tuple[float, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]],
                    ]
                ] = []
                failed_candidates: list[tuple[EventSpec, Exception]] = []
                for ev in triggered:
                    try:
                        bundle = self._refine_event(t_curr, x_curr, z_curr, step_dt, ev)
                        refined_candidates.append((bundle[0], ev, bundle))
                    except (
                        RuntimeError,
                        ValueError,
                        ArithmeticError,
                        SolverConvergenceError,
                    ) as exc:
                        failed_candidates.append((ev, exc))

                if failed_candidates:
                    if step_dt > self.options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.options.dt_min_s)
                        n_substep_backoffs += 1
                        continue
                    if t_curr > times[-1] + 1e-12:
                        times.append(t_curr)
                        x_hist.append(x_curr.copy())
                        z_hist.append(z_curr.copy())
                        diag_hist.append(last_diag)
                    failed_names = ", ".join(ev.name for ev, _ in failed_candidates)
                    first_err = failed_candidates[0][1]
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=(
                            f"Event refinement failed for [{failed_names}] in "
                            f"({t_curr:.6f}, {t_curr + step_dt:.6f}] s: {first_err}"
                        ),
                    )
                    break

                _, best_ev, best_bundle = min(refined_candidates, key=lambda item: item[0])
                t_ev, x_ev, z_ev, q_ev, diag_ev = best_bundle
                try:
                    for ev in self.model.events:
                        if ev.terminal:
                            _eval_event_indicator(
                                ev,
                                diag_ev,
                                context=f"at refined terminal state t={t_ev:.6f} s",
                            )
                except SolverConvergenceError as exc:
                    if step_dt > self.options.dt_min_s * 1.01:
                        dt = max(step_dt * 0.5, self.options.dt_min_s)
                        n_substep_backoffs += 1
                        continue
                    if t_curr > times[-1] + 1e-12:
                        times.append(t_curr)
                        x_hist.append(x_curr.copy())
                        z_hist.append(z_curr.copy())
                        diag_hist.append(last_diag)
                    termination = TerminationInfo(
                        status="numerical_failure",
                        classification="numerical",
                        event_name=None,
                        time_s=t_curr,
                        message=str(exc),
                    )
                    break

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
        return self.assemble_result(
            times=times,
            x_hist=x_hist,
            z_hist=z_hist,
            diag_hist=diag_hist,
            inv0=inv0,
            quad_cum=quad_cum,
            termination=termination,
            wall_s=wall_s,
            extra_closures={"n_substep_backoffs": n_substep_backoffs},
        )

    def assemble_result(
        self,
        *,
        times: list[float],
        x_hist: list[np.ndarray],
        z_hist: list[np.ndarray],
        diag_hist: list[dict[str, Any]],
        inv0: dict[str, float],
        quad_cum: np.ndarray,
        termination: TerminationInfo,
        wall_s: float,
        extra_closures: dict[str, Any] | None = None,
        model_protocol_override: str | None = None,
        seed: int | None = None,
    ) -> SimulationResult:
        """Assemble a :class:`SimulationResult` with exact IDAS conservation budgets."""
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
        fields["c_o2_all"] = np.vstack([d["c_o2"] for d in diag_hist])
        fields["eta_all"] = np.vstack([d["eta_cell"] for d in diag_hist])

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
        inv_end = self.model.stored_inventories(x_hist[-1])
        budget = _build_budget_report(inv0, inv_end, quad_cum, self.model.thermal_coupled)

        # Build RunManifest with output hashes
        output_hashes = {
            "times_s": array_sha256(times_arr),
            "voltage_v": array_sha256(scalars["voltage_v"]),
            "max_ccl_ice": array_sha256(scalars["max_ccl_ice"]),
        }
        stack_hash = self.model.stack.geometry_hash()
        cathode_closure_meta = _fingerprint_cathode_closures(
            self.model._cathode_cl_mpl_closures, self.model.params
        )
        closures: dict[str, Any] = {
            "phase_edges": [f"{e.donor}->{e.acceptor}" for e in self.model.phase_graph.edges],
            "gas_transport": self.model.gas_transport_mode,
            "thermal_mode": "coupled" if self.model.thermal_coupled else "isothermal",
            "protocol": self.model.protocol.description(),
            "preset": self.model.preset.name,
            "stack_n_cells": self.model.stack.n_cells,
            "stack_geometry_hash": stack_hash,
            "stack_layers": [
                {
                    "name": layer.name,
                    "n_cells": layer.n_cells,
                    "grading": layer.grading,
                    "grading_ratio": layer.grading_ratio,
                }
                for layer in self.model.stack.layers
            ],
            "cathode_cl_mpl_closures": cathode_closure_meta,
        }
        if extra_closures:
            closures.update(extra_closures)
        resolved_model_protocol = (
            model_protocol_override
            if model_protocol_override is not None
            else self.model.preset.model_protocol
        )
        config_payload: dict[str, Any] = {
            "model_protocol": resolved_model_protocol,
            "params_config_hash": self.model.params.config_hash(),
            "protocol": self.model.protocol.description(),
            "stack_geometry_hash": stack_hash,
            "cathode_cl_mpl_closures": cathode_closure_meta,
        }
        if extra_closures:
            for cfg_key in ("online_coupling", "micro_geometry_hash", "micro_seed"):
                if cfg_key in extra_closures:
                    config_payload[cfg_key] = extra_closures[cfg_key]
        manifest_config_hash = hashlib.sha256(
            json.dumps(
                config_payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        manifest = RunManifest.create(
            model_protocol=resolved_model_protocol,
            resolved_parameters=self.model.params.to_manifest_dict(),
            closures=closures,
            solver_options=self.options.to_dict(),
            config_hash=manifest_config_hash,
            seed=seed,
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
    cathode_cl_mpl_closures: Any = None,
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
        cathode_cl_mpl_closures=cathode_cl_mpl_closures,
    )
    solver = MacroSolver(model, options=solver_options)
    return solver.solve(t_end_s=t_end_s, t_eval_s=t_eval_s)
