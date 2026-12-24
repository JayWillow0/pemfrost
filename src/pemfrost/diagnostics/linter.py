"""Pre-integration smoothness, monotonicity, positivity, and conservation linter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pemfrost.core.parameters import ParameterSet
from pemfrost.physics.phase_change import PhaseChangeGraph, resolve_product_water_weights

LintLevel = Literal["error", "warning"]


@dataclass(frozen=True)
class LintFinding:
    """Single diagnostic finding emitted by :func:`lint_model`."""

    level: LintLevel
    key: str
    check: str
    message: str
    metric: float | None = None


@dataclass(frozen=True)
class LintReport:
    """Aggregate report from :func:`lint_model`."""

    findings: tuple[LintFinding, ...]

    @property
    def errors(self) -> tuple[LintFinding, ...]:
        """Tuple of error-level findings."""
        return tuple(f for f in self.findings if f.level == "error")

    @property
    def warnings(self) -> tuple[LintFinding, ...]:
        """Tuple of warning-level findings."""
        return tuple(f for f in self.findings if f.level == "warning")

    @property
    def ok(self) -> bool:
        """Whether the report contains zero error-level findings."""
        return len(self.errors) == 0

    @property
    def is_smooth(self) -> bool:
        """Whether all probed closures passed continuity checks without jump findings."""
        return not any(f.check == "smoothness" for f in self.findings)


def _probe_continuity_1d(
    fn: Any,
    grid: np.ndarray,
    *,
    jump_ratio_threshold: float = 15.0,
) -> tuple[bool, float, float]:
    """Probe a 1D scalar callable for C0 jump discontinuities.

    Returns ``(has_discontinuity, max_jump_ratio, x_at_max)``.
    """
    vals = np.asarray([float(fn(float(x))) for x in grid], dtype=float)
    if not np.all(np.isfinite(vals)):
        return True, float("inf"), float(grid[int(np.argmax(~np.isfinite(vals)))])

    diffs = np.abs(np.diff(vals))
    med = float(np.median(diffs))
    scale = max(med, float(np.percentile(diffs, 75)) * 0.25, 1e-18)
    ratios = diffs / scale
    idx = int(np.argmax(ratios))
    max_ratio = float(ratios[idx])
    # Refine around worst interval with 20x finer step: a C0 jump stays constant while smooth df shrinks 20x
    if max_ratio > jump_ratio_threshold:
        x_lo, x_hi = float(grid[idx]), float(grid[idx + 1])
        fine = np.linspace(x_lo, x_hi, 21)
        fine_vals = np.asarray([float(fn(float(x))) for x in fine], dtype=float)
        fine_max = float(np.max(np.abs(np.diff(fine_vals))))
        coarse_jump = float(diffs[idx])
        # Smooth function: fine_max ~ coarse_jump / 20; C0 jump: fine_max ~ coarse_jump
        if coarse_jump > 1e-15 and (fine_max / coarse_jump) > 0.4:
            return True, max_ratio, 0.5 * (x_lo + x_hi)
    return False, max_ratio, float(grid[idx])


def lint_model(
    target: Any,
    *,
    phase_graph: PhaseChangeGraph | None = None,
) -> LintReport:
    """Probe closures of a ``MacroModel``, ``Preset``, or ``ParameterSet`` before integration.

    Checks performed:
    1. **Smoothness (C0 jump detection)**: ``ionomer.diffusivity`` (e.g. flags
       literal ``lambda = 2`` discontinuity), ``ionomer.lambda_eq``,
       ``ionomer.lambda_sat``, ``thermo.p_sat_liquid``, ``thermo.p_sat_ice``.
    2. **Monotonicity**: ``capillary.pc_curve`` must be non-decreasing in ``s_l``
       for both hydrophobic and hydrophilic contact angles.
    3. **Positivity**: heat capacities, water/ice densities, liquid/gas
       viscosities, and proton conductivity must stay strictly positive.
    4. **Conservation**: product-water weights sum to 1 and ``PhaseChangeGraph``
       net sources sum identically to 0 across all phases.
    """
    if hasattr(target, "params"):
        params: ParameterSet = target.params
        graph = phase_graph if phase_graph is not None else getattr(target, "phase_graph", None)
    elif isinstance(target, ParameterSet):
        params = target
        graph = phase_graph
    else:
        raise TypeError("lint_model expects a MacroModel, Preset, or ParameterSet.")

    findings: list[LintFinding] = []

    # 1. Smoothness checks on key closures
    lam_grid = np.linspace(0.5, 14.0, 271)
    has_jump, ratio, x_at = _probe_continuity_1d(
        lambda lval: params.evaluate("ionomer.diffusivity", lval, 263.15, params),
        lam_grid,
    )
    if has_jump:
        findings.append(
            LintFinding(
                level="warning",
                key="ionomer.diffusivity",
                check="smoothness",
                message=(
                    f"Detected C0 discontinuity in ionomer.diffusivity near lambda={x_at:.3f} "
                    f"(jump ratio={ratio:.1f}). Use 'huo2019_smooth' for DAE integration."
                ),
                metric=ratio,
            )
        )

    t_grid = np.linspace(233.15, 343.15, 221)
    for key in ("thermo.p_sat_liquid", "thermo.p_sat_ice", "ionomer.lambda_sat"):
        has_jump, ratio, x_at = _probe_continuity_1d(
            lambda tval, k=key: params.evaluate(k, tval, params),
            t_grid,
        )
        if has_jump:
            findings.append(
                LintFinding(
                    level="warning",
                    key=key,
                    check="smoothness",
                    message=f"Detected C0 discontinuity in '{key}' near T={x_at:.2f} K.",
                    metric=ratio,
                )
            )

    aw_grid = np.linspace(0.05, 2.5, 197)
    has_jump, ratio, x_at = _probe_continuity_1d(
        lambda a: params.evaluate("ionomer.lambda_eq", a, 273.15, params),
        aw_grid,
    )
    if has_jump:
        findings.append(
            LintFinding(
                level="warning",
                key="ionomer.lambda_eq",
                check="smoothness",
                message=f"Detected C0 discontinuity in ionomer.lambda_eq near a_w={x_at:.3f}.",
                metric=ratio,
            )
        )

    # 2. Monotonicity check on capillary.pc_curve (both hydrophobic and hydrophilic)
    s_grid = np.linspace(0.01, 0.95, 95)
    sigma_test = float(params.evaluate("water.surface_tension", 263.15, params))
    for theta_deg in (110.0, 70.0):
        theta_rad = math.radians(theta_deg)
        pc_vals = np.asarray(
            [
                float(
                    params.evaluate(
                        "capillary.pc_curve",
                        float(sl),
                        0.0,
                        theta_rad,
                        0.4,
                        1.0e-13,
                        sigma_test,
                        params,
                    )
                )
                for sl in s_grid
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(pc_vals)):
            findings.append(
                LintFinding(
                    level="error",
                    key="capillary.pc_curve",
                    check="monotonicity",
                    message=f"Non-finite capillary pressure at theta={theta_deg} deg.",
                )
            )
        else:
            min_diff = float(np.min(np.diff(pc_vals)))
            if min_diff < -1e-9:
                findings.append(
                    LintFinding(
                        level="error",
                        key="capillary.pc_curve",
                        check="monotonicity",
                        message=(
                            f"Non-monotonic capillary.pc_curve at theta={theta_deg} deg "
                            f"(min delta p_c = {min_diff:.3e} Pa)."
                        ),
                        metric=min_diff,
                    )
                )

    # 3. Positivity checks on heat capacities, densities, viscosities, proton conductivity
    for cp_key in (
        "thermal.cp.liquid",
        "thermal.cp.ice",
        "thermal.cp.vapor",
        "thermal.cp.h2",
        "thermal.cp.o2",
        "thermal.cp.n2",
    ):
        cp_val = float(params.evaluate(cp_key))
        if not math.isfinite(cp_val) or cp_val <= 0.0:
            findings.append(
                LintFinding(
                    level="error",
                    key=cp_key,
                    check="positivity",
                    message=f"Heat capacity '{cp_key}' must be strictly positive, got {cp_val}.",
                    metric=cp_val,
                )
            )

    for prop_key, args in (
        ("water.density_liquid", (253.15, params)),
        ("water.density_ice", (253.15, params)),
        ("water.viscosity_liquid", (253.15, params)),
        ("gas.viscosity", (253.15, None, params)),
        ("ionomer.proton_conductivity", (2.0, 253.15, 0.2, params)),
    ):
        val = float(params.evaluate(prop_key, *args))
        if not math.isfinite(val) or val <= 0.0:
            findings.append(
                LintFinding(
                    level="error",
                    key=prop_key,
                    check="positivity",
                    message=f"Property '{prop_key}' must be strictly positive, got {val}.",
                    metric=val,
                )
            )

    # 4. Conservation checks
    try:
        resolve_product_water_weights(
            params["electrochem.product_water_weights"],
            state={"T": 263.15, "s_l": 0.1, "s_i": 0.1, "lam": 5.0},
            params=params,
        )
    except Exception as exc:
        findings.append(
            LintFinding(
                level="error",
                key="electrochem.product_water_weights",
                check="conservation",
                message=str(exc),
            )
        )

    if graph is not None:
        probe_state = {
            "k_nv": 1.0,
            "k_nl": 1.0,
            "k_nf_freeze": 1.0,
            "k_nf_melt": 1.0,
            "k_vl_cond": 100.0,
            "k_vl_evap": 100.0,
            "k_vi_desub": 100.0,
            "k_vi_sub": 100.0,
            "k_li_freeze": 10.0,
            "k_li_melt": 10.0,
            "T": 258.15,
            "eps": 0.3,
            "eps_gas": 0.2,
            "s_l": 0.1,
            "s_i": 0.2,
            "p_v": 250.0,
            "p_sat_l": 190.0,
            "p_sat_i": 165.0,
            "lam": 9.5,
            "lam_eq": 7.0,
            "lam_liq_eq": 14.0,
            "lam_sat": 8.0,
            "c_ion_site": 400.0,
            "freeze_gate": 1.0,
            "q_n": 3800.0,
            "q_f": 10.0,
            "q_v": 0.05,
            "q_l": 500.0,
            "q_i": 1000.0,
        }
        _, p_src = graph.evaluate("CL", probe_state, params)
        net = abs(sum(float(v) for v in p_src.values()))
        if net > 1e-10:
            findings.append(
                LintFinding(
                    level="error",
                    key="phase.graph",
                    check="conservation",
                    message=f"PhaseChangeGraph net water source is non-zero: {net:.3e}.",
                    metric=net,
                )
            )

    return LintReport(findings=tuple(findings))
