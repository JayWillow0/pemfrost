"""One-way microscale-to-macroscale homogenization and smooth closure construction.

Bridges :mod:`pemfrost.micro` pore-network simulation outputs (quasi-static
invasion/freezing sweeps or transient dynamic cold-start trajectories) into
C1/C2 monotone-preserving :class:`~pemfrost.core.tabulated.Tabulated1D`
closures directly accepted by :class:`~pemfrost.core.parameters.ParameterSet`
and :class:`~pemfrost.macro.model.MacroModel` (both NumPy and CasADi AD).

This module is the only layer permitted to connect microscale and macroscale
representations; coupling is strictly one-way (offline table export).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pemfrost.bridge.table import EffectivePropertyTable, pava_isotonic
from pemfrost.core import ops
from pemfrost.core.exceptions import ParameterError
from pemfrost.core.parameters import ParameterSet
from pemfrost.core.tabulated import Tabulated1D
from pemfrost.micro.capillary import (
    compute_liquid_relative_permeability,
    run_invasion_percolation,
)
from pemfrost.micro.dynamic import DynamicPNMResult
from pemfrost.micro.homogenizer import ModeASweepResult, run_mode_a_sweep
from pemfrost.micro.network import PorousNetwork
from pemfrost.physics.constants import P_ATM
from pemfrost.physics.transport import water_surface_tension_huo

DiffusivityBridgeMode = Literal["relative_to_dry", "absolute"]
SaturationBasis = Literal["cl", "global"]
LiquidRelPermMethod = Literal["pnm_poiseuille", "corey_analytic"]


def _resample_1d(x_src: np.ndarray, y_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Sort, deduplicate by averaging coincident x values, and linearly resample onto ``x_dst``."""
    order = np.argsort(x_src, kind="mergesort")
    xs = x_src[order]
    ys = y_src[order]

    # Merge coincident x coordinates (within 1e-12) so interpolation grid is strictly increasing
    ux: list[float] = []
    uy: list[float] = []
    i = 0
    n = xs.size
    while i < n:
        j = i + 1
        while j < n and abs(float(xs[j]) - float(xs[i])) <= 1e-12:
            j += 1
        ux.append(float(np.mean(xs[i:j])))
        uy.append(float(np.mean(ys[i:j])))
        i = j

    if len(ux) < 2:
        raise ParameterError(
            "Microscale sweep produced fewer than 2 distinct saturation points; cannot homogenize."
        )
    return np.asarray(np.interp(x_dst, np.asarray(ux), np.asarray(uy)), dtype=float)


def _extract_pc_and_krl(
    network: PorousNetwork,
    pc_sat_grid: np.ndarray,
    *,
    temperature_k: float,
    k_rl_method: LiquidRelPermMethod,
    k_rl_exponent: float,
    inv_result: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Extract monotone capillary drainage ``p_c(s)`` [Pa] and liquid relative permeability ``k_rl(s)``."""
    inv = (
        inv_result
        if inv_result is not None
        else run_invasion_percolation(network, temperature_k=temperature_k)
    )
    pc_vals = _resample_1d(inv.saturation_curve, inv.pc_curve_pa, pc_sat_grid)
    pc_mono = pava_isotonic(pc_vals, increasing=True)
    if k_rl_method == "pnm_poiseuille":
        krl_raw = compute_liquid_relative_permeability(
            network,
            inv,
            pc_sat_grid,
            temperature_k=temperature_k,
        )
        krl_mono = np.clip(pava_isotonic(krl_raw, increasing=True), 0.0, 1.0)
    elif k_rl_method == "corey_analytic":
        krl_mono = np.power(np.clip(pc_sat_grid, 0.0, 1.0), k_rl_exponent)
    else:
        raise ParameterError(f"Unsupported k_rl_method '{k_rl_method}'.")
    return pc_mono, krl_mono, inv.mpl_breakthrough_pc_pa


def homogenize_effective_properties(
    source: (
        ModeASweepResult
        | Sequence[ModeASweepResult]
        | DynamicPNMResult
        | Sequence[DynamicPNMResult]
        | Callable[[int], PorousNetwork]
    ),
    *,
    seeds: Sequence[int] = (42,),
    sat_levels: Sequence[float] = (0.0, 0.08, 0.16, 0.25, 0.35, 0.50, 0.65, 0.80, 0.92),
    n_grid: int = 25,
    n_pc_grid: int = 41,
    saturation_basis: SaturationBasis = "cl",
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    tpb_model: str = "volume_saturation",
    tpb_kwargs: Mapping[str, Any] | None = None,
    k_rl_method: LiquidRelPermMethod = "pnm_poiseuille",
    k_rl_exponent: float = 3.0,
    enforce_monotonicity: bool = True,
) -> EffectivePropertyTable:
    """Homogenize one or more microscale PNM runs into an :class:`EffectivePropertyTable`.

    Accepts:
    - a single :class:`~pemfrost.micro.homogenizer.ModeASweepResult` or sequence of realizations;
    - a single :class:`~pemfrost.micro.dynamic.DynamicPNMResult` or sequence of realizations;
    - a network factory ``network_factory(seed: int) -> PorousNetwork`` evaluated across ``seeds``.

    Note on REV homogenization scope
    --------------------------------
    Quasi-static Mode A sweeps on statistically homogeneous single-layer CL
    networks represent local constitutive laws suitable for per-cell macroscale
    evaluation. Full-thickness composite (CL+MPL) or transient Mode B
    trajectories reflect slab-integrated effective responses under spatially
    non-uniform ice profiles and are tagged ``rev_scope='full_slab_effective'``
    in ``table.metadata``.

    Parameters
    ----------
    source : ModeASweepResult | Sequence | DynamicPNMResult | Callable
        Microscale simulation output(s) or stochastic network generator.
    seeds : Sequence[int]
        Random seeds used when ``source`` is a callable network factory.
    sat_levels : Sequence[float]
        Target saturation levels used when running Mode A sweeps from a network factory.
    n_grid : int
        Number of uniform saturation knots in the exported diffusivity/ECSA table (default 25).
    n_pc_grid : int
        Number of saturation knots in the exported capillary pressure / ``k_rl`` table (default 41).
    saturation_basis : {'cl', 'global'}
        Whether to index curves by catalyst-layer ice saturation (default ``'cl'``) or
        global network ice saturation.
    k_rl_method : {'pnm_poiseuille', 'corey_analytic'}
        Method for computing ``k_rl(s_l)``:
        - ``'pnm_poiseuille'`` (default): solved directly from Hagen–Poiseuille
          liquid-cluster percolation across the pore network;
        - ``'corey_analytic'``: analytic Corey power-law ``s^k_rl_exponent``.
    k_rl_exponent : float
        Corey power-law exponent used only when ``k_rl_method='corey_analytic'`` (default 3.0).
    enforce_monotonicity : bool
        If ``True`` (default), applies exact L2 isotonic projection (PAVA) so
        diffusivity/ECSA are non-increasing and ``p_c``/``k_rl`` are non-decreasing.

    Returns
    -------
    EffectivePropertyTable
        Validated, JSON-serializable effective-property table with uncertainty statistics.
    """
    if n_grid < 2 or n_pc_grid < 2:
        raise ParameterError("n_grid and n_pc_grid must be >= 2.")
    if k_rl_method not in ("pnm_poiseuille", "corey_analytic"):
        raise ParameterError(f"Unsupported k_rl_method '{k_rl_method}'.")
    if k_rl_exponent <= 0.0:
        raise ParameterError(f"k_rl_exponent must be positive, got {k_rl_exponent}.")

    # Normalize input into a list of ModeASweepResult or DynamicPNMResult
    mode_a_runs: list[ModeASweepResult] = []
    mode_b_runs: list[DynamicPNMResult] = []

    if callable(source):
        seed_list = [int(s) for s in seeds]
        if not seed_list:
            raise ParameterError("seeds must contain at least one integer seed.")
        for sd in seed_list:
            net = source(sd)
            sweep = run_mode_a_sweep(
                net,
                sat_levels=sat_levels,
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
                tpb_model=tpb_model,
                tpb_kwargs=tpb_kwargs,
                compute_in_plane=False,
                save_snapshots=False,
            )
            mode_a_runs.append(sweep)
    elif isinstance(source, ModeASweepResult):
        mode_a_runs = [source]
    elif isinstance(source, DynamicPNMResult):
        mode_b_runs = [source]
    elif isinstance(source, Sequence) and len(source) > 0:
        if all(isinstance(r, ModeASweepResult) for r in source):
            mode_a_runs = list(source)  # type: ignore[arg-type]
        elif all(isinstance(r, DynamicPNMResult) for r in source):
            mode_b_runs = list(source)  # type: ignore[arg-type]
        else:
            raise ParameterError(
                "All elements of a realization sequence must have the same result type "
                "(either ModeASweepResult or DynamicPNMResult)."
            )
    else:
        raise ParameterError(
            "source must be a ModeASweepResult, DynamicPNMResult, non-empty sequence, or network factory."
        )

    pc_sat_grid = np.linspace(0.0, 1.0, n_pc_grid, dtype=float)
    d_abs_samples: list[np.ndarray] = []
    d_rel_samples: list[np.ndarray] = []
    ecsa_samples: list[np.ndarray] = []
    perc_samples: list[np.ndarray] = []
    pc_samples: list[np.ndarray] = []
    krl_samples: list[np.ndarray] = []
    bt_values: list[float] = []
    porosities: list[float] = []
    used_seeds: list[int] = []
    geom_hashes: list[str] = []
    n_regions_set: set[int] = set()

    if mode_a_runs:
        source_mode: Literal["mode_a", "mode_b"] = "mode_a"
        first_manifest = mode_a_runs[0].manifest
        ref_t = float(first_manifest.resolved_parameters.get("temperature_k", temperature_k))
        ref_p = float(first_manifest.resolved_parameters.get("pressure_pa", pressure_pa))
        closures = dict(first_manifest.closures)

        # Determine common saturation upper bound across realizations
        sat_key = "s_i_cl" if saturation_basis == "cl" else "s_i_global"
        s_max_list = [float(np.max(r.as_arrays()[sat_key])) for r in mode_a_runs]
        s_upper = min(1.0, max(min(s_max_list), 1e-4))
        s_grid = np.linspace(0.0, s_upper, n_grid, dtype=float)

        for r in mode_a_runs:
            arr = r.as_arrays()
            s_raw = arr[sat_key]
            d_abs = arr["rel_d_z"]  # D_eff,z / D_mol
            d0 = max(float(d_abs[0]), 1e-30)
            d_rel = np.clip(d_abs / d0, 0.0, 1.0)
            ecsa = np.clip(arr["active_pt_ratio"], 0.0, 1.0)
            perc = np.clip(arr["percolating_gas_fraction"], 0.0, 1.0)

            d_abs_samples.append(_resample_1d(s_raw, d_abs, s_grid))
            d_rel_samples.append(_resample_1d(s_raw, d_rel, s_grid))
            ecsa_samples.append(_resample_1d(s_raw, ecsa, s_grid))
            perc_samples.append(_resample_1d(s_raw, perc, s_grid))

            pc_c, krl_c, bt = _extract_pc_and_krl(
                r.network,
                pc_sat_grid,
                temperature_k=ref_t,
                k_rl_method=k_rl_method,
                k_rl_exponent=k_rl_exponent,
                inv_result=r.invasion,
            )
            pc_samples.append(pc_c)
            krl_samples.append(krl_c)
            n_regions_set.add(len(r.network.region_names))
            if bt is not None:
                bt_values.append(float(bt))
            porosities.append(r.network.porosity)
            used_seeds.append(r.network.seed)
            geom_hashes.append(r.network.geometry_hash())
    else:
        source_mode = "mode_b"
        first_dyn = mode_b_runs[0]
        ref_t = float(first_dyn.scalars["temperature_k"][0])
        ref_p = float(first_dyn.config.pressure_pa)
        closures = dict(first_dyn.manifest.closures)

        sat_key = "ice_saturation_cl" if saturation_basis == "cl" else "ice_saturation_global"
        s_max_list = [float(np.max(r.scalars[sat_key])) for r in mode_b_runs]
        s_upper = min(1.0, max(min(s_max_list), 1e-4))
        s_grid = np.linspace(0.0, s_upper, n_grid, dtype=float)

        for r in mode_b_runs:
            sc = r.scalars
            s_raw = sc[sat_key]
            d_abs = sc["relative_diffusivity_z"]
            d0 = max(float(d_abs[0]), 1e-30)
            d_rel = np.clip(d_abs / d0, 0.0, 1.0)
            ecsa = np.clip(sc["active_pt_ratio"], 0.0, 1.0)
            perc = np.clip(sc["percolating_gas_fraction"], 0.0, 1.0)

            d_abs_samples.append(_resample_1d(s_raw, d_abs, s_grid))
            d_rel_samples.append(_resample_1d(s_raw, d_rel, s_grid))
            ecsa_samples.append(_resample_1d(s_raw, ecsa, s_grid))
            perc_samples.append(_resample_1d(s_raw, perc, s_grid))

            pc_c, krl_c, bt = _extract_pc_and_krl(
                r.network,
                pc_sat_grid,
                temperature_k=ref_t,
                k_rl_method=k_rl_method,
                k_rl_exponent=k_rl_exponent,
            )
            pc_samples.append(pc_c)
            krl_samples.append(krl_c)
            n_regions_set.add(len(r.network.region_names))
            if bt is not None:
                bt_values.append(float(bt))
            porosities.append(r.network.porosity)
            used_seeds.append(r.network.seed)
            geom_hashes.append(r.network.geometry_hash())

    d_abs_mat = np.vstack(d_abs_samples)
    d_rel_mat = np.vstack(d_rel_samples)
    ecsa_mat = np.vstack(ecsa_samples)
    perc_mat = np.vstack(perc_samples)
    pc_mat = np.vstack(pc_samples)
    krl_mat = np.vstack(krl_samples)

    d_abs_mean = np.mean(d_abs_mat, axis=0)
    d_abs_std = np.std(d_abs_mat, axis=0, ddof=1) if d_abs_mat.shape[0] > 1 else np.zeros(n_grid)
    d_rel_mean = np.mean(d_rel_mat, axis=0)
    ecsa_mean = np.mean(ecsa_mat, axis=0)
    ecsa_std = np.std(ecsa_mat, axis=0, ddof=1) if ecsa_mat.shape[0] > 1 else np.zeros(n_grid)
    perc_mean = np.mean(perc_mat, axis=0)
    pc_mean = np.mean(pc_mat, axis=0)
    pc_std = np.std(pc_mat, axis=0, ddof=1) if pc_mat.shape[0] > 1 else np.zeros(n_pc_grid)
    k_rl_mean = np.mean(krl_mat, axis=0)

    max_monotone_adj = 0.0
    if enforce_monotonicity:
        d_abs_proj = np.clip(pava_isotonic(d_abs_mean, increasing=False), 0.0, None)
        d_rel_proj = np.clip(pava_isotonic(d_rel_mean, increasing=False), 0.0, 1.0)
        ecsa_proj = np.clip(pava_isotonic(ecsa_mean, increasing=False), 0.0, 1.0)
        perc_proj = np.clip(pava_isotonic(perc_mean, increasing=False), 0.0, 1.0)
        pc_proj = pava_isotonic(pc_mean, increasing=True)
        k_rl_proj = np.clip(pava_isotonic(k_rl_mean, increasing=True), 0.0, 1.0)

        max_monotone_adj = max(
            float(np.max(np.abs(d_rel_proj - d_rel_mean))),
            float(np.max(np.abs(ecsa_proj - ecsa_mean))),
        )
        d_abs_mean, d_rel_mean, ecsa_mean, perc_mean, pc_mean, k_rl_mean = (
            d_abs_proj,
            d_rel_proj,
            ecsa_proj,
            perc_proj,
            pc_proj,
            k_rl_proj,
        )

    sigma_ref = float(water_surface_tension_huo(ref_t))
    bt_mean = float(np.mean(bt_values)) if bt_values else None
    rev_scope = (
        "homogeneous_single_layer"
        if (source_mode == "mode_a" and n_regions_set == {1})
        else "full_slab_effective"
    )

    return EffectivePropertyTable(
        s_grid=s_grid,
        d_eff_factor_mean=d_abs_mean,
        d_eff_factor_std=d_abs_std,
        rel_d_eff_mean=d_rel_mean,
        ecsa_factor_mean=ecsa_mean,
        ecsa_factor_std=ecsa_std,
        percolating_gas_mean=perc_mean,
        pc_sat_grid=pc_sat_grid,
        pc_pa_mean=pc_mean,
        pc_pa_std=pc_std,
        k_rl_mean=k_rl_mean,
        reference_porosity=float(np.mean(porosities)),
        temperature_k=ref_t,
        pressure_pa=ref_p,
        surface_tension_n_per_m=sigma_ref,
        source_mode=source_mode,
        n_realizations=d_abs_mat.shape[0],
        seeds=tuple(used_seeds),
        geometry_hashes=tuple(geom_hashes),
        mpl_breakthrough_pc_pa=bt_mean,
        closures=closures,
        metadata={
            "saturation_basis": saturation_basis,
            "k_rl_method": k_rl_method,
            "k_rl_exponent": k_rl_exponent if k_rl_method == "corey_analytic" else None,
            "rev_scope": rev_scope,
            "enforce_monotonicity": enforce_monotonicity,
            "max_monotone_adjustment": max_monotone_adj,
        },
    )


@dataclass(frozen=True)
class MacroClosureBundle:
    """Bundle of smooth, CasADi-compatible macroscale closures exported from microscale data."""

    table: EffectivePropertyTable
    closures: dict[str, Callable[..., Any]]
    tabulated: dict[str, Tabulated1D]
    diffusivity_mode: DiffusivityBridgeMode

    def apply_to(self, params: ParameterSet) -> ParameterSet:
        """Return a new :class:`ParameterSet` with all bridged closures installed."""
        return params.with_overrides(self.closures)


def to_macro_closures(
    table: EffectivePropertyTable,
    *,
    diffusivity_mode: DiffusivityBridgeMode = "relative_to_dry",
    min_diffusivity_factor: float = 1.0e-5,
    min_ecsa_factor: float = 1.0e-4,
    include_capillary: bool | Literal["auto"] = "auto",
    pc_scale_by_sigma: bool = True,
    ecsa_liquid_weight: float = 0.0,
) -> MacroClosureBundle:
    """Wrap an :class:`EffectivePropertyTable` into smooth macroscale closures.

    Produces monotonicity-preserving :class:`~pemfrost.core.tabulated.Tabulated1D`
    (PCHIP cubic Hermite) surrogates compatible with both NumPy and CasADi AD
    for the macroscale extension points:
    - ``gas.effective_diffusivity_factor``
    - ``electrochem.ecsa_availability``
    - ``capillary.pc_curve`` (when capillary export is enabled)
    - ``capillary.k_rl`` (when capillary export is enabled)

    Parameters
    ----------
    table : EffectivePropertyTable
        Homogenized microscale property table.
    diffusivity_mode : {'relative_to_dry', 'absolute'}
        - ``'relative_to_dry'`` (default): returns ``eps**1.5 * f_micro(s_l + s_i)``
          where ``f_micro(s) = D_eff(s) / D_eff(0)``. Preserves macro layer porosity
          scaling across GDL/MPL/CL and avoids double-counting Bosanquet Knudsen terms.
        - ``'absolute'``: returns ``D_eff(s_l + s_i) / D_mol`` directly from the table.
    min_diffusivity_factor : float
        Strict positive diffusivity floor keeping the macro gas Jacobian non-singular.
    min_ecsa_factor : float
        Strict positive ECSA floor preventing zero-slope numerical stalls in BV kinetics.
    include_capillary : bool or 'auto'
        Controls export of ``capillary.pc_curve`` and ``capillary.k_rl``.
        - ``'auto'`` (default): exports capillary closures for homogeneous single-layer
          tables (``rev_scope != 'full_slab_effective'``), and omits them for multi-layer
          composite or transient slab tables (``rev_scope == 'full_slab_effective'``) to
          avoid applying slab-integrated breakthrough curves as local per-cell closures
          across distinct macro layers.
        - ``True``: always exports capillary closures (emits a ``UserWarning`` when
          ``rev_scope == 'full_slab_effective'``).
        - ``False``: exports only gas diffusivity and ECSA closures.
    pc_scale_by_sigma : bool
        If ``True`` (default), scales tabulated ``p_c(s)`` linearly with ``sigma(T) / sigma_ref``.
    ecsa_liquid_weight : float
        Weight ``w_l >= 0`` applied to liquid saturation when indexing the ECSA curve
        via ``s_i + w_l * s_l`` (default ``0.0``: ice saturation only).

    Returns
    -------
    MacroClosureBundle
        Container with ``.closures`` dict and ``.apply_to(params)`` helper.
    """
    if diffusivity_mode not in ("relative_to_dry", "absolute"):
        raise ParameterError(f"Unsupported diffusivity_mode '{diffusivity_mode}'.")
    if min_diffusivity_factor <= 0.0 or min_ecsa_factor <= 0.0:
        raise ParameterError(
            "min_diffusivity_factor and min_ecsa_factor must be strictly positive."
        )
    if ecsa_liquid_weight < 0.0:
        raise ParameterError("ecsa_liquid_weight must be non-negative.")

    rev_scope = str(table.metadata.get("rev_scope", ""))
    if include_capillary == "auto":
        export_capillary = rev_scope != "full_slab_effective"
    elif isinstance(include_capillary, bool):
        export_capillary = include_capillary
        if export_capillary and rev_scope == "full_slab_effective":
            warnings.warn(
                "Exporting capillary.pc_curve and capillary.k_rl from a 'full_slab_effective' "
                "composite/transient table applies slab-integrated breakthrough curves as local "
                "per-cell constitutive laws across all macro layers, which can double-count "
                "hydrophobic MPL barriers or flatten layer contact-angle jumps. Prefer single-layer "
                "REV homogenization for capillary closures or pass include_capillary=False.",
                UserWarning,
                stacklevel=2,
            )
    else:
        raise ParameterError(
            f"include_capillary must be bool or 'auto', got {include_capillary!r}."
        )

    # Ensure curves passed to PCHIP are strictly monotone and strictly bounded above floors
    y_d_raw = (
        table.rel_d_eff_mean if diffusivity_mode == "relative_to_dry" else table.d_eff_factor_mean
    )
    y_d = np.maximum(pava_isotonic(y_d_raw, increasing=False), min_diffusivity_factor)
    y_ecsa = np.clip(pava_isotonic(table.ecsa_factor_mean, increasing=False), min_ecsa_factor, 1.0)
    y_pc = pava_isotonic(table.pc_pa_mean, increasing=True)
    y_krl = np.clip(pava_isotonic(table.k_rl_mean, increasing=True), 0.0, 1.0)

    tab_d = Tabulated1D(
        x=table.s_grid.copy(),
        y=y_d,
        interp="pchip",
        extrapolate="clamp",
        name="bridge_gas_diffusivity",
    )
    tab_ecsa = Tabulated1D(
        x=table.s_grid.copy(),
        y=y_ecsa,
        interp="pchip",
        extrapolate="clamp",
        name="bridge_ecsa_availability",
    )
    tab_pc = Tabulated1D(
        x=table.pc_sat_grid.copy(),
        y=y_pc,
        interp="pchip",
        extrapolate="clamp",
        name="bridge_capillary_pc",
    )
    tab_krl = Tabulated1D(
        x=table.pc_sat_grid.copy(),
        y=y_krl,
        interp="pchip",
        extrapolate="clamp",
        name="bridge_capillary_k_rl",
    )

    sigma_ref = float(table.surface_tension_n_per_m)

    def _gas_diffusivity_factor(
        eps: Any,
        s_l: Any,
        s_i: Any,
        r_pore_m: Any = None,
        params: Any = None,
    ) -> Any:
        s_tot = ops.clip(ops.maximum(s_l, 0.0) + ops.maximum(s_i, 0.0), 0.0, 1.0)
        f_micro = ops.maximum(tab_d(s_tot), min_diffusivity_factor)
        if diffusivity_mode == "relative_to_dry":
            return ops.power(ops.smooth_pos(eps, 1.0e-6), 1.5) * f_micro
        return f_micro

    def _ecsa_availability(
        s_i: Any,
        s_l: Any = 0.0,
        params: Any = None,
    ) -> Any:
        s_arg = ops.maximum(s_i, 0.0)
        if ecsa_liquid_weight > 0.0:
            s_arg = s_arg + ecsa_liquid_weight * ops.maximum(s_l, 0.0)
        s_clamped = ops.clip(s_arg, 0.0, 1.0)
        return ops.clip(tab_ecsa(s_clamped), min_ecsa_factor, 1.0)

    def _capillary_pc_curve(
        s_l: Any,
        s_i: Any,
        theta_rad: Any,
        eps: Any,
        k_perm_m2: Any,
        sigma_n_per_m: Any,
        params: Any = None,
    ) -> Any:
        # Normalized effective liquid saturation inside ice-free pore space
        free_void = ops.smooth_pos(1.0 - ops.clip(s_i, 0.0, 0.999), 1.0e-3)
        s_eff = ops.clip(ops.maximum(s_l, 0.0) / free_void, 0.0, 1.0)
        pc_val = tab_pc(s_eff)
        if pc_scale_by_sigma:
            return pc_val * (sigma_n_per_m / sigma_ref)
        return pc_val

    def _capillary_k_rl(
        s_l: Any,
        s_i: Any,
        params: Any = None,
    ) -> Any:
        free_void = ops.smooth_pos(1.0 - ops.clip(s_i, 0.0, 0.999), 1.0e-3)
        s_eff = ops.clip(ops.maximum(s_l, 0.0) / free_void, 0.0, 1.0)
        return ops.clip(tab_krl(s_eff), 0.0, 1.0)

    closures: dict[str, Callable[..., Any]] = {
        "gas.effective_diffusivity_factor": _gas_diffusivity_factor,
        "electrochem.ecsa_availability": _ecsa_availability,
    }
    tab_map: dict[str, Tabulated1D] = {
        "gas.effective_diffusivity_factor": tab_d,
        "electrochem.ecsa_availability": tab_ecsa,
    }
    if export_capillary:
        closures["capillary.pc_curve"] = _capillary_pc_curve
        closures["capillary.k_rl"] = _capillary_k_rl
        tab_map["capillary.pc_curve"] = tab_pc
        tab_map["capillary.k_rl"] = tab_krl

    table_hash = table.content_hash()
    cap_mode = str(include_capillary)
    _gas_diffusivity_factor._pemfrost_closure_metadata = {  # type: ignore[attr-defined]
        "source": "pemfrost.bridge.to_macro_closures",
        "closure_key": "gas.effective_diffusivity_factor",
        "diffusivity_mode": diffusivity_mode,
        "min_diffusivity_factor": float(min_diffusivity_factor),
        "include_capillary": cap_mode,
        "capillary_exported": bool(export_capillary),
        "table_content_hash": table_hash,
    }
    _ecsa_availability._pemfrost_closure_metadata = {  # type: ignore[attr-defined]
        "source": "pemfrost.bridge.to_macro_closures",
        "closure_key": "electrochem.ecsa_availability",
        "min_ecsa_factor": float(min_ecsa_factor),
        "ecsa_liquid_weight": float(ecsa_liquid_weight),
        "include_capillary": cap_mode,
        "capillary_exported": bool(export_capillary),
        "table_content_hash": table_hash,
    }
    if export_capillary:
        _capillary_pc_curve._pemfrost_closure_metadata = {  # type: ignore[attr-defined]
            "source": "pemfrost.bridge.to_macro_closures",
            "closure_key": "capillary.pc_curve",
            "pc_scale_by_sigma": bool(pc_scale_by_sigma),
            "sigma_ref_n_per_m": sigma_ref,
            "include_capillary": cap_mode,
            "capillary_exported": True,
            "table_content_hash": table_hash,
        }
        _capillary_k_rl._pemfrost_closure_metadata = {  # type: ignore[attr-defined]
            "source": "pemfrost.bridge.to_macro_closures",
            "closure_key": "capillary.k_rl",
            "include_capillary": cap_mode,
            "capillary_exported": True,
            "table_content_hash": table_hash,
        }

    return MacroClosureBundle(
        table=table,
        closures=closures,
        tabulated=tab_map,
        diffusivity_mode=diffusivity_mode,
    )


def apply_bridge_to_params(
    params: ParameterSet,
    table: EffectivePropertyTable,
    **kwargs: Any,
) -> ParameterSet:
    """Convenience helper applying microscale-bridged closures onto a :class:`ParameterSet`."""
    return to_macro_closures(table, **kwargs).apply_to(params)
