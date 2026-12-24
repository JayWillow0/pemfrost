"""Quickstart: four-form ParameterSet, ops-based custom diffusivity, registry, and lint_model."""

from __future__ import annotations

from typing import Any

import numpy as np

import pemfrost.physics  # noqa: F401  # register built-in physics correlations
from pemfrost.core import (
    ParameterSet,
    Tabulated1D,
    Tabulated2D,
    ops,
    register_correlation,
)
from pemfrost.diagnostics import lint_model
from pemfrost.presets import build_default_specs, load_preset


@register_correlation("gas.diffusivity.o2", "quickstart_chapman_enskog")
def o2_diffusivity_custom_ce(
    temperature_k: Any,
    pressure_pa: Any,
    params: Any = None,
) -> Any:
    """Custom O2 binary diffusivity [m^2/s] written with :mod:`pemfrost.core.ops`.

    Using ``pemfrost.core.ops`` keeps the same correlation compatible with both
    NumPy arrays and CasADi symbolic expressions.
    """
    d_ref = 2.652e-5
    t_ref = 353.15
    p_ref = 101325.0
    return d_ref * ops.power(temperature_k / t_ref, 1.75) * (p_ref / pressure_pa)


def main() -> None:
    t_eval_k = 263.15
    p_eval_pa = 101325.0

    base_params = ParameterSet(build_default_specs())

    # Form 1: scalar constant [m^2/s]
    params_const = base_params.with_overrides(
        {"gas.diffusivity.o2": 2.0e-5},
        sources={"gas.diffusivity.o2": "quickstart constant"},
    )
    d_const = float(params_const.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))

    # Form 2: named registered models (built-in and user-registered via @register_correlation)
    params_fuller = base_params.with_overrides({"gas.diffusivity.o2": "fuller"})
    d_power = float(base_params.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))
    d_fuller = float(params_fuller.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))

    params_registered = base_params.with_overrides(
        {"gas.diffusivity.o2": "quickstart_chapman_enskog"},
        sources={"gas.diffusivity.o2": "user registered Chapman-Enskog scaling"},
    )
    d_registered = float(params_registered.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))

    # Form 3: inline user callable expression built with pemfrost.core.ops
    def custom_inline_o2(temperature_k: Any, pressure_pa: Any, params: Any = None) -> Any:
        return 2.5e-5 * ops.power(temperature_k / 353.15, 1.6) * (101325.0 / pressure_pa)

    params_callable = base_params.with_overrides(
        {"gas.diffusivity.o2": custom_inline_o2},
        sources={"gas.diffusivity.o2": "inline ops callable"},
    )
    d_callable = float(params_callable.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))

    # Form 4: tabulated curves (Tabulated2D for D_O2(T, P) and Tabulated1D for lambda_sat(T))
    t_grid = np.linspace(243.15, 353.15, 6)
    p_grid = np.linspace(1.0e5, 3.0e5, 4)
    tt, pp = np.meshgrid(t_grid, p_grid, indexing="ij")
    d_surface = 2.652e-5 * np.power(tt / 353.15, 1.5) * (101325.0 / pp)
    d_tab2d = Tabulated2D(t_grid, p_grid, d_surface, interp="bicubic", name="d_o2_table")

    lam_t_grid = np.array([233.15, 253.15, 263.15, 273.15, 293.15])
    lam_vals = np.array([5.1, 6.4, 8.2, 14.0, 14.0])
    lam_tab1d = Tabulated1D(lam_t_grid, lam_vals, interp="pchip", name="lambda_sat_table")

    params_tab = base_params.with_overrides(
        {
            "gas.diffusivity.o2": d_tab2d,
            "ionomer.lambda_sat": lam_tab1d,
        },
        sources={
            "gas.diffusivity.o2": "bicubic Tabulated2D lookup",
            "ionomer.lambda_sat": "monotone PCHIP Tabulated1D lookup",
        },
    )
    d_tab = float(params_tab.evaluate("gas.diffusivity.o2", t_eval_k, p_eval_pa))
    lam_tab = float(params_tab.evaluate("ionomer.lambda_sat", t_eval_k))

    print("1. Four-form ParameterSet evaluation at T = 263.15 K, P = 101325 Pa:")
    print(f"   constant scalar             : {d_const:.6e} m^2/s")
    print(f"   named ('power_law')         : {d_power:.6e} m^2/s")
    print(f"   named ('fuller')            : {d_fuller:.6e} m^2/s")
    print(f"   @register_correlation       : {d_registered:.6e} m^2/s")
    print(f"   user callable (ops)         : {d_callable:.6e} m^2/s")
    print(f"   Tabulated2D (bicubic)       : {d_tab:.6e} m^2/s")
    print(f"   Tabulated1D lambda_sat(T)   : {lam_tab:.3f} [-]")

    # Pre-integration smoothness and conservation linting
    print("\n2. Pre-integration smoothness & conservation lint:")
    for label, target in (
        ("custom_registered", params_registered),
        ("huo2019", load_preset("huo2019")),
        ("huo2019_literal", load_preset("huo2019_literal")),
    ):
        report = lint_model(target)
        print(
            f"   {label:20s} -> ok={report.ok}, is_smooth={report.is_smooth}, "
            f"warnings={len(report.warnings)}, errors={len(report.errors)}"
        )


if __name__ == "__main__":
    main()
