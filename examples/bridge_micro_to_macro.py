"""End-to-end one-way microscale-to-macroscale cold-start upscaling workflow.

Workflow:
1. Run multi-realization microscale CL+MPL homogenization via ``pemfrost.bridge``.
2. Persist the resulting ``EffectivePropertyTable`` to JSON and reload it.
3. Wrap the exported curves into smooth CasADi-compatible macroscale closures
   and validate them with ``pemfrost.diagnostics.lint_model``.
4. Run baseline vs micro-bridged 1D MEA cold-start DAE simulations and compare
   voltage, catalyst-layer ice accumulation, and conservation budgets.

Usage
-----
    .venv/bin/python examples/bridge_micro_to_macro.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pemfrost.bridge import (
    EffectivePropertyTable,
    homogenize_effective_properties,
    to_macro_closures,
)
from pemfrost.diagnostics import audit_conservation, lint_model
from pemfrost.macro import ConstantCurrent, SolverOptions, solve_macro
from pemfrost.micro import build_cl_mpl_composite
from pemfrost.presets import load_preset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-way microscale-to-macroscale effective-property upscaling example."
    )
    parser.add_argument(
        "--n-cl", type=int, default=400, help="CL pores per realization (default: 400)."
    )
    parser.add_argument(
        "--n-mpl", type=int, default=600, help="MPL pores per realization (default: 600)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="runs/bridge/cl_mpl_effective_props.json",
        help="Output JSON path for the exported EffectivePropertyTable.",
    )
    args = parser.parse_args()

    print("1. Homogenizing 2 stochastic CL+MPL pore-network realizations...")
    table = homogenize_effective_properties(
        lambda seed: build_cl_mpl_composite(
            n_pores_cl=args.n_cl,
            n_pores_mpl=args.n_mpl,
            seed=seed,
        ),
        seeds=(42, 43),
        temperature_k=263.15,
        saturation_basis="cl",
    )
    out_path = table.save(Path(args.out))
    print(
        f"   Saved EffectivePropertyTable ({table.n_realizations} realizations, "
        f"hash={table.content_hash()}) -> {out_path}"
    )

    reloaded = EffectivePropertyTable.load(out_path)
    bundle = to_macro_closures(reloaded, diffusivity_mode="relative_to_dry")

    base_preset = load_preset("standard")
    bridged_params = bundle.apply_to(base_preset.params)

    report = lint_model(bridged_params)
    print(
        f"2. Pre-integration lint: ok={report.ok}, "
        f"errors={len(report.errors)}, warnings={len(report.warnings)}"
    )

    protocol = ConstantCurrent(current_density_a_per_m2=1000.0)
    opts = SolverOptions(reltol=1e-9, abstol=1e-11)

    print("3. Running baseline vs micro-bridged 1D MEA cold-start DAE (-10 degC, 1000 A/m^2)...")
    res_base = solve_macro(
        "standard",
        t_end_s=25.0,
        overrides={"macro.lambda_init": 6.5},
        protocol=protocol,
        solver_options=opts,
    )
    res_bridge = solve_macro(
        "standard",
        t_end_s=25.0,
        overrides={"macro.lambda_init": 6.5, **bundle.closures},
        protocol=protocol,
        solver_options=opts,
    )

    audit_conservation(res_base, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6)
    audit_conservation(
        res_bridge, water_tol=1e-7, energy_tol=1e-7, charge_tol=1e-7, species_tol=1e-6
    )

    for label, res in (
        ("Baseline (standard)", res_base),
        ("Micro-bridged      ", res_bridge),
    ):
        bud = res.budget
        v_end = float(res.scalars["voltage_v"][-1])
        si_max = float(res.scalars["max_ccl_ice"][-1])
        print(
            f"   {label} | t_end={res.termination.time_s:5.1f}s ({res.termination.status}) "
            f"| V_end={v_end:.4f} V | max_ccl_ice={si_max:.3f} "
            f"| water_res={bud.water_rel_residual:.2e} | energy_res={bud.energy_rel_residual:.2e}"
        )


if __name__ == "__main__":
    main()
