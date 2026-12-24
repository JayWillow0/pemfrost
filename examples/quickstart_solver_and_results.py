"""Quickstart: load protocols, SolverOptions, EventSpec, results extraction, and budget audit."""

from __future__ import annotations

import numpy as np

from pemfrost.diagnostics import format_budget_table
from pemfrost.macro import (
    ConstantCurrent,
    EventSpec,
    PiecewiseProfile,
    SolverOptions,
    default_events,
    solve_macro,
)


def main() -> None:
    common_overrides = {
        "macro.t_init": 253.15,
        "macro.t_ambient": 253.15,
        "macro.lambda_init": 6.0,
    }
    solver_opts = SolverOptions(
        reltol=1.0e-8,
        abstol=1.0e-10,
        dt_initial_s=0.5,
        dt_max_s=1.0,
    )

    # Combine standard physical/domain-guard events with a custom non-terminal monitor
    events = [
        *default_events(voltage_cutoff_v=0.30, pore_blockage_sat=0.98),
        EventSpec(
            name="voltage_drop_watch",
            classification="physical",
            description="Non-terminal watch triggered if cell voltage drops below 0.65 V.",
            indicator=lambda d: float(d["voltage_v"] - 0.65),
            terminal=False,
        ),
    ]

    # 1. Galvanostatic ConstantCurrent protocol
    const_protocol = ConstantCurrent(current_density_a_per_m2=1000.0)
    res_const = solve_macro(
        "tajiri2007_supercooled",
        protocol=const_protocol,
        t_end_s=5.0,
        overrides=common_overrides,
        solver_options=solver_opts,
        events=events,
    )

    # 2. PiecewiseProfile current ramp (500 -> 1200 A/m^2 over 2 s, then hold)
    ramp_protocol = PiecewiseProfile(
        times_s=(0.0, 2.0, 5.0),
        values=(500.0, 1200.0, 1200.0),
        mode="current",
    )
    res_ramp = solve_macro(
        "tajiri2007_supercooled",
        protocol=ramp_protocol,
        t_end_s=5.0,
        overrides=common_overrides,
        solver_options=solver_opts,
        events=events,
    )

    for label, res in (("ConstantCurrent (1000 A/m^2)", res_const), ("PiecewiseProfile", res_ramp)):
        v = res.scalars["voltage_v"]
        t_field = res.fields["T_all"]
        s_i_field = res.fields["s_i_all"]
        term = res.termination
        print(f"=== {label} ===")
        print(f"  Protocol id : {res.manifest.model_protocol}")
        print(f"  Termination : {term.status} ({term.classification}) at t = {term.time_s:.2f} s")
        print(f"  Steps saved : {len(res.times_s)} (wall time {res.wall_time_s:.3f} s)")
        print(f"  Voltage     : {v[0]:.4f} V -> {v[-1]:.4f} V")
        print(f"  Max cell T  : {float(np.max(t_field[-1])):.2f} K")
        print(f"  Max ice sat : {float(np.max(s_i_field[-1])):.4f}")
        print(format_budget_table(res.budget))
        print()


if __name__ == "__main__":
    main()
