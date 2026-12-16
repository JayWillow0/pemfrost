"""Runnable example: 10^4-pore CL+MPL quasi-static invasion, freezing, O2, and Pt deactivation sweep."""

from __future__ import annotations

from pathlib import Path

from pemfrost.diagnostics import audit_network
from pemfrost.micro import (
    build_cl_mpl_composite,
    build_cl_standard,
    export_vtp,
    run_mode_a_sweep,
)


def main() -> None:
    print(
        "1. Generating 10,000-pore CL (10 um, 100 deg) + MPL (20 um, 150 deg) composite network..."
    )
    net = build_cl_mpl_composite(n_pores_cl=3500, n_pores_mpl=6500, seed=42)
    audit = audit_network(net)
    print(
        f"   Audit ok={audit.ok} | Np={audit.n_pores}, Nt={audit.n_throats}, "
        f"eps={audit.porosity:.3f}, <Z>={audit.mean_coordination:.2f}, "
        f"dry D_eff/D_mol={audit.dry_relative_diffusivity_z:.4f}"
    )

    print(
        "\n2. Running Mode A quasi-static invasion + 8.7% freezing expansion + Bosanquet O2 sweep..."
    )
    sweep = run_mode_a_sweep(
        net,
        sat_levels=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
        temperature_k=263.15,
        compute_in_plane=True,
    )
    print(
        f"   Wall time={sweep.wall_time_s:.2f}s | "
        f"MPL breakthrough p_c={sweep.invasion.mpl_breakthrough_pc_pa / 1e5:.2f} bar"
    )
    print(
        "   s_i_cl | D_z/D0  | perc_gas | trap_gas | Pt_act | Pt_site | Pt_plug | Pt_inacc | m_res"
    )
    for p in sweep.points:
        print(
            f"   {p.ice_saturation_cl:6.3f} | {p.relative_diffusivity_z:7.4f} | "
            f"{p.percolating_gas_fraction:8.4f} | {p.trapped_gas_fraction:8.4f} | "
            f"{p.active_pt_ratio:6.3f} | {p.pt_loss_site_coverage:7.3f} | "
            f"{p.pt_loss_plugged:7.3f} | {p.pt_loss_inaccessible:8.3f} | {p.freeze_mass_rel_residual:.1e}"
        )

    print(
        "\n3. Contact-angle sensitivity on single-layer CL (hydrophilic 75 deg vs hydrophobic 125 deg):"
    )
    for theta in (75.0, 100.0, 125.0):
        cl_net = build_cl_standard(
            n_pores=1500, contact_angle_deg=theta, contact_angle_std_deg=5.0, seed=7
        )
        sw = run_mode_a_sweep(cl_net, sat_levels=(0.0, 0.3, 0.6), compute_in_plane=False)
        p60 = sw.points[-1]
        print(
            f"   theta={theta:5.1f} deg | GDL bt p_c={sw.invasion.gdl_breakthrough_pc_pa / 1e5:+6.2f} bar | "
            f"at s_target=0.6: D_z/D0={p60.relative_diffusivity_z:.4f}, Pt_act={p60.active_pt_ratio:.3f}"
        )

    # Export 3D ParaView snapshot at s_target = 0.4 into git-ignored runs/
    out_vtp = Path("runs") / "micro_cl_mpl_s04.vtp"
    frz, tr = sweep.snapshots[0.4]
    export_vtp(net, out_vtp, freezing=frz, transport=tr)
    print(f"\n4. Exported 3D ParaView PolyData snapshot -> {out_vtp}")


if __name__ == "__main__":
    main()
