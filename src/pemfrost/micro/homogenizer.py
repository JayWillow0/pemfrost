"""Quasi-static invasion, freezing, O2 diffusivity, and Pt deactivation homogenizer."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pemfrost.core.manifest import RunManifest, array_sha256
from pemfrost.micro.capillary import (
    CapillaryEntryCallable,
    InvasionPercolationResult,
    run_invasion_percolation,
)
from pemfrost.micro.freezing import (
    R_MOL_O2_M,
    FreezingResult,
    IceGrowthCallable,
    freeze_with_expansion,
)
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import (
    ConductanceCallable,
    GasTransportResult,
    SiteDeactivationCallable,
    compute_effective_o2_diffusivity,
)
from pemfrost.physics.constants import P_ATM


@dataclass(frozen=True)
class ModeASweepPoint:
    """Homogenized properties at one ice/liquid saturation level."""

    target_liquid_sat: float
    ice_saturation_global: float
    ice_saturation_cl: float
    liquid_saturation_global: float
    d_o2_eff_z_m2_per_s: float
    d_o2_eff_x_m2_per_s: float
    relative_diffusivity_z: float
    relative_diffusivity_x: float
    tortuosity_z: float
    percolating_gas_fraction: float
    trapped_gas_fraction: float
    plugged_pore_fraction: float
    spans_through_plane: bool
    # Ye et al. (2019) 4-term Pt deactivation breakdown (sums identically to 1.0)
    active_pt_ratio: float
    pt_loss_site_coverage: float
    pt_loss_plugged: float
    pt_loss_inaccessible: float
    # Exact conservation metrics
    freeze_mass_rel_residual: float
    flux_conservation_rel_residual_z: float


@dataclass
class ModeASweepResult:
    """Complete Mode A quasi-static CL/MPL sweep output with manifest and snapshots."""

    network: PorousNetwork
    invasion: InvasionPercolationResult
    points: list[ModeASweepPoint]
    snapshots: dict[float, tuple[FreezingResult, GasTransportResult]]
    manifest: RunManifest
    wall_time_s: float
    temperature_k: float
    pressure_pa: float
    n_realizations: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_arrays(self) -> dict[str, np.ndarray]:
        """Return sweep curve columns as 1D NumPy arrays."""
        return {
            "target_liquid_sat": np.asarray(
                [p.target_liquid_sat for p in self.points], dtype=float
            ),
            "s_i_global": np.asarray([p.ice_saturation_global for p in self.points], dtype=float),
            "s_i_cl": np.asarray([p.ice_saturation_cl for p in self.points], dtype=float),
            "s_l_global": np.asarray(
                [p.liquid_saturation_global for p in self.points], dtype=float
            ),
            "d_o2_eff_z": np.asarray([p.d_o2_eff_z_m2_per_s for p in self.points], dtype=float),
            "d_o2_eff_x": np.asarray([p.d_o2_eff_x_m2_per_s for p in self.points], dtype=float),
            "rel_d_z": np.asarray([p.relative_diffusivity_z for p in self.points], dtype=float),
            "rel_d_x": np.asarray([p.relative_diffusivity_x for p in self.points], dtype=float),
            "tortuosity_z": np.asarray([p.tortuosity_z for p in self.points], dtype=float),
            "percolating_gas_fraction": np.asarray(
                [p.percolating_gas_fraction for p in self.points], dtype=float
            ),
            "trapped_gas_fraction": np.asarray(
                [p.trapped_gas_fraction for p in self.points], dtype=float
            ),
            "active_pt_ratio": np.asarray([p.active_pt_ratio for p in self.points], dtype=float),
            "pt_loss_site_coverage": np.asarray(
                [p.pt_loss_site_coverage for p in self.points], dtype=float
            ),
            "pt_loss_plugged": np.asarray([p.pt_loss_plugged for p in self.points], dtype=float),
            "pt_loss_inaccessible": np.asarray(
                [p.pt_loss_inaccessible for p in self.points], dtype=float
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize homogenized curves and manifest to JSON-compatible dictionary."""
        arrs = self.as_arrays()
        return {
            "model_protocol": self.manifest.model_protocol,
            "temperature_k": self.temperature_k,
            "pressure_pa": self.pressure_pa,
            "n_realizations": self.n_realizations,
            "mpl_breakthrough_pc_pa": self.invasion.mpl_breakthrough_pc_pa,
            "gdl_breakthrough_pc_pa": self.invasion.gdl_breakthrough_pc_pa,
            "curves": {
                k: [None if not np.isfinite(v) else float(v) for v in vals]
                for k, vals in arrs.items()
            },
            "manifest": self.manifest.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the quasi-static sweep result and manifest to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def run_mode_a_sweep(
    network: PorousNetwork,
    *,
    sat_levels: tuple[float, ...] | list[float] | np.ndarray = (
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ),
    temperature_k: float = 263.15,
    pressure_pa: float = 1.5 * P_ATM,
    inlet_label: str = "membrane",
    inlet_mode: str = "cl_nucleation",
    nucleation_fraction: float = 0.03,
    target_region: str | None = None,
    entry_model: str | CapillaryEntryCallable = "washburn",
    ice_growth_rule: str | IceGrowthCallable = "wall_film",
    conductance_model: str | ConductanceCallable = "bosanquet_restricted",
    tpb_model: str | SiteDeactivationCallable = "volume_saturation",
    tpb_kwargs: Mapping[str, Any] | None = None,
    use_gibbs_thomson: bool = False,
    apply_freezing: bool = True,
    r_mol_m: float = R_MOL_O2_M,
    compute_in_plane: bool = True,
    save_snapshots: bool = True,
    d_mol_o2_fn: Callable[[float, float], float] | None = None,
) -> ModeASweepResult:
    """Execute a complete Mode A quasi-static capillary invasion -> freezing -> O2 sweep.

    Workflow:
    1. Run capillary invasion percolation from ``inlet_label`` (default: ``membrane``).
    2. For each saturation level in ``sat_levels``, construct the invaded liquid
       distribution, apply exact mass-conserving 8.7% freezing expansion (if
       ``apply_freezing=True``), prune dead gas clusters, and compute directional
       Bosanquet O2 effective diffusivity + 3-mechanism Pt catalyst deactivation.
    """
    t0 = time.perf_counter()

    # Build invasion seed mask: sparse CL nucleation sites avoid sealing 100% of
    # the membrane face at s -> 0+, enabling realistic 3D ice percolation sweeps.
    inlet_mask: np.ndarray | None = None
    if inlet_mode == "cl_nucleation":
        cl_candidates = (
            np.flatnonzero(network.region_mask("CL"))
            if "CL" in network.region_names
            else np.arange(network.n_pores, dtype=np.int64)
        )
        rng_seed = np.random.default_rng(network.seed + 1009)
        n_seeds = max(1, int(round(nucleation_fraction * cl_candidates.size)))
        chosen = rng_seed.choice(
            cl_candidates, size=min(n_seeds, cl_candidates.size), replace=False
        )
        inlet_mask = np.zeros(network.n_pores, dtype=bool)
        inlet_mask[chosen] = True

    inv = run_invasion_percolation(
        network,
        temperature_k=temperature_k,
        inlet_label=inlet_label,
        inlet_mask=inlet_mask,
        entry_model=entry_model,
    )

    vol = network.pore_volume
    v_tot = network.total_pore_volume_m3
    cl_mask = (
        network.region_mask("CL")
        if "CL" in network.region_names
        else np.ones(network.n_pores, dtype=bool)
    )
    v_cl = float(np.sum(vol[cl_mask]))

    points: list[ModeASweepPoint] = []
    snapshots: dict[float, tuple[FreezingResult, GasTransportResult]] = {}

    for s_target in [float(v) for v in sat_levels]:
        s_l_inv = inv.saturation_field_at(s_target, region=target_region)
        if apply_freezing:
            frz = freeze_with_expansion(
                network,
                s_l_inv,
                temperature_k=temperature_k,
                use_gibbs_thomson=use_gibbs_thomson,
                throat_entry_pc_pa=inv.throat_entry_pc_pa,
            )
            s_i_p, s_l_p = frz.s_i_pore, frz.s_l_pore
            m_res = frz.mass_rel_residual
        else:
            s_i_p = np.zeros(network.n_pores, dtype=float)
            s_l_p = s_l_inv
            m_res = 0.0
            frz = FreezingResult(
                s_i_pore=s_i_p,
                s_l_pore=s_l_p,
                initial_mass_kg=0.0,
                final_pore_mass_kg=0.0,
                vented_mass_kg=0.0,
                mass_rel_residual=0.0,
                displaced_liquid_volume_m3=0.0,
                n_pores_expanded=0,
            )

        res_z = compute_effective_o2_diffusivity(
            network,
            s_i_p,
            s_l_p,
            direction="z",
            temperature_k=temperature_k,
            pressure_pa=pressure_pa,
            ice_growth_rule=ice_growth_rule,
            conductance_model=conductance_model,
            tpb_model=tpb_model,
            tpb_kwargs=tpb_kwargs,
            r_mol_m=r_mol_m,
            d_mol_o2_fn=d_mol_o2_fn,
        )
        if compute_in_plane:
            res_x = compute_effective_o2_diffusivity(
                network,
                s_i_p,
                s_l_p,
                direction="x",
                temperature_k=temperature_k,
                pressure_pa=pressure_pa,
                ice_growth_rule=ice_growth_rule,
                conductance_model=conductance_model,
                tpb_model=tpb_model,
                tpb_kwargs=tpb_kwargs,
                r_mol_m=r_mol_m,
                d_mol_o2_fn=d_mol_o2_fn,
            )
            d_x = res_x.d_eff_m2_per_s
            rel_x = res_x.relative_diffusivity
        else:
            d_x = float("nan")
            rel_x = float("nan")

        s_i_glob = float(np.sum(vol * s_i_p)) / v_tot
        s_l_glob = float(np.sum(vol * s_l_p)) / v_tot
        s_i_cl = float(np.sum(vol[cl_mask] * s_i_p[cl_mask])) / v_cl if v_cl > 0.0 else 0.0

        perc = res_z.percolation
        points.append(
            ModeASweepPoint(
                target_liquid_sat=s_target,
                ice_saturation_global=s_i_glob,
                ice_saturation_cl=s_i_cl,
                liquid_saturation_global=s_l_glob,
                d_o2_eff_z_m2_per_s=res_z.d_eff_m2_per_s,
                d_o2_eff_x_m2_per_s=d_x,
                relative_diffusivity_z=res_z.relative_diffusivity,
                relative_diffusivity_x=rel_x,
                tortuosity_z=res_z.tortuosity,
                percolating_gas_fraction=perc.percolating_gas_fraction,
                trapped_gas_fraction=perc.trapped_gas_fraction,
                plugged_pore_fraction=perc.plugged_pore_fraction,
                spans_through_plane=perc.spans_domain,
                active_pt_ratio=perc.active_pt_ratio,
                pt_loss_site_coverage=perc.pt_loss_site_coverage,
                pt_loss_plugged=perc.pt_loss_plugged,
                pt_loss_inaccessible=perc.pt_loss_inaccessible,
                freeze_mass_rel_residual=m_res,
                flux_conservation_rel_residual_z=res_z.flux_conservation_rel_residual,
            )
        )
        if save_snapshots:
            snapshots[s_target] = (frz, res_z)

    wall_s = time.perf_counter() - t0
    rel_d_arr = np.asarray([p.relative_diffusivity_z for p in points], dtype=float)
    pt_arr = np.asarray([p.active_pt_ratio for p in points], dtype=float)

    manifest = RunManifest.create(
        model_protocol="micro-mode-a-v1",
        resolved_parameters={
            "temperature_k": temperature_k,
            "pressure_pa": pressure_pa,
            "r_mol_m": r_mol_m,
            "use_gibbs_thomson": use_gibbs_thomson,
            "apply_freezing": apply_freezing,
            "domain_size_m": list(network.domain_size_m),
            "n_pores": network.n_pores,
            "n_throats": network.n_throats,
            "region_names": list(network.region_names),
        },
        closures={
            "capillary_entry": entry_model if isinstance(entry_model, str) else "custom_callable",
            "ice_growth_rule": ice_growth_rule
            if isinstance(ice_growth_rule, str)
            else "custom_callable",
            "throat_gas_conductance": conductance_model
            if isinstance(conductance_model, str)
            else "custom_callable",
            "tpb_deactivation": tpb_model if isinstance(tpb_model, str) else "custom_callable",
        },
        solver_options={"sat_levels": [float(v) for v in sat_levels], "inlet_label": inlet_label},
        config_hash=network.geometry_hash(),
        seed=network.seed,
        output_hashes={
            "rel_d_z": array_sha256(rel_d_arr),
            "active_pt_ratio": array_sha256(pt_arr),
        },
    )

    return ModeASweepResult(
        network=network,
        invasion=inv,
        points=points,
        snapshots=snapshots,
        manifest=manifest,
        wall_time_s=wall_s,
        temperature_k=temperature_k,
        pressure_pa=pressure_pa,
        n_realizations=1,
    )
