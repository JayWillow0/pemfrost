"""Pore-network geometry, T2 hierarchy, and percolation connectivity audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from pemfrost.diagnostics.linter import LintFinding
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import compute_effective_o2_diffusivity


@dataclass(frozen=True)
class NetworkAuditReport:
    """Structured audit report for a :class:`PorousNetwork`."""

    findings: tuple[LintFinding, ...]
    n_pores: int
    n_throats: int
    porosity: float
    mean_coordination: float
    max_t2_violation_m: float
    dry_spans_through_plane: bool
    dry_relative_diffusivity_z: float
    region_pore_counts: dict[str, int]

    @property
    def ok(self) -> bool:
        """Whether the network passed all audit checks with zero errors."""
        return not any(f.level == "error" for f in self.findings)


def audit_network(network: PorousNetwork) -> NetworkAuditReport:
    """Verify T2 radius hierarchy, finite SI geometry, boundary labels, and dry percolation."""
    findings: list[LintFinding] = []

    if network.n_pores == 0 or network.n_throats == 0:
        findings.append(
            LintFinding(
                "error", "micro.topology", "non_empty", "Network has zero pores or throats."
            )
        )

    # 1. Finite positive geometry checks
    for name, arr in (
        ("pore_radius", network.pore_radius),
        ("pore_volume", network.pore_volume),
        ("throat_radius", network.throat_radius),
        ("throat_length", network.throat_length),
    ):
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            findings.append(
                LintFinding(
                    "error",
                    f"micro.{name}",
                    "positivity",
                    f"Array '{name}' contains non-finite or non-positive values.",
                )
            )

    # 2. T2 radius constraint: r_throat <= min(r_p0, r_p1) everywhere
    p0 = network.throat_conns[:, 0]
    p1 = network.throat_conns[:, 1]
    if np.any(p0 == p1):
        findings.append(
            LintFinding(
                "error", "micro.throat_conns", "self_loop", "Network contains self-loop throats."
            )
        )
    if (
        np.any(p0 < 0)
        or np.any(p1 < 0)
        or np.any(p0 >= network.n_pores)
        or np.any(p1 >= network.n_pores)
    ):
        findings.append(
            LintFinding("error", "micro.throat_conns", "bounds", "Throat indices out of [0, Np).")
        )
        max_viol = float("inf")
    else:
        r_min_end = np.minimum(network.pore_radius[p0], network.pore_radius[p1])
        viol = network.throat_radius - r_min_end
        max_viol = float(np.max(viol)) if viol.size > 0 else 0.0
        if max_viol > 1e-15:
            findings.append(
                LintFinding(
                    "error",
                    "micro.t2_hierarchy",
                    "t2_constraint",
                    f"T2 constraint violated: max(r_throat - min(r_i, r_j)) = {max_viol:.3e} m > 0.",
                    metric=max_viol,
                )
            )

    # 3. Boundary label checks
    for face in ("membrane", "gdl"):
        mask = network.boundary_labels.get(face)
        if mask is None or not np.any(mask):
            findings.append(
                LintFinding(
                    "error",
                    f"micro.boundary.{face}",
                    "boundary",
                    f"Missing or empty '{face}' boundary.",
                )
            )

    # 4. Dry-state through-plane gas percolation check
    dry_res: Any = compute_effective_o2_diffusivity(network, direction="z")
    if not dry_res.percolation.spans_domain:
        findings.append(
            LintFinding(
                "error",
                "micro.percolation",
                "connectivity",
                "Dry pore network does not percolate from GDL face to membrane face.",
            )
        )

    deg = network.coordination_numbers()
    reg_counts = {name: int(np.sum(network.region_mask(name))) for name in network.region_names}

    return NetworkAuditReport(
        findings=tuple(findings),
        n_pores=network.n_pores,
        n_throats=network.n_throats,
        porosity=network.porosity,
        mean_coordination=float(np.mean(deg)) if deg.size > 0 else 0.0,
        max_t2_violation_m=max_viol,
        dry_spans_through_plane=bool(dry_res.percolation.spans_domain),
        dry_relative_diffusivity_z=float(dry_res.relative_diffusivity),
        region_pore_counts=reg_counts,
    )
