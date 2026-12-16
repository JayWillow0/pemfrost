"""Named, versioned, immutable macroscale presets.

Separates direct-prediction literature presets from transparently documented
calibrated presets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pemfrost.physics  # noqa: F401  # ensure correlations are registered
from pemfrost.core.parameters import ParameterSet, ParameterValue
from pemfrost.core.registry import get_preset, list_presets, register_preset
from pemfrost.presets.schema import build_default_specs


@dataclass(frozen=True)
class Preset:
    """Immutable, versioned bundle of parameters and metadata."""

    name: str
    scope: str  # "macro" | "micro"
    model_protocol: str
    description: str
    calibration_status: str  # "direct_prediction" | "calibrated"
    params: ParameterSet
    calibrated_dofs: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    notes: dict[str, Any] = field(default_factory=dict)

    def with_overrides(
        self,
        overrides: dict[str, ParameterValue],
        sources: dict[str, str] | None = None,
    ) -> Preset:
        """Return a new :class:`Preset` with validated parameter overrides."""
        return Preset(
            name=f"{self.name}+overrides",
            scope=self.scope,
            model_protocol=self.model_protocol,
            description=self.description,
            calibration_status=self.calibration_status,
            params=self.params.with_overrides(overrides, sources=sources),
            calibrated_dofs=self.calibrated_dofs,
            references=self.references,
            notes=dict(self.notes),
        )


@register_preset("huo2019")
def preset_huo2019() -> Preset:
    """Direct-prediction baseline reproducing Huo, Jiao & Park (2019) *Applied Energy* 233-234:776-788.

    Uses the C2-regularized ionomer diffusivity across ``lambda = 2 +- 0.1``.
    For the literal discontinuous equation (Eq. 11), see ``huo2019_literal``.
    """
    specs = build_default_specs()
    base = ParameterSet(specs)
    params = base.with_overrides(
        {
            "macro.gas_transport": "isobaric_fick",
            "thermo.p_sat_liquid": "huo2019",
            "thermo.p_sat_ice": "huo2019",
            "ionomer.diffusivity": "huo2019_smooth",
            "electrochem.reversible_potential": "linear_huo",
            "electrochem.ecsa_availability": "power_law",
            "thermal.effective_conductivity": "dry_constant",
            "phase.nucleation_model": "smooth_gate",
        },
        sources={
            "macro.gas_transport": "Huo et al. 2019 (isobaric Fick)",
            "thermo.p_sat_liquid": "Huo et al. 2019",
            "thermo.p_sat_ice": "Huo et al. 2019",
            "ionomer.diffusivity": "Huo et al. 2019 (C2-regularized at lambda=2)",
            "electrochem.reversible_potential": "Huo et al. 2019",
            "electrochem.ecsa_availability": "Huo et al. 2019",
            "thermal.effective_conductivity": "Huo et al. 2019",
            "phase.nucleation_model": "Huo et al. 2019 (0.05 K smooth gate)",
        },
    )
    return Preset(
        name="huo2019",
        scope="macro",
        model_protocol="macro-v1",
        description=(
            "Direct-prediction baseline reproducing Huo, Jiao & Park (2019) "
            "with C2-regularized ionomer diffusivity at lambda = 2."
        ),
        calibration_status="direct_prediction",
        params=params,
        references=(
            "S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
            "K. Jiao, X. Li, Electrochimica Acta 54 (2009) 6876-6891",
        ),
    )


@register_preset("huo2019_literal")
def preset_huo2019_literal() -> Preset:
    """Literal Huo (2019) preset keeping the exact discontinuous Eq. 11 at ``lambda = 2``.

    Flagged by :func:`pemfrost.diagnostics.lint_model` for its C0 discontinuity;
    provided strictly for parity studies against legacy scripts.
    """
    base = preset_huo2019()
    return Preset(
        name="huo2019_literal",
        scope="macro",
        model_protocol="macro-v1-literal",
        description="Huo (2019) direct-prediction baseline with exact discontinuous Eq. 11 at lambda = 2.",
        calibration_status="direct_prediction",
        params=base.params.with_overrides(
            {"ionomer.diffusivity": "huo2019_literal"},
            sources={"ionomer.diffusivity": "Huo et al. 2019 Eq. 11 (literal discontinuous)"},
        ),
        references=base.references,
    )


@register_preset("huo2019_calibrated")
def preset_huo2019_calibrated() -> Preset:
    """Documented 3-DOF calibrated preset against Tajiri et al. (2007) Fig. 4.

    Explicitly tagged ``calibration_status='calibrated'``.
    Calibrated degrees of freedom:
    1. ``electrochem.cathode.a_j0_ref``
    2. ``electrochem.contact_resistance``
    3. ``electrochem.ecsa.beta_ice``
    """
    base = preset_huo2019()
    dofs = (
        "electrochem.cathode.a_j0_ref",
        "electrochem.contact_resistance",
        "electrochem.ecsa.beta_ice",
    )
    params = base.params.with_overrides(
        {
            "macro.gas_transport": "darcy_pressure",
            "electrochem.cathode.a_j0_ref": 4.5e3,
            "electrochem.contact_resistance": 1.8e-5,
            "electrochem.ecsa.beta_ice": 1.6,
        },
        sources={
            "macro.gas_transport": "Darcy gas pressure closure",
            "electrochem.cathode.a_j0_ref": "calibrated (Tajiri 2007 Fig. 4, 3-DOF)",
            "electrochem.contact_resistance": "calibrated (Tajiri 2007 Fig. 4, 3-DOF)",
            "electrochem.ecsa.beta_ice": "calibrated (Tajiri 2007 Fig. 4, 3-DOF)",
        },
    )
    return Preset(
        name="huo2019_calibrated",
        scope="macro",
        model_protocol="macro-v1-cal",
        description="3-DOF calibrated preset against Tajiri et al. (2007) Fig. 4 isothermal/cold-start data.",
        calibration_status="calibrated",
        params=params,
        calibrated_dofs=dofs,
        references=(
            "K. Tajiri, Y. Tabuchi, C.-Y. Wang, J. Electrochem. Soc. 154 (2007) B147-B152",
            "K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
            "S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
        ),
        notes={"calibration_target": "Tajiri (2007) Fig. 4 (-10 C, 0.1 A/cm^2)"},
    )


@register_preset("tajiri2007_supercooled")
def preset_tajiri2007_supercooled() -> Preset:
    """Mechanistic ablation preset with Darcy gas pressure, dual p_sat, Robin vapor BC, and supercooled trigger."""
    specs = build_default_specs()
    base = ParameterSet(specs)
    params = base.with_overrides(
        {
            "macro.gas_transport": "darcy_pressure",
            "thermo.p_sat_liquid": "murphy_koop_liquid",
            "thermo.p_sat_ice": "murphy_koop_ice",
            "phase.nucleation_model": "supercooling_trigger",
            "phase.nucleation.supercooling_threshold_k": 5.0,
            "macro.bc.anode.vapor": "robin_mass_transfer",
            "macro.bc.cathode.vapor": "robin_mass_transfer",
            "electrochem.reversible_potential": "kirchhoff_thermo",
            "electrochem.ecsa_availability": "percolation_cutoff",
            "thermal.effective_conductivity": "volume_mixture",
        },
        sources={
            "macro.gas_transport": "Darcy gas pressure venting",
            "thermo.p_sat_liquid": "Murphy & Koop 2005 Eq. 10",
            "thermo.p_sat_ice": "Murphy & Koop 2005 Eq. 7",
            "phase.nucleation_model": "Metastable supercooling trigger",
            "phase.nucleation.supercooling_threshold_k": "assumption",
            "macro.bc.anode.vapor": "Robin mass-transfer boundary",
            "macro.bc.cathode.vapor": "Robin mass-transfer boundary",
            "electrochem.reversible_potential": "Kirchhoff + Nernst thermodynamics",
            "electrochem.ecsa_availability": "Log-Hermite percolation cutoff",
            "thermal.effective_conductivity": "Volume-weighted ice-liquid mixture",
        },
    )
    return Preset(
        name="tajiri2007_supercooled",
        scope="macro",
        model_protocol="macro-v1-sc",
        description=(
            "Full mechanistic cold-start preset enabling Darcy gas pressure, "
            "decoupled Murphy-Koop liquid/ice p_sat, Robin vapor BCs, and supercooled trigger."
        ),
        calibration_status="direct_prediction",
        params=params,
        references=(
            "K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
            "D. M. Murphy, T. Koop, Q. J. R. Meteorol. Soc. 131 (2005) 1539-1565",
        ),
    )


def load_preset(name: str) -> Preset:
    """Instantiate a registered preset by name."""
    factory = get_preset(name)
    result: Preset = factory()
    return result


__all__ = [
    "Preset",
    "list_presets",
    "load_preset",
    "preset_huo2019",
    "preset_huo2019_calibrated",
    "preset_huo2019_literal",
    "preset_tajiri2007_supercooled",
]
