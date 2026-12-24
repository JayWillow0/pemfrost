"""Named, versioned, immutable macroscale presets.

Separates direct-prediction literature presets (``huo2019``), general
engineering baselines (``standard``), mechanistic ablation presets
(``tajiri2007_supercooled``), and transparently documented calibrated presets
(``standard_calibrated``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pemfrost.physics  # noqa: F401  # ensure correlations are registered
from pemfrost.core.parameters import ParameterSet, ParameterValue
from pemfrost.core.registry import get_preset, list_presets, register_preset
from pemfrost.physics.constants import P_ATM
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
    default_stack_kind: str = "default"  # "default" | "huo2019"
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
            default_stack_kind=self.default_stack_kind,
            calibrated_dofs=self.calibrated_dofs,
            references=self.references,
            notes=dict(self.notes),
        )


@register_preset("standard")
def preset_standard() -> Preset:
    """General 1D cold-start baseline (Jiao & Li 2009 / Motupally 2000 lineage).

    Uses ``LayerStack.default_mea()`` (1.5 atm, -10 C, ``lambda_init = 3.0``,
    ``omega_ion = 0.23``), C2-regularized 2-branch Motupally ionomer
    diffusivity, and isobaric Fick gas transport. For strict reproduction of
    Huo, Jiao & Park (2019) Tables 1–3 & Eq. (6)/(11), use ``huo2019``.
    """
    specs = build_default_specs()
    base = ParameterSet(specs)
    params = base.with_overrides(
        {
            "macro.gas_transport": "isobaric_fick",
            "thermo.p_sat_liquid": "huo2019",
            "thermo.p_sat_ice": "huo2019",
            "ionomer.diffusivity": "motupally_smooth",
            "electrochem.reversible_potential": "linear_huo",
            "electrochem.ecsa_availability": "power_law",
            "thermal.effective_conductivity": "dry_constant",
            "phase.nucleation_model": "smooth_gate",
        },
        sources={
            "macro.gas_transport": "Jiao & Li 2009 (isobaric Fick)",
            "thermo.p_sat_liquid": "Springer 1991 / Jiao & Li 2009",
            "thermo.p_sat_ice": "Springer 1991 / Jiao & Li 2009",
            "ionomer.diffusivity": "Motupally 2000 / Jiao & Li 2009 (C2-regularized at lambda=2)",
            "electrochem.reversible_potential": "Jiao & Li 2009",
            "electrochem.ecsa_availability": "Jiao & Li 2009 (ice-only power law)",
            "thermal.effective_conductivity": "Jiao & Li 2009 (dry constant)",
            "phase.nucleation_model": "assumption (0.05 K smooth equilibrium gate)",
        },
    )
    return Preset(
        name="standard",
        scope="macro",
        model_protocol="macro-v1",
        description=(
            "General 1D cold-start baseline (Jiao & Li 2009 / Motupally 2000 lineage) "
            "with C2-regularized ionomer diffusivity at lambda = 2."
        ),
        calibration_status="direct_prediction",
        params=params,
        default_stack_kind="default",
        references=(
            "K. Jiao, X. Li, Electrochimica Acta 54 (2009) 6876-6891",
            "S. Motupally, A. J. Becker, J. W. Weidner, J. Electrochem. Soc. 147 (2000) 3171-3177",
        ),
    )


@register_preset("standard_literal")
def preset_standard_literal() -> Preset:
    """Standard baseline retaining the literal discontinuous 2-branch Motupally jump at ``lambda = 2``.

    Flagged by :func:`pemfrost.diagnostics.lint_model` for its C0 discontinuity;
    provided for parity comparisons against legacy discontinuous implementations.
    """
    base = preset_standard()
    return Preset(
        name="standard_literal",
        scope="macro",
        model_protocol="macro-v1-literal",
        description="Standard baseline with literal discontinuous 2-branch ionomer diffusivity at lambda = 2.",
        calibration_status="direct_prediction",
        params=base.params.with_overrides(
            {"ionomer.diffusivity": "motupally_literal"},
            sources={
                "ionomer.diffusivity": "Motupally 2000 / Jiao & Li 2009 (literal discontinuous)"
            },
        ),
        default_stack_kind="default",
        references=base.references,
    )


@register_preset("standard_calibrated")
@register_preset("huo2019_calibrated")
def preset_standard_calibrated() -> Preset:
    """Documented 3-DOF calibrated preset against Tajiri et al. (2007) Fig. 4.

    Explicitly tagged ``calibration_status='calibrated'``.
    Calibrated degrees of freedom:
    1. ``electrochem.cathode.a_j0_ref``
    2. ``electrochem.contact_resistance``
    3. ``electrochem.ecsa.beta_ice``
    """
    base = preset_standard()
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
        name="standard_calibrated",
        scope="macro",
        model_protocol="macro-v1-cal",
        description="3-DOF calibrated preset against Tajiri et al. (2007) Fig. 4 isothermal/cold-start data.",
        calibration_status="calibrated",
        params=params,
        default_stack_kind="default",
        calibrated_dofs=dofs,
        references=(
            "K. Tajiri, Y. Tabuchi, C.-Y. Wang, J. Electrochem. Soc. 154 (2007) B147-B152",
            "K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
            "S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
        ),
        notes={"calibration_target": "Tajiri (2007) Fig. 4 (-10 C, 0.1 A/cm^2)"},
    )


@register_preset("huo2019")
def preset_huo2019() -> Preset:
    """Strict direct-prediction reproduction of Huo, Jiao & Park (*Applied Energy* 233–234, 2019, 776–788).

    Pairs with ``LayerStack.huo2019_mea()`` (Table 1 & Table 5: BP 2000 um,
    GDL 270 um, MPL 30 um, CL 10 um, MEM 30 um; ``omega_ion = 0.40``; contact
    angles 120/150/100 deg; permeabilities 6.2e-12/6.2e-12/6.2e-13 m^2; thermal
    conductivities 0.95/1.0/1.0/1.0/20 W/(m*K)) and uses:
    - Table 2 base conditions: ``T_init = T_amb = 253.15 K`` (-20 C), ``1 atm``,
      ``lambda_init = 2.9``, 0% RH, and all phase-change rate constants ``1.0 s^-1``.
    - Table 3 gas diffusivities with ``T_ref = 333.15 K`` (``power_law_huo2019``).
    - Eq. (6) combined liquid-and-ice active-site blockage ``(1 - s_l - s_i)``.
    - Eq. (11) 4-branch ionomer diffusivity (C2-blended at ``lambda = 2, 3, 4``;
      see ``huo2019_literal`` for the exact discontinuous Eq. 11).
    - Eq. (28)–(29) Gibbs–Thomson freezing-point depression.

    Documented corrections to known paper printing errors are recorded in
    ``preset.notes["documented_corrections"]``.
    """
    specs = build_default_specs()
    base = ParameterSet(specs)
    params = base.with_overrides(
        {
            "macro.gas_transport": "isobaric_fick",
            "macro.t_init": 253.15,
            "macro.t_ambient": 253.15,
            "macro.p_anode": P_ATM,
            "macro.p_cathode": P_ATM,
            "macro.lambda_init": 2.9,
            "macro.rh_anode": 0.0,
            "macro.rh_cathode": 0.0,
            "macro.bc.cathode.vapor": "dead_end",
            "phase.freeze_temperature": "gibbs_thomson",
            "phase.nucleation_model": "smooth_gate",
            "phase.rate.nv": 1.0,
            "phase.rate.nl": 1.0,
            "phase.rate.nf_freeze": 1.0,
            "phase.rate.nf_melt": 1.0,
            "phase.rate.vl_cond": 1.0,
            "phase.rate.vl_evap": 1.0,
            "phase.rate.vi_desub": 1.0,
            "phase.rate.vi_sub": 1.0,
            "phase.rate.li_freeze": 1.0,
            "phase.rate.li_melt": 1.0,
            "thermo.p_sat_liquid": "huo2019",
            "thermo.p_sat_ice": "huo2019",
            "gas.diffusivity.h2": "power_law_huo2019",
            "gas.diffusivity.o2": "power_law_huo2019",
            "gas.diffusivity.n2": "power_law_huo2019",
            "gas.diffusivity.vapor": "power_law_huo2019",
            "gas.diffusivity.vapor_anode": "power_law_huo2019",
            "ionomer.diffusivity": "huo2019_eq11_smooth",
            "electrochem.reversible_potential": "linear_huo",
            "electrochem.ecsa_availability": "combined_saturation",
            "electrochem.ecsa.beta_ice": 1.0,
            "electrochem.ecsa.beta_liquid": 1.0,
            "thermal.effective_conductivity": "dry_constant",
            "thermal.convection_h": 100.0,
        },
        sources={
            "macro.gas_transport": "Huo et al. 2019 Sec. 2.2 (isobaric Fick)",
            "macro.t_init": "Huo et al. 2019 Table 2 (-20 C base condition)",
            "macro.t_ambient": "Huo et al. 2019 Table 2 (-20 C base condition)",
            "macro.p_anode": "Huo et al. 2019 Table 2 (1 atm)",
            "macro.p_cathode": "Huo et al. 2019 Table 2 (1 atm)",
            "macro.lambda_init": "Huo et al. 2019 Table 2 (2.9)",
            "macro.rh_anode": "Huo et al. 2019 Table 2 (0%)",
            "macro.rh_cathode": "Huo et al. 2019 Table 2 (0%)",
            "macro.bc.cathode.vapor": (
                "assumption (1D cathode vapor retention matching ~90 s Huo Fig. 5 blockage; "
                "override to 'dirichlet_reservoir' for literal 1D RH=0)"
            ),
            "phase.freeze_temperature": "Huo et al. 2019 Eqs. 28-29 (Gibbs-Thomson with corrected sigma_il)",
            "phase.nucleation_model": "Huo et al. 2019 Table 4 (0.05 K smooth equilibrium gate)",
            "phase.rate.nv": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.nl": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.nf_freeze": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.nf_melt": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.vl_cond": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.vl_evap": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.vi_desub": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.vi_sub": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.li_freeze": "Huo et al. 2019 Table 2 (1 s^-1)",
            "phase.rate.li_melt": "Huo et al. 2019 Table 2 (1 s^-1)",
            "thermo.p_sat_liquid": "Huo et al. 2019 Table 3",
            "thermo.p_sat_ice": "Huo et al. 2019 Table 3",
            "gas.diffusivity.h2": "Huo et al. 2019 Table 3 (T_ref = 333.15 K)",
            "gas.diffusivity.o2": "Huo et al. 2019 Table 3 (T_ref = 333.15 K)",
            "gas.diffusivity.n2": "Huo et al. 2019 Table 3 (T_ref = 333.15 K)",
            "gas.diffusivity.vapor": "Huo et al. 2019 Table 3 (cathode H2O-N2, T_ref = 333.15 K)",
            "gas.diffusivity.vapor_anode": "Huo et al. 2019 Table 3 (anode H2O-H2, 1.055e-4, T_ref = 333.15 K)",
            "ionomer.diffusivity": "Huo et al. 2019 Eq. 11 (C2-blended across lambda=2,3,4)",
            "electrochem.reversible_potential": "Huo et al. 2019 Eq. 2 (a_w=1 dry-inlet regularization)",
            "electrochem.ecsa_availability": "Huo et al. 2019 Eq. 6 (1 - s_lq - s_ice)",
            "electrochem.ecsa.beta_ice": "Huo et al. 2019 Eq. 6",
            "electrochem.ecsa.beta_liquid": "Huo et al. 2019 Eq. 6",
            "thermal.effective_conductivity": "Huo et al. 2019 Table 5 (dry constant)",
            "thermal.convection_h": "Huo et al. 2019 Table 5 (100 W/(m^2*K))",
        },
    )
    return Preset(
        name="huo2019",
        scope="macro",
        model_protocol="macro-v1-huo2019",
        description=(
            "Strict direct-prediction reproduction of Huo, Jiao & Park (2019) "
            "Tables 1-3/5 and Eqs. 6, 11, 28-29 with C2-blended ionomer diffusivity."
        ),
        calibration_status="direct_prediction",
        params=params,
        default_stack_kind="huo2019",
        references=(
            "S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788",
            "K. Jiao, X. Li, Electrochimica Acta 54 (2009) 6876-6891",
        ),
        notes={
            "documented_corrections": (
                "Thermodynamically self-consistent NIST latent heats (L_sub = L_vap + L_fus) "
                "replacing Huo Table 5 misprints.",
                "Volumetric dry heat capacities rho*cp [J/(m^3*K)] from Jiao & Li (2009) Table 1 "
                "(MEM 1.65e6, CL 3.30e6, MPL 2.0e6, GDL 5.68e5, BP 1.58e6), correcting the "
                "J/(kg*K) unit misprint in Huo Table 5.",
                "Consistent capillary excess pressure sign (-cos(theta)) ensuring p_l > p_g in "
                "hydrophobic media (replacing Eq. 27 sign misprint).",
                "Conservative electro-osmotic drag flux divergence grad(n_d * i_m / F) ensuring "
                "exact global water conservation under spatially varying lambda.",
                "Ice-liquid interfacial energy sigma_il = 0.0317 J/m^2 and factor 2 in "
                "Gibbs-Thomson Eq. 28 (Petrov & Furo 2009).",
                "Self-consistent reversible potential 1.229 - 8.5e-4*(T - 298.15) with liquid "
                "reference a_w = 1 (matching NIST Delta S = -163.34 J/(mol*K), avoiding ln(1/0) "
                "at 0% RH; ~3 mV below printed 1.23 - 0.9e-3*(T - T_0) at 253 K).",
                "Unpublished kinetic reference constants (a_j0_ref, c_ref, gamma, ea, t_ref) "
                "inherited from Jiao & Li (2009) / project assumptions (produces +56-78 mV "
                "offset vs Huo Fig. 4a/5a; see tajiri2007_minus20c_calibrated for fitted kinetics).",
                "Default cathode vapor BC set to 'dead_end' in 1D (literal 1D Dirichlet RH=0 "
                "lacks channel mass-transfer resistance and vents ~49% of produced water as vapor, "
                "delaying blockage past 120 s; override macro.bc.cathode.vapor='dirichlet_reservoir' "
                "or 'robin_mass_transfer' for boundary sensitivity comparisons).",
                "Bidirectional ionomer-liquid exchange in CL allowing re-absorption when liquid is present.",
            )
        },
    )


@register_preset("huo2019_literal")
def preset_huo2019_literal() -> Preset:
    """Strict Huo (2019) preset keeping the literal discontinuous 4-branch Eq. (11) diffusivity.

    Flagged by :func:`pemfrost.diagnostics.lint_model` for its C0 jump at ``lambda = 2``.
    """
    base = preset_huo2019()
    return Preset(
        name="huo2019_literal",
        scope="macro",
        model_protocol="macro-v1-huo2019-literal",
        description="Strict Huo (2019) direct-prediction baseline with exact discontinuous 4-branch Eq. 11.",
        calibration_status="direct_prediction",
        params=base.params.with_overrides(
            {"ionomer.diffusivity": "huo2019_eq11_literal"},
            sources={"ionomer.diffusivity": "Huo et al. 2019 Eq. 11 (literal discontinuous)"},
        ),
        default_stack_kind="huo2019",
        references=base.references,
        notes=dict(base.notes),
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
        default_stack_kind="default",
        references=(
            "K. Tajiri et al., J. Power Sources 165 (2007) 279-286",
            "D. M. Murphy, T. Koop, Q. J. R. Meteorol. Soc. 131 (2005) 1539-1565",
        ),
    )


@register_preset("tajiri2007_minus20c_calibrated")
def preset_tajiri2007_minus20c_calibrated() -> Preset:
    """2-DOF subzero calibrated preset against Tajiri et al. (2007) Fig. 9 & Huo (2019) Fig. 4a/5a (-20 C).

    Retains the exact Huo (2019) Table 1 MEA stack (``default_stack_kind="huo2019"``)
    and cathode vapor retention BC, calibrating only the two identifiable cathode
    ORR kinetic parameters against the measured -20 C iR-free Tafel slope (~90 mV/dec,
    Tajiri et al. 2007 Fig. 3) and the lambda_0 = 2.9 voltage plateau (~0.670 V):
    1. ``electrochem.cathode.alpha = 0.55`` (~91 mV/dec at 253.15 K).
    2. ``electrochem.cathode.a_j0_ref = 1.54e7`` A/m^3.

    Validity Note
    -------------
    Because measured PEMFC ORR Tafel slopes widen upon cooling (66 mV/dec at 25 C
    to 90 mV/dec at -20 C, Tajiri 2007 Fig. 3), this ``(alpha, a_j0_ref)`` pair is
    strictly a **local subzero (-20 C) calibration** and must not be extrapolated
    to warm-cell (80 C) operating conditions.
    """
    base = preset_huo2019()
    dofs = (
        "electrochem.cathode.alpha",
        "electrochem.cathode.a_j0_ref",
    )
    params = base.params.with_overrides(
        {
            "electrochem.cathode.alpha": 0.55,
            "electrochem.cathode.a_j0_ref": 1.54e7,
        },
        sources={
            "electrochem.cathode.alpha": (
                "calibrated (Tajiri 2007 Fig. 3, ~90 mV/dec iR-free Tafel slope at -20 C; subzero-only)"
            ),
            "electrochem.cathode.a_j0_ref": (
                "calibrated (1-DOF fit to Tajiri 2007 Fig. 9 / Huo 2019 Fig. 5a -20 C plateau; subzero-only)"
            ),
        },
    )
    cal_corrections = tuple(
        item
        for item in base.notes.get("documented_corrections", ())
        if "Unpublished kinetic reference constants" not in str(item)
    ) + (
        "Cathode ORR kinetic parameters (alpha = 0.55, a_j0_ref = 1.54e7 A/m^3) are "
        "calibrated locally to -20 C cold-start data (Tajiri 2007 Fig. 3 Tafel slope "
        "and Fig. 9 / Huo 2019 Fig. 5a lambda_0 = 2.9 voltage plateau); do not "
        "extrapolate to warm-cell operation.",
    )
    return Preset(
        name="tajiri2007_minus20c_calibrated",
        scope="macro",
        model_protocol="macro-v1-huo2019-cal20",
        description=(
            "2-DOF subzero (-20 C) calibrated preset on Huo (2019) Table 1 MEA against "
            "Tajiri et al. (2007) Fig. 3 & Fig. 9 (valid near -20 C cold-start only)."
        ),
        calibration_status="calibrated",
        params=params,
        default_stack_kind="huo2019",
        calibrated_dofs=dofs,
        references=(
            "K. Tajiri et al., J. Power Sources 165 (2007) 279-286 (Fig. 3, Fig. 9)",
            "S. Huo, K. Jiao, J. W. Park, Applied Energy 233-234 (2019) 776-788 (Fig. 4a, Fig. 5a)",
        ),
        notes={
            "documented_corrections": cal_corrections,
            "calibration_target": (
                "Fitted to Tajiri (2007) Fig. 3 (~90 mV/dec at -20 C) and "
                "Fig. 9 / Huo (2019) Fig. 5a (lam0 = 2.9 plateau); evaluated on lam0 = 2.9 & 3.4"
            ),
            "validity_temperature_range_k": (243.15, 268.15),
        },
    )


# Backward-compatible legacy alias (targets Tajiri 2007 -10 C Fig. 4 on default MEA stack;
# use 'tajiri2007_minus20c_calibrated' for calibrated -20 C Huo/Tajiri Table 1 runs).
preset_huo2019_calibrated = preset_standard_calibrated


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
    "preset_standard",
    "preset_standard_calibrated",
    "preset_standard_literal",
    "preset_tajiri2007_minus20c_calibrated",
    "preset_tajiri2007_supercooled",
]
