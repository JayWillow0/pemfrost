"""1D through-plane MEA cold-start DAE model assembly.

A single :meth:`MacroModel.evaluate_system` implementation evaluates all
differential RHS equations, algebraic charge/load residuals, conservation
quadrature rates, and physical observables on BOTH CasADi ``SX`` expressions
(for compiled sparse AD in SUNDIALS IDAS) and NumPy arrays (for verification
and diagnostics).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

import pemfrost.physics  # noqa: F401
from pemfrost.core import ops
from pemfrost.core.exceptions import ParameterError
from pemfrost.core.parameters import ParameterSet
from pemfrost.macro.events import EventSpec, default_events
from pemfrost.macro.geometry import LayerStack
from pemfrost.macro.protocols import ConstantCurrent, OperatingProtocol
from pemfrost.macro.state import StateRegistry
from pemfrost.physics.constants import (
    FARADAY,
    M_H2,
    M_H2O,
    M_N2,
    M_O2,
    R_GAS,
    T_MELT_WATER,
)
from pemfrost.physics.electrochem import (
    ecsa_availability_combined_saturation,
    ecsa_availability_hermite,
    ecsa_availability_percolation_cutoff,
    ecsa_availability_power_law,
)
from pemfrost.physics.phase_change import (
    PhaseChangeGraph,
    melting_smooth_gate,
    nucleation_smooth_gate,
    resolve_product_water_weights,
)
from pemfrost.physics.thermo import molar_enthalpies_water
from pemfrost.physics.transport import bosanquet_diffusivity
from pemfrost.presets.macro_presets import Preset, load_preset


def _harmonic_mean(a: Any, b: Any, dxa: float, dxb: float) -> Any:
    """Weighted harmonic mean of conductivities/diffusivities across a non-uniform face."""
    denom = dxa * b + dxb * a
    return (dxa + dxb) * a * b / ops.smooth_pos(denom, 1e-30)


def _smooth_upwind(vel: Any, val_left: Any, val_right: Any, scale: float) -> Any:
    """C2 smooth upwind selection across a face based on signed velocity/driving force."""
    w = ops.smooth_step(vel + scale, 2.0 * scale)
    return val_right + w * (val_left - val_right)


def _pack(items: list[Any], use_casadi: bool) -> Any:
    if use_casadi:
        ca = ops._ca()
        return ca.vertcat(*items)
    return np.asarray([float(v) for v in items], dtype=float)


@dataclass
class SystemEvaluation:
    """Output bundle from a single evaluation of :class:`MacroModel`."""

    ode: Any
    alg: Any
    quad: Any
    voltage_v: Any
    current_a_per_m2: Any
    observables: dict[str, Any]


class MacroModel:
    """1D through-plane PEMFC cold-start DAE model."""

    def __init__(
        self,
        preset: str | Preset = "standard",
        *,
        overrides: dict[str, Any] | None = None,
        stack: LayerStack | None = None,
        protocol: OperatingProtocol | None = None,
        phase_graph: PhaseChangeGraph | None = None,
        events: list[EventSpec] | None = None,
        cathode_cl_mpl_closures: Mapping[str, Callable[..., Any]] | None = None,
    ) -> None:
        base_preset = load_preset(preset) if isinstance(preset, str) else preset
        if overrides:
            base_preset = base_preset.with_overrides(overrides)
        self.preset: Preset = base_preset
        self.params: ParameterSet = base_preset.params
        if stack is not None:
            self.stack = stack
        elif base_preset.default_stack_kind == "huo2019":
            self.stack = LayerStack.huo2019_mea()
        else:
            self.stack = LayerStack.default_mea()
        self.protocol: OperatingProtocol = (
            protocol if protocol is not None else ConstantCurrent(1000.0)
        )
        self.phase_graph: PhaseChangeGraph = (
            phase_graph if phase_graph is not None else PhaseChangeGraph.default()
        )
        self.events: list[EventSpec] = events if events is not None else default_events()

        thermal_mode = str(self.params["macro.thermal_mode"])
        if thermal_mode not in ("coupled", "isothermal"):
            raise ParameterError(f"Unsupported macro.thermal_mode '{thermal_mode}'.")
        self.thermal_coupled: bool = thermal_mode == "coupled"

        gas_mode = str(self.params["macro.gas_transport"])
        if gas_mode not in ("darcy_pressure", "isobaric_fick"):
            raise ParameterError(f"Unsupported macro.gas_transport '{gas_mode}'.")
        self.gas_transport_mode: str = gas_mode

        self.has_algebraic_load: bool = self.protocol.mode in ("voltage", "power")
        self.registry: StateRegistry = StateRegistry(
            self.stack,
            thermal_coupled=self.thermal_coupled,
            has_algebraic_load=self.has_algebraic_load,
        )

        # Validate product-water phase split weights immediately
        self._product_weights_spec = self.params["electrochem.product_water_weights"]
        if not callable(self._product_weights_spec):
            resolve_product_water_weights(self._product_weights_spec)

        # Optional layer-scoped closures applied exclusively to cathode CL/MPL cells
        allowed_scoped = {"gas.effective_diffusivity_factor", "electrochem.ecsa_availability"}
        if cathode_cl_mpl_closures is not None:
            unknown = set(cathode_cl_mpl_closures) - allowed_scoped
            if unknown:
                raise ParameterError(
                    f"Unsupported cathode_cl_mpl_closures keys {sorted(unknown)}; "
                    f"allowed keys are {sorted(allowed_scoped)}."
                )
            self._cathode_cl_mpl_closures: dict[str, Callable[..., Any]] = dict(
                cathode_cl_mpl_closures
            )
        else:
            self._cathode_cl_mpl_closures = {}

    # ------------------------------------------------------------------
    # Initial conditions (physical equilibrium at t = 0)
    # ------------------------------------------------------------------

    def initial_differential_state(self) -> np.ndarray:
        """Build physically consistent initial differential state vector ``x0``."""
        p = self.params
        s = self.stack
        reg = self.registry

        t0 = p.get_constant("macro.t_init")
        lam0 = p.get_constant("macro.lambda_init")
        p_an = p.get_constant("macro.p_anode")
        p_ca = p.get_constant("macro.p_cathode")
        rh_an = p.get_constant("macro.rh_anode")
        rh_ca = p.get_constant("macro.rh_cathode")
        y_o2_dry = p.get_constant("macro.y_o2_cathode")
        ew = p.get_constant("ionomer.ew")
        rho_m = p.get_constant("ionomer.density_dry")

        p_sat_l0 = float(p.evaluate("thermo.p_sat_liquid", t0, p))
        p_v_an = min(rh_an * p_sat_l0, 0.95 * p_an)
        p_v_ca = min(rh_ca * p_sat_l0, 0.95 * p_ca)

        c_v_an = p_v_an / (R_GAS * t0)
        c_h2_an = (p_an - p_v_an) / (R_GAS * t0)

        c_v_ca = p_v_ca / (R_GAS * t0)
        p_dry_ca = p_ca - p_v_ca
        c_o2_ca = (y_o2_dry * p_dry_ca) / (R_GAS * t0)
        c_n2_ca = ((1.0 - y_o2_dry) * p_dry_ca) / (R_GAS * t0)

        x0 = np.zeros(reg.nx, dtype=float)
        for name, fs in reg.diff_fields.items():
            for loc, g in enumerate(fs.cell_indices):
                idx = fs.start + loc
                if name == "q_n":
                    c_site = s.omega_ion[g] * rho_m / ew
                    x0[idx] = c_site * lam0
                elif name in ("q_f", "q_l", "q_i"):
                    x0[idx] = 0.0
                elif name == "q_v":
                    c_v = c_v_an if s.cell_sides[g] == "anode" else c_v_ca
                    x0[idx] = s.porosity[g] * c_v
                elif name == "q_h2":
                    x0[idx] = s.porosity[g] * c_h2_an
                elif name == "q_o2":
                    x0[idx] = s.porosity[g] * c_o2_ca
                elif name == "q_n2":
                    x0[idx] = s.porosity[g] * c_n2_ca
                elif name == "T":
                    x0[idx] = t0
        return x0

    def initial_algebraic_guess(self, x0: np.ndarray) -> np.ndarray:
        """Return an analytical 0D BV initial guess ``z0_guess`` for Newton initialization."""
        import math

        p = self.params
        s = self.stack
        reg = self.registry
        t0 = p.get_constant("macro.t_init")
        p_an = p.get_constant("macro.p_anode")
        p_ca = p.get_constant("macro.p_cathode")
        y_o2 = p.get_constant("macro.y_o2_cathode")
        e_rev0 = float(
            p.evaluate("electrochem.reversible_potential", t0, p_an, y_o2 * p_ca, 1.0, p)
        )

        # Estimate target current for first homotopy step
        if self.protocol.mode == "current":
            i_est = max(float(self.protocol.evaluate(0.0)) * 0.1, 1.0)
        elif self.protocol.mode == "power":
            i_est = max(float(self.protocol.evaluate(0.0)) * 0.1 / max(e_rev0 - 0.4, 0.3), 1.0)
        else:
            i_est = 100.0

        # Estimate cathode activation overpotential from Arrhenius BV
        c_o2_0 = (y_o2 * p_ca) / (R_GAS * t0)
        l_ccl = float(np.sum(s.dx_m[s.is_cathode_cl]))
        a_j0_c = p.get_constant("electrochem.cathode.a_j0_ref")
        c_ref_c = p.get_constant("electrochem.cathode.c_ref")
        gamma_c = p.get_constant("electrochem.cathode.gamma")
        ea_c = p.get_constant("electrochem.cathode.ea")
        t_ref = p.get_constant("electrochem.t_ref")
        alpha_c = p.get_constant("electrochem.cathode.alpha")
        tau_c = p.get_constant("electrochem.cathode.tafel_multiplier")

        j0_c_eff = (
            a_j0_c
            * ((c_o2_0 / c_ref_c) ** gamma_c)
            * math.exp(-(ea_c / R_GAS) * (1.0 / t0 - 1.0 / t_ref))
        )
        eta_c_mag = (tau_c * R_GAS * t0 / (alpha_c * FARADAY)) * math.asinh(
            i_est / max(2.0 * j0_c_eff * l_ccl, 1e-18)
        )
        eta_c_mag = min(eta_c_mag, 0.85 * e_rev0)
        v_guess = max(0.2, e_rev0 - eta_c_mag - 0.02)

        z0 = np.zeros(reg.nz, dtype=float)
        for name, fs in reg.alg_fields.items():
            if name == "phi_s":
                for loc, g in enumerate(fs.cell_indices):
                    z0[fs.start + loc] = 0.0 if s.cell_sides[g] == "anode" else v_guess
            elif name == "phi_m":
                for loc in range(fs.size):
                    z0[fs.start + loc] = -0.005
            elif name == "I_load":
                if self.protocol.mode == "power":
                    p_req = float(self.protocol.evaluate(0.0)) * 0.1
                    z0[fs.start] = max(p_req / v_guess, 10.0)
                else:
                    z0[fs.start] = max(i_est, 10.0)
        return z0

    # ------------------------------------------------------------------
    # Helpers for evaluating open closures with preset parameters
    # ------------------------------------------------------------------

    def _eval_nucleation_gate(self, t_k: Any, t_f_k: Any) -> Any:
        val = self.params["phase.nucleation_model"]
        if isinstance(val, str):
            fn = self.params.resolve("phase.nucleation_model")
            if val == "smooth_gate":
                return fn(
                    t_k,
                    t_f_k,
                    self.params,
                    gate_width_k=self.params.get_constant("phase.nucleation.gate_width_k"),
                )
            if val == "supercooling_trigger":
                return fn(
                    t_k,
                    t_f_k,
                    self.params,
                    supercooling_threshold_k=self.params.get_constant(
                        "phase.nucleation.supercooling_threshold_k"
                    ),
                )
            return fn(t_k, t_f_k, self.params)
        return self.params.evaluate("phase.nucleation_model", t_k, t_f_k, self.params)

    def _eval_ecsa(self, s_i: Any, s_l: Any) -> Any:
        val = self.params["electrochem.ecsa_availability"]
        if isinstance(val, str):
            beta_ice = self.params.get_constant("electrochem.ecsa.beta_ice")
            beta_liq = self.params.get_constant("electrochem.ecsa.beta_liquid")
            if val == "power_law":
                return ecsa_availability_power_law(
                    s_i, s_l, self.params, beta_ice=beta_ice, beta_liquid=beta_liq
                )
            if val == "combined_saturation":
                return ecsa_availability_combined_saturation(s_i, s_l, self.params, beta=beta_ice)
            if val == "percolation_cutoff":
                return ecsa_availability_percolation_cutoff(
                    s_i,
                    s_l,
                    self.params,
                    s_i_crit=self.params.get_constant("electrochem.ecsa.s_i_crit"),
                    beta_ice=beta_ice,
                )
            if val == "hermite":
                return ecsa_availability_hermite(s_i, s_l, self.params)
            return self.params.evaluate("electrochem.ecsa_availability", s_i, s_l, self.params)
        return self.params.evaluate("electrochem.ecsa_availability", s_i, s_l, self.params)

    def evaluate_kinetics(
        self,
        side: str,
        c_reactant: Any,
        eta_v: Any,
        t_k: Any,
        ecsa_factor: Any,
    ) -> Any:
        """Evaluate volumetric Faradaic kinetics [A/m^3] for ``'anode'`` or ``'cathode'``."""
        p = self.params
        key = f"electrochem.{side}_kinetics"
        val = p[key]
        a_j0_ref = p.get_constant(f"electrochem.{side}.a_j0_ref")
        c_ref = p.get_constant(f"electrochem.{side}.c_ref")
        gamma = p.get_constant(f"electrochem.{side}.gamma")
        ea = p.get_constant(f"electrochem.{side}.ea")
        t_ref = p.get_constant("electrochem.t_ref")
        alpha = p.get_constant(f"electrochem.{side}.alpha")

        if isinstance(val, str):
            fn = p.resolve(key)
            if val == "symmetric_bv":
                tau = (
                    p.get_constant("electrochem.cathode.tafel_multiplier")
                    if side == "cathode"
                    else 1.0
                )
                return fn(
                    c_reactant,
                    eta_v,
                    t_k,
                    ecsa_factor,
                    a_j0_ref=a_j0_ref,
                    c_ref=c_ref,
                    gamma=gamma,
                    ea_j_per_mol=ea,
                    t_ref_k=t_ref,
                    alpha=alpha,
                    tafel_multiplier=tau,
                )
            if val == "asymmetric_bv":
                return fn(
                    c_reactant,
                    eta_v,
                    t_k,
                    ecsa_factor,
                    a_j0_ref=a_j0_ref,
                    c_ref=c_ref,
                    gamma=gamma,
                    ea_j_per_mol=ea,
                    t_ref_k=t_ref,
                    alpha_a=alpha,
                    alpha_c=alpha,
                )
            if val in ("tafel", "agglomerate"):
                return fn(
                    c_reactant,
                    eta_v,
                    t_k,
                    ecsa_factor,
                    a_j0_ref=a_j0_ref,
                    c_ref=c_ref,
                    gamma=gamma,
                    ea_j_per_mol=ea,
                    t_ref_k=t_ref,
                    alpha_c=alpha,
                )
            return fn(c_reactant, eta_v, t_k, ecsa_factor, p)
        return p.evaluate(key, c_reactant, eta_v, t_k, ecsa_factor, p)

    def _eval_kinetics(
        self,
        side: str,
        c_reactant: Any,
        eta_v: Any,
        t_k: Any,
        ecsa_factor: Any,
    ) -> Any:
        return self.evaluate_kinetics(side, c_reactant, eta_v, t_k, ecsa_factor)

    # ------------------------------------------------------------------
    # Full DAE residual & quadrature evaluation (NumPy or CasADi SX)
    # ------------------------------------------------------------------

    def evaluate_system(
        self,
        t_s: Any,
        x: Any,
        z: Any,
        *,
        load_scale: Any = 1.0,
        cell_overrides: Mapping[str, Mapping[int, Any]] | None = None,
    ) -> SystemEvaluation:
        """Evaluate ``(ode, alg, quad, voltage, current, observables)`` on NumPy or CasADi.

        Optional ``cell_overrides`` maps override field names to ``{cell_index: expr}``
        for runtime online multiscale coupling without modifying default single-scale paths:
        - ``"d_o2_rel_mol"``: molecular-basis relative O2 diffusivity ``D_O2_eff / D_O2_mol``
          (bypasses redundant macro Bosanquet Knudsen correction on overridden cells).
        - ``"d_v_rel_mol"``: molecular-basis relative vapor diffusivity ``D_v_eff / D_v_mol``.
        - ``"d_n2_rel_mol"``: molecular-basis relative N2 diffusivity ``D_N2_eff / D_N2_mol``.
        - ``"ecsa_c"``: cathode CL active-site availability factor.
        """
        ov = cell_overrides or {}
        ov_d_o2 = ov.get("d_o2_rel_mol", {})
        ov_d_v = ov.get("d_v_rel_mol", {})
        ov_d_n2 = ov.get("d_n2_rel_mol", {})
        ov_ecsa_c = ov.get("ecsa_c", {})
        use_ca = ops.is_casadi(t_s, x, z, load_scale)
        if not use_ca and ov:
            use_ca = any(
                ops.is_casadi(val)
                for bucket in (ov_d_o2, ov_d_v, ov_d_n2, ov_ecsa_c)
                for val in bucket.values()
            )
        p = self.params
        s = self.stack
        reg = self.registry
        n_cells = s.n_cells

        # 1. Extract per-cell states
        t_init = p.get_constant("macro.t_init")
        t_amb = p.get_constant("macro.t_ambient")
        ew = p.get_constant("ionomer.ew")
        rho_m = p.get_constant("ionomer.density_dry")
        r_contact = p.get_constant("electrochem.contact_resistance")
        ds_rxn = p.get_constant("thermal.reaction_entropy")
        flags = dict(p["thermal.heat_source_flags"])  # type: ignore[arg-type]
        cp_l = p.get_constant("thermal.cp.liquid")
        cp_i = p.get_constant("thermal.cp.ice")
        cp_v = p.get_constant("thermal.cp.vapor")
        cp_h2 = p.get_constant("thermal.cp.h2")
        cp_o2 = p.get_constant("thermal.cp.o2")
        cp_n2 = p.get_constant("thermal.cp.n2")
        l_fus_ref = p.get_constant("thermal.latent.fusion_ref")
        l_vap_ref = p.get_constant("thermal.latent.vaporization_ref")

        p_an_ch = p.get_constant("macro.p_anode")
        p_ca_ch = p.get_constant("macro.p_cathode")
        rh_an = p.get_constant("macro.rh_anode")
        rh_ca = p.get_constant("macro.rh_cathode")
        y_o2_dry = p.get_constant("macro.y_o2_cathode")

        bc_an_gas = str(p["macro.bc.anode.gas"])
        bc_ca_gas = str(p["macro.bc.cathode.gas"])
        bc_an_vap = str(p["macro.bc.anode.vapor"])
        bc_ca_vap = str(p["macro.bc.cathode.vapor"])
        bc_an_liq = str(p["macro.bc.anode.liquid"])
        bc_ca_liq = str(p["macro.bc.cathode.liquid"])
        hm_an = p.get_constant("macro.bc.hm_anode")
        hm_ca = p.get_constant("macro.bc.hm_cathode")
        knudsen_mode = str(p["gas.knudsen_mode"])

        # Rate constants
        k_rates = {
            "k_nv": p.get_constant("phase.rate.nv"),
            "k_nl": p.get_constant("phase.rate.nl"),
            "k_nf_freeze": p.get_constant("phase.rate.nf_freeze"),
            "k_nf_melt": p.get_constant("phase.rate.nf_melt"),
            "k_vl_cond": p.get_constant("phase.rate.vl_cond"),
            "k_vl_evap": p.get_constant("phase.rate.vl_evap"),
            "k_vi_desub": p.get_constant("phase.rate.vi_desub"),
            "k_vi_sub": p.get_constant("phase.rate.vi_sub"),
            "k_li_freeze": p.get_constant("phase.rate.li_freeze"),
            "k_li_melt": p.get_constant("phase.rate.li_melt"),
        }

        T_cell: list[Any] = [t_init] * n_cells
        if self.thermal_coupled:
            fs_t = reg.diff_fields["T"]
            for loc, g in enumerate(fs_t.cell_indices):
                T_cell[g] = x[fs_t.start + loc]

        q_n: list[Any] = [0.0] * n_cells
        q_f: list[Any] = [0.0] * n_cells
        q_v: list[Any] = [0.0] * n_cells
        q_l: list[Any] = [0.0] * n_cells
        q_i: list[Any] = [0.0] * n_cells
        q_h2: list[Any] = [0.0] * n_cells
        q_o2: list[Any] = [0.0] * n_cells
        q_n2: list[Any] = [0.0] * n_cells
        phi_s: list[Any] = [0.0] * n_cells
        phi_m: list[Any] = [0.0] * n_cells

        for field_name, target in (
            ("q_n", q_n),
            ("q_f", q_f),
            ("q_v", q_v),
            ("q_l", q_l),
            ("q_i", q_i),
            ("q_h2", q_h2),
            ("q_o2", q_o2),
            ("q_n2", q_n2),
        ):
            fs = reg.diff_fields[field_name]
            for loc, g in enumerate(fs.cell_indices):
                target[g] = x[fs.start + loc]

        for field_name, target in (("phi_s", phi_s), ("phi_m", phi_m)):
            fs = reg.alg_fields[field_name]
            for loc, g in enumerate(fs.cell_indices):
                target[g] = z[fs.start + loc]

        if self.has_algebraic_load:
            I_load = z[reg.alg_fields["I_load"].start]
        else:
            I_load = load_scale * self.protocol.evaluate(t_s)

        # 2. Local derived properties per cell
        rho_l: list[Any] = [0.0] * n_cells
        rho_i: list[Any] = [0.0] * n_cells
        mu_l: list[Any] = [0.0] * n_cells
        sigma_w: list[Any] = [0.0] * n_cells
        s_l: list[Any] = [0.0] * n_cells
        s_i: list[Any] = [0.0] * n_cells
        eps_gas: list[Any] = [0.0] * n_cells
        c_v: list[Any] = [0.0] * n_cells
        c_h2: list[Any] = [0.0] * n_cells
        c_o2: list[Any] = [0.0] * n_cells
        c_n2: list[Any] = [0.0] * n_cells
        p_v: list[Any] = [0.0] * n_cells
        P_gas: list[Any] = [p_an_ch] * n_cells
        p_sat_l: list[Any] = [0.0] * n_cells
        p_sat_i: list[Any] = [0.0] * n_cells
        p_c: list[Any] = [0.0] * n_cells
        mob_l: list[Any] = [0.0] * n_cells
        k_rg: list[Any] = [0.0] * n_cells
        mu_g: list[Any] = [1.8e-5] * n_cells
        d_eff_factor: list[Any] = [0.0] * n_cells
        d_v_eff: list[Any] = [0.0] * n_cells
        d_h2_eff: list[Any] = [0.0] * n_cells
        d_o2_eff: list[Any] = [0.0] * n_cells
        d_n2_eff: list[Any] = [0.0] * n_cells

        lam: list[Any] = [0.0] * n_cells
        lam_sat: list[Any] = [0.0] * n_cells
        lam_eq: list[Any] = [0.0] * n_cells
        lam_liq_eq: list[Any] = [0.0] * n_cells
        c_ion_site: list[Any] = [0.0] * n_cells
        d_n_eff: list[Any] = [0.0] * n_cells
        n_d: list[Any] = [0.0] * n_cells
        kappa_m_eff: list[Any] = [0.0] * n_cells

        k_th_eff: list[Any] = [0.0] * n_cells
        h_water: list[dict[str, Any]] = []
        h_gas: list[dict[str, Any]] = []

        for j in range(n_cells):
            tj = T_cell[j]
            rho_l[j] = p.evaluate("water.density_liquid", tj, p)
            rho_i[j] = p.evaluate("water.density_ice", tj, p)
            mu_l[j] = p.evaluate("water.viscosity_liquid", tj, p)
            sigma_w[j] = p.evaluate("water.surface_tension", tj, p)
            p_sat_l[j] = p.evaluate("thermo.p_sat_liquid", tj, p)
            p_sat_i[j] = p.evaluate("thermo.p_sat_ice", tj, p)

            h_water.append(
                molar_enthalpies_water(
                    tj,
                    cp_liquid=cp_l,
                    cp_ice=cp_i,
                    cp_vapor=cp_v,
                    l_fus_ref=l_fus_ref,
                    l_vap_ref=l_vap_ref,
                )
            )
            dt_j = tj - T_MELT_WATER
            h_gas.append(
                {
                    "h2": M_H2 * cp_h2 * dt_j,
                    "o2": M_O2 * cp_o2 * dt_j,
                    "n2": M_N2 * cp_n2 * dt_j,
                }
            )

            if s.has_gas[j]:
                eps_j = float(s.porosity[j])
                c_l_mol = rho_l[j] / M_H2O
                c_i_mol = rho_i[j] / M_H2O
                s_l[j] = q_l[j] / (eps_j * c_l_mol)
                s_i[j] = q_i[j] / (eps_j * c_i_mol)
                eps_gas[j] = eps_j * ops.smooth_pos(1.0 - s_l[j] - s_i[j], 1e-4)

                c_v[j] = q_v[j] / eps_gas[j]
                p_v[j] = c_v[j] * R_GAS * tj
                if s.has_anode_gas[j]:
                    c_h2[j] = q_h2[j] / eps_gas[j]
                    c_tot = c_h2[j] + c_v[j]
                    p_ref_side = p_an_ch
                else:
                    c_o2[j] = q_o2[j] / eps_gas[j]
                    c_n2[j] = q_n2[j] / eps_gas[j]
                    c_tot = c_o2[j] + c_n2[j] + c_v[j]
                    p_ref_side = p_ca_ch
                P_gas[j] = c_tot * R_GAS * tj
                p_for_diff = P_gas[j] if self.gas_transport_mode == "darcy_pressure" else p_ref_side

                is_ca_cl_mpl = s.cell_sides[j] == "cathode" and s.cell_kinds[j] in ("CL", "MPL")
                if (
                    is_ca_cl_mpl
                    and "gas.effective_diffusivity_factor" in self._cathode_cl_mpl_closures
                ):
                    d_eff_factor[j] = self._cathode_cl_mpl_closures[
                        "gas.effective_diffusivity_factor"
                    ](eps_j, s_l[j], s_i[j], float(s.r_pore_m[j]), p)
                else:
                    d_eff_factor[j] = p.evaluate(
                        "gas.effective_diffusivity_factor",
                        eps_j,
                        s_l[j],
                        s_i[j],
                        float(s.r_pore_m[j]),
                        p,
                    )
                if s.has_anode_gas[j]:
                    d_v_mol = p.evaluate("gas.diffusivity.vapor_anode", tj, p_for_diff, p)
                else:
                    d_v_mol = p.evaluate("gas.diffusivity.vapor", tj, p_for_diff, p)
                if j in ov_d_v:
                    d_v_eff[j] = ov_d_v[j] * d_v_mol
                else:
                    if knudsen_mode == "bosanquet":
                        d_v_mol = bosanquet_diffusivity(d_v_mol, float(s.r_pore_m[j]), tj, M_H2O)
                    d_v_eff[j] = d_eff_factor[j] * d_v_mol

                if s.has_anode_gas[j]:
                    d_h2_mol = p.evaluate("gas.diffusivity.h2", tj, p_for_diff, p)
                    if knudsen_mode == "bosanquet":
                        d_h2_mol = bosanquet_diffusivity(d_h2_mol, float(s.r_pore_m[j]), tj, M_H2)
                    d_h2_eff[j] = d_eff_factor[j] * d_h2_mol
                else:
                    d_o2_mol = p.evaluate("gas.diffusivity.o2", tj, p_for_diff, p)
                    d_n2_mol = p.evaluate("gas.diffusivity.n2", tj, p_for_diff, p)
                    if j in ov_d_o2:
                        d_o2_eff[j] = ov_d_o2[j] * d_o2_mol
                    else:
                        if knudsen_mode == "bosanquet":
                            d_o2_mol = bosanquet_diffusivity(
                                d_o2_mol, float(s.r_pore_m[j]), tj, M_O2
                            )
                        d_o2_eff[j] = d_eff_factor[j] * d_o2_mol
                    if j in ov_d_n2:
                        d_n2_eff[j] = ov_d_n2[j] * d_n2_mol
                    else:
                        if knudsen_mode == "bosanquet":
                            d_n2_mol = bosanquet_diffusivity(
                                d_n2_mol, float(s.r_pore_m[j]), tj, M_N2
                            )
                        d_n2_eff[j] = d_eff_factor[j] * d_n2_mol

                k_rg[j] = p.evaluate("gas.rel_permeability", s_l[j], s_i[j], p)
                mu_g[j] = p.evaluate("gas.viscosity", tj, None, p)
                k_rl_j = p.evaluate("capillary.k_rl", s_l[j], s_i[j], p)
                mob_l[j] = (rho_l[j] * float(s.permeability_m2[j]) * k_rl_j) / (M_H2O * mu_l[j])
                p_c[j] = p.evaluate(
                    "capillary.pc_curve",
                    s_l[j],
                    s_i[j],
                    float(s.contact_angle_rad[j]),
                    eps_j,
                    float(s.permeability_m2[j]),
                    sigma_w[j],
                    p,
                )

            if s.has_ionomer[j]:
                om_j = float(s.omega_ion[j])
                c_ion_site[j] = om_j * rho_m / ew
                lam[j] = q_n[j] / c_ion_site[j]
                lam_sat[j] = p.evaluate("ionomer.lambda_sat", tj, p)
                d_n_j = p.evaluate("ionomer.diffusivity", lam[j], tj, p)
                d_n_eff[j] = (om_j**1.5) * d_n_j
                n_d[j] = p.evaluate("ionomer.drag_coeff", lam[j], tj, p)
                km_j = p.evaluate("ionomer.proton_conductivity", lam[j], tj, s_i[j], p)
                kappa_m_eff[j] = (om_j**1.5) * km_j
                if s.has_gas[j]:
                    a_w_j = p_v[j] / p_sat_l[j]
                    lam_eq[j] = p.evaluate("ionomer.lambda_eq", a_w_j, tj, p)
                    lam_liq_eq[j] = p.evaluate("ionomer.lambda_eq", 1.0, tj, p)

            k_th_eff[j] = p.evaluate(
                "thermal.effective_conductivity",
                float(s.k_dry[j]),
                float(s.porosity[j]),
                s_l[j],
                s_i[j],
                tj,
                p,
            )

        # 3. Electrochemistry (anode CL and cathode CL)
        # Reference anode H2 partial pressure for Nernst (mean over anode CL)
        an_cl_cells = np.flatnonzero(s.is_anode_cl)
        p_h2_an_mean: Any = 0.0
        for g in an_cl_cells:
            p_h2_an_mean = p_h2_an_mean + c_h2[g] * R_GAS * T_cell[g]
        p_h2_an_mean = p_h2_an_mean / float(an_cl_cells.size)

        j_rxn: list[Any] = [0.0] * n_cells
        eta_cell: list[Any] = [0.0] * n_cells
        e_rev_cell: list[Any] = [0.0] * n_cells
        q_act: list[Any] = [0.0] * n_cells
        q_rev: list[Any] = [0.0] * n_cells

        s_rxn_n: list[Any] = [0.0] * n_cells
        s_rxn_l: list[Any] = [0.0] * n_cells
        s_rxn_v: list[Any] = [0.0] * n_cells
        s_rxn_h2: list[Any] = [0.0] * n_cells
        s_rxn_o2: list[Any] = [0.0] * n_cells

        for j in range(n_cells):
            if s.is_anode_cl[j]:
                eta_a = phi_s[j] - phi_m[j]
                ecsa_a = self._eval_ecsa(s_i[j], s_l[j])
                ja = self._eval_kinetics("anode", c_h2[j], eta_a, T_cell[j], ecsa_a)
                j_rxn[j] = ja
                eta_cell[j] = eta_a
                q_act[j] = ja * eta_a
                s_rxn_h2[j] = -ja / (2.0 * FARADAY)
            elif s.is_cathode_cl[j]:
                p_o2_j = c_o2[j] * R_GAS * T_cell[j]
                e_rev_j = p.evaluate(
                    "electrochem.reversible_potential", T_cell[j], p_h2_an_mean, p_o2_j, 1.0, p
                )
                eta_c = phi_s[j] - phi_m[j] - e_rev_j
                if j in ov_ecsa_c:
                    ecsa_c = ov_ecsa_c[j]
                elif "electrochem.ecsa_availability" in self._cathode_cl_mpl_closures:
                    ecsa_c = self._cathode_cl_mpl_closures["electrochem.ecsa_availability"](
                        s_i[j], s_l[j], p
                    )
                else:
                    ecsa_c = self._eval_ecsa(s_i[j], s_l[j])
                jc = self._eval_kinetics("cathode", c_o2[j], eta_c, T_cell[j], ecsa_c)
                j_rxn[j] = jc
                eta_cell[j] = eta_c
                e_rev_cell[j] = e_rev_j
                q_act[j] = jc * eta_c  # jc < 0, eta_c < 0 -> positive heat
                q_rev[j] = (-jc) * (-T_cell[j] * ds_rxn / (2.0 * FARADAY))
                s_rxn_o2[j] = jc / (4.0 * FARADAY)  # negative (consumption)
                w_n, w_l, w_v = resolve_product_water_weights(
                    self._product_weights_spec,
                    state={"T": T_cell[j], "s_l": s_l[j], "s_i": s_i[j], "lam": lam[j]},
                    params=p,
                )
                water_prod = -jc / (2.0 * FARADAY)  # positive (production)
                s_rxn_n[j] = w_n * water_prod
                s_rxn_l[j] = w_l * water_prod
                s_rxn_v[j] = w_v * water_prod

        # 4. Multiphase PhaseChangeGraph (conserves total water identically!)
        s_phase_n: list[Any] = [0.0] * n_cells
        s_phase_f: list[Any] = [0.0] * n_cells
        s_phase_v: list[Any] = [0.0] * n_cells
        s_phase_l: list[Any] = [0.0] * n_cells
        s_phase_i: list[Any] = [0.0] * n_cells
        q_latent: list[Any] = [0.0] * n_cells

        gate_width_k = p.get_constant("phase.nucleation.gate_width_k")
        for j in range(n_cells):
            kind_j = s.cell_kinds[j]
            if kind_j in ("GDL", "MPL", "CL", "MEM"):
                t_f_j = p.evaluate(
                    "phase.freeze_temperature",
                    float(s.r_pore_m[j]),
                    float(s.contact_angle_rad[j]),
                    p,
                )
                fg_j = self._eval_nucleation_gate(T_cell[j], t_f_j)
                mg_j = melting_smooth_gate(T_cell[j], t_f_j, gate_width_k=gate_width_k)
                sz_j = nucleation_smooth_gate(T_cell[j], t_f_j, gate_width_k=gate_width_k)
                cell_state = {
                    **k_rates,
                    "T": T_cell[j],
                    "t_freeze": t_f_j,
                    "eps": float(s.porosity[j]),
                    "eps_gas": eps_gas[j],
                    "s_l": s_l[j],
                    "s_i": s_i[j],
                    "p_v": p_v[j],
                    "p_sat_l": p_sat_l[j],
                    "p_sat_i": p_sat_i[j],
                    "lam": lam[j],
                    "lam_eq": lam_eq[j],
                    "lam_liq_eq": lam_liq_eq[j],
                    "lam_sat": lam_sat[j],
                    "c_ion_site": c_ion_site[j],
                    "freeze_gate": fg_j,
                    "melt_gate": mg_j,
                    "subzero_gate": sz_j,
                    "q_n": q_n[j],
                    "q_f": q_f[j],
                    "q_v": q_v[j],
                    "q_l": q_l[j],
                    "q_i": q_i[j],
                }
                edge_rates, p_src = self.phase_graph.evaluate(kind_j, cell_state, p)
                s_phase_n[j] = p_src["n"]
                s_phase_f[j] = p_src["f"]
                s_phase_v[j] = p_src["v"]
                s_phase_l[j] = p_src["l"]
                s_phase_i[j] = p_src["i"]
                q_latent[j] = self.phase_graph.latent_heat_source(edge_rates, h_water[j])

        # 5. Face fluxes (n_cells + 1 faces: 0 .. n_cells)
        i_s_face: list[Any] = [0.0] * (n_cells + 1)
        i_m_face: list[Any] = [0.0] * (n_cells + 1)
        N_n_face: list[Any] = [0.0] * (n_cells + 1)
        N_v_face: list[Any] = [0.0] * (n_cells + 1)
        N_l_face: list[Any] = [0.0] * (n_cells + 1)
        N_h2_face: list[Any] = [0.0] * (n_cells + 1)
        N_o2_face: list[Any] = [0.0] * (n_cells + 1)
        N_n2_face: list[Any] = [0.0] * (n_cells + 1)
        q_cond_face: list[Any] = [0.0] * (n_cells + 1)
        q_adv_face: list[Any] = [0.0] * (n_cells + 1)

        # Ohmic heat deposited per cell (exact discrete Poynting split)
        q_ohm_watts_m2: list[Any] = [0.0] * n_cells

        # 5a. Electronic outer boundary conditions
        # Left (x = 0): grounded phi_s(0) = 0
        dx0 = float(s.dx_m[0])
        sig0 = float(s.sigma_s[0])
        i_s_face[0] = -sig0 * (phi_s[0] - 0.0) / (0.5 * dx0)
        q_ohm_watts_m2[0] = q_ohm_watts_m2[0] + i_s_face[0] * (0.0 - phi_s[0])

        # Right (x = L): imposed current I_load
        dxN = float(s.dx_m[n_cells - 1])
        sigN = float(s.sigma_s[n_cells - 1])
        i_s_face[n_cells] = I_load
        r_right_half = 0.5 * dxN / sigN + r_contact
        V_cell = phi_s[n_cells - 1] - I_load * r_right_half
        q_ohm_watts_m2[n_cells - 1] = q_ohm_watts_m2[n_cells - 1] + I_load * I_load * r_right_half

        # 5b. Thermal convective outer boundary conditions
        h_conv_an = p.evaluate("thermal.convection_h", t_s, T_cell[0])
        h_conv_ca = p.evaluate("thermal.convection_h", t_s, T_cell[n_cells - 1])
        q_cond_face[0] = h_conv_an * (t_amb - T_cell[0])
        q_cond_face[n_cells] = h_conv_ca * (T_cell[n_cells - 1] - t_amb)

        # 5c. Gas & liquid outer channel boundary faces (at anode GDL left face & cathode GDL right face)
        an_gas_cells = np.flatnonzero(s.has_anode_gas)
        ca_gas_cells = np.flatnonzero(s.has_cathode_gas)
        an_gdl_left_cell = int(an_gas_cells[0])
        ca_gdl_right_cell = int(ca_gas_cells[-1])
        an_ch_face = an_gdl_left_cell  # left face of leftmost anode gas cell
        ca_ch_face = ca_gdl_right_cell + 1  # right face of rightmost cathode gas cell

        # Channel gas concentrations at channel temperature (= local GDL temperature or t_init)
        t_ch_an = T_cell[an_gdl_left_cell]
        p_sat_ch_an = p.evaluate("thermo.p_sat_liquid", t_ch_an, p)
        p_v_ch_an = ops.minimum(rh_an * p_sat_ch_an, 0.95 * p_an_ch)
        c_v_ch_an = p_v_ch_an / (R_GAS * t_ch_an)
        c_h2_ch_an = (p_an_ch - p_v_ch_an) / (R_GAS * t_ch_an)

        t_ch_ca = T_cell[ca_gdl_right_cell]
        p_sat_ch_ca = p.evaluate("thermo.p_sat_liquid", t_ch_ca, p)
        p_v_ch_ca = ops.minimum(rh_ca * p_sat_ch_ca, 0.95 * p_ca_ch)
        c_v_ch_ca = p_v_ch_ca / (R_GAS * t_ch_ca)
        c_o2_ch_ca = y_o2_dry * (p_ca_ch - p_v_ch_ca) / (R_GAS * t_ch_ca)
        c_n2_ch_ca = (1.0 - y_o2_dry) * (p_ca_ch - p_v_ch_ca) / (R_GAS * t_ch_ca)

        # Anode channel face (positive into cell an_gdl_left_cell)
        g = an_gdl_left_cell
        dx_half = 0.5 * float(s.dx_m[g])
        u_g_an_ch: Any = 0.0
        if self.gas_transport_mode == "darcy_pressure" and bc_an_gas != "dead_end":
            mob_g = float(s.permeability_m2[g]) * k_rg[g] / mu_g[g]
            u_g_an_ch = -mob_g * (P_gas[g] - p_an_ch) / dx_half
        if bc_an_gas == "dirichlet_reservoir":
            c_h2_up = _smooth_upwind(u_g_an_ch, c_h2_ch_an, c_h2[g], 1e-6)
            N_h2_face[an_ch_face] = (
                -d_h2_eff[g] * (c_h2[g] - c_h2_ch_an) / dx_half + c_h2_up * u_g_an_ch
            )
        elif bc_an_gas == "robin_mass_transfer":
            N_h2_face[an_ch_face] = hm_an * (c_h2_ch_an - c_h2[g])
        else:
            N_h2_face[an_ch_face] = 0.0

        if bc_an_vap == "dirichlet_reservoir":
            c_v_up = _smooth_upwind(u_g_an_ch, c_v_ch_an, c_v[g], 1e-6)
            N_v_face[an_ch_face] = -d_v_eff[g] * (c_v[g] - c_v_ch_an) / dx_half + c_v_up * u_g_an_ch
        elif bc_an_vap == "robin_mass_transfer":
            N_v_face[an_ch_face] = hm_an * (c_v_ch_an - c_v[g])
        else:
            N_v_face[an_ch_face] = 0.0

        if bc_an_liq == "dirichlet_reservoir":
            if self.gas_transport_mode == "darcy_pressure":
                dp_l_an_ch = (P_gas[g] + p_c[g]) - p_an_ch
            else:
                dp_l_an_ch = p_c[g] - 0.0
            N_l_face[an_ch_face] = -mob_l[g] * dp_l_an_ch / dx_half
        else:
            N_l_face[an_ch_face] = 0.0

        q_adv_an_ch = (
            N_v_face[an_ch_face] * h_water[g]["v"]
            + N_l_face[an_ch_face] * h_water[g]["l"]
            + N_h2_face[an_ch_face] * h_gas[g]["h2"]
        )

        # Cathode channel face (positive out of cell ca_gdl_right_cell)
        g = ca_gdl_right_cell
        dx_half = 0.5 * float(s.dx_m[g])
        u_g_ca_ch: Any = 0.0
        if self.gas_transport_mode == "darcy_pressure" and bc_ca_gas != "dead_end":
            mob_g = float(s.permeability_m2[g]) * k_rg[g] / mu_g[g]
            u_g_ca_ch = -mob_g * (p_ca_ch - P_gas[g]) / dx_half
        if bc_ca_gas == "dirichlet_reservoir":
            c_o2_up = _smooth_upwind(u_g_ca_ch, c_o2[g], c_o2_ch_ca, 1e-6)
            c_n2_up = _smooth_upwind(u_g_ca_ch, c_n2[g], c_n2_ch_ca, 1e-6)
            N_o2_face[ca_ch_face] = (
                -d_o2_eff[g] * (c_o2_ch_ca - c_o2[g]) / dx_half + c_o2_up * u_g_ca_ch
            )
            N_n2_face[ca_ch_face] = (
                -d_n2_eff[g] * (c_n2_ch_ca - c_n2[g]) / dx_half + c_n2_up * u_g_ca_ch
            )
        elif bc_ca_gas == "robin_mass_transfer":
            N_o2_face[ca_ch_face] = hm_ca * (c_o2[g] - c_o2_ch_ca)
            N_n2_face[ca_ch_face] = hm_ca * (c_n2[g] - c_n2_ch_ca)
        else:
            N_o2_face[ca_ch_face] = 0.0
            N_n2_face[ca_ch_face] = 0.0

        if bc_ca_vap == "dirichlet_reservoir":
            c_v_up = _smooth_upwind(u_g_ca_ch, c_v[g], c_v_ch_ca, 1e-6)
            N_v_face[ca_ch_face] = -d_v_eff[g] * (c_v_ch_ca - c_v[g]) / dx_half + c_v_up * u_g_ca_ch
        elif bc_ca_vap == "robin_mass_transfer":
            N_v_face[ca_ch_face] = hm_ca * (c_v[g] - c_v_ch_ca)
        else:
            N_v_face[ca_ch_face] = 0.0

        if bc_ca_liq == "dirichlet_reservoir":
            if self.gas_transport_mode == "darcy_pressure":
                dp_l_ca_ch = p_ca_ch - (P_gas[g] + p_c[g])
            else:
                dp_l_ca_ch = 0.0 - p_c[g]
            N_l_face[ca_ch_face] = -mob_l[g] * dp_l_ca_ch / dx_half
        else:
            N_l_face[ca_ch_face] = 0.0

        q_adv_ca_ch = (
            N_v_face[ca_ch_face] * h_water[g]["v"]
            + N_l_face[ca_ch_face] * h_water[g]["l"]
            + N_o2_face[ca_ch_face] * h_gas[g]["o2"]
            + N_n2_face[ca_ch_face] * h_gas[g]["n2"]
        )

        # 5d. Interior faces f = 1 .. n_cells - 1 (between cell L = f - 1 and R = f)
        for f in range(1, n_cells):
            L = f - 1
            R = f
            dxL = float(s.dx_m[L])
            dxR = float(s.dx_m[R])
            dx_f = 0.5 * (dxL + dxR)

            # Thermal conduction across all interior faces
            k_f = _harmonic_mean(k_th_eff[L], k_th_eff[R], dxL, dxR)
            q_cond_face[f] = -k_f * (T_cell[R] - T_cell[L]) / dx_f

            # Electronic transport (only if both L and R are on the same electronic side)
            if (s.has_anode_electronic[L] and s.has_anode_electronic[R]) or (
                s.has_cathode_electronic[L] and s.has_cathode_electronic[R]
            ):
                sig_f = _harmonic_mean(float(s.sigma_s[L]), float(s.sigma_s[R]), dxL, dxR)
                i_s_f = -sig_f * (phi_s[R] - phi_s[L]) / dx_f
                i_s_face[f] = i_s_f
                w_ohm_s = i_s_f * (phi_s[L] - phi_s[R])
                q_ohm_watts_m2[L] = q_ohm_watts_m2[L] + 0.5 * w_ohm_s
                q_ohm_watts_m2[R] = q_ohm_watts_m2[R] + 0.5 * w_ohm_s

            # Protonic & ionomer water transport (CL <-> MEM <-> CL)
            if s.has_ionomer[L] and s.has_ionomer[R]:
                km_f = _harmonic_mean(kappa_m_eff[L], kappa_m_eff[R], dxL, dxR)
                i_m_f = -km_f * (phi_m[R] - phi_m[L]) / dx_f
                i_m_face[f] = i_m_f
                w_ohm_m = i_m_f * (phi_m[L] - phi_m[R])
                q_ohm_watts_m2[L] = q_ohm_watts_m2[L] + 0.5 * w_ohm_m
                q_ohm_watts_m2[R] = q_ohm_watts_m2[R] + 0.5 * w_ohm_m

                dn_f = _harmonic_mean(d_n_eff[L], d_n_eff[R], dxL, dxR)
                nd_f = 0.5 * (n_d[L] + n_d[R])
                N_n_face[f] = (
                    -(rho_m / ew) * dn_f * (lam[R] - lam[L]) / dx_f + nd_f * i_m_f / FARADAY
                )

            # Gas & capillary liquid transport (within anode gas or within cathode gas)
            same_an_gas = bool(s.has_anode_gas[L] and s.has_anode_gas[R])
            same_ca_gas = bool(s.has_cathode_gas[L] and s.has_cathode_gas[R])
            if same_an_gas or same_ca_gas:
                u_g_f: Any = 0.0
                if self.gas_transport_mode == "darcy_pressure":
                    mob_gL = float(s.permeability_m2[L]) * k_rg[L] / mu_g[L]
                    mob_gR = float(s.permeability_m2[R]) * k_rg[R] / mu_g[R]
                    mob_gf = _harmonic_mean(mob_gL, mob_gR, dxL, dxR)
                    u_g_f = -mob_gf * (P_gas[R] - P_gas[L]) / dx_f

                dv_f = _harmonic_mean(d_v_eff[L], d_v_eff[R], dxL, dxR)
                cv_up = _smooth_upwind(u_g_f, c_v[L], c_v[R], 1e-6)
                N_v_face[f] = -dv_f * (c_v[R] - c_v[L]) / dx_f + cv_up * u_g_f

                if same_an_gas:
                    dh2_f = _harmonic_mean(d_h2_eff[L], d_h2_eff[R], dxL, dxR)
                    ch2_up = _smooth_upwind(u_g_f, c_h2[L], c_h2[R], 1e-6)
                    N_h2_face[f] = -dh2_f * (c_h2[R] - c_h2[L]) / dx_f + ch2_up * u_g_f
                else:
                    do2_f = _harmonic_mean(d_o2_eff[L], d_o2_eff[R], dxL, dxR)
                    dn2_f = _harmonic_mean(d_n2_eff[L], d_n2_eff[R], dxL, dxR)
                    co2_up = _smooth_upwind(u_g_f, c_o2[L], c_o2[R], 1e-6)
                    cn2_up = _smooth_upwind(u_g_f, c_n2[L], c_n2[R], 1e-6)
                    N_o2_face[f] = -do2_f * (c_o2[R] - c_o2[L]) / dx_f + co2_up * u_g_f
                    N_n2_face[f] = -dn2_f * (c_n2[R] - c_n2[L]) / dx_f + cn2_up * u_g_f

                # Smooth upwind liquid Darcy flux:
                # p_l = P_gas + p_c under darcy_pressure (exact two-phase Darcy);
                # p_l = p_c under isobaric_fick (uniform gas pressure).
                if self.gas_transport_mode == "darcy_pressure":
                    p_l_L = P_gas[L] + p_c[L]
                    p_l_R = P_gas[R] + p_c[R]
                else:
                    p_l_L = p_c[L]
                    p_l_R = p_c[R]
                dp_l_lr = p_l_L - p_l_R  # positive -> flow L to R
                mob_l_up = _smooth_upwind(dp_l_lr, mob_l[L], mob_l[R], 1.0)
                N_l_face[f] = -mob_l_up * (p_l_R - p_l_L) / dx_f

            # Advected enthalpy strictly across interior faces where mass flows between L and R
            if (s.has_ionomer[L] and s.has_ionomer[R]) or same_an_gas or same_ca_gas:
                t_f = 0.5 * (T_cell[L] + T_cell[R])
                hw_f = molar_enthalpies_water(
                    t_f,
                    cp_liquid=cp_l,
                    cp_ice=cp_i,
                    cp_vapor=cp_v,
                    l_fus_ref=l_fus_ref,
                    l_vap_ref=l_vap_ref,
                )
                dt_f = t_f - T_MELT_WATER
                q_adv_face[f] = (
                    N_n_face[f] * hw_f["n"]
                    + N_v_face[f] * hw_f["v"]
                    + N_l_face[f] * hw_f["l"]
                    + N_h2_face[f] * (M_H2 * cp_h2 * dt_f)
                    + N_o2_face[f] * (M_O2 * cp_o2 * dt_f)
                    + N_n2_face[f] * (M_N2 * cp_n2 * dt_f)
                )

        # 6. Assemble differential RHS (ode) and algebraic residuals (alg)
        dq_n: list[Any] = [0.0] * n_cells
        dq_f: list[Any] = [0.0] * n_cells
        dq_v: list[Any] = [0.0] * n_cells
        dq_l: list[Any] = [0.0] * n_cells
        dq_i: list[Any] = [0.0] * n_cells
        dq_h2: list[Any] = [0.0] * n_cells
        dq_o2: list[Any] = [0.0] * n_cells
        dq_n2: list[Any] = [0.0] * n_cells
        dT: list[Any] = [0.0] * n_cells

        use_act = bool(flags.get("activation", True))
        use_ohm = bool(flags.get("ohmic", True))
        use_rev = bool(flags.get("reversible", True))
        use_lat = bool(flags.get("latent", True))

        for j in range(n_cells):
            dxj = float(s.dx_m[j])
            if s.has_ionomer[j]:
                dq_n[j] = -(N_n_face[j + 1] - N_n_face[j]) / dxj + s_phase_n[j] + s_rxn_n[j]
                dq_f[j] = s_phase_f[j]
            if s.has_gas[j]:
                dq_v[j] = -(N_v_face[j + 1] - N_v_face[j]) / dxj + s_phase_v[j] + s_rxn_v[j]
                dq_l[j] = -(N_l_face[j + 1] - N_l_face[j]) / dxj + s_phase_l[j] + s_rxn_l[j]
                dq_i[j] = s_phase_i[j]
            if s.has_anode_gas[j]:
                dq_h2[j] = -(N_h2_face[j + 1] - N_h2_face[j]) / dxj + s_rxn_h2[j]
            if s.has_cathode_gas[j]:
                dq_o2[j] = -(N_o2_face[j + 1] - N_o2_face[j]) / dxj + s_rxn_o2[j]
                dq_n2[j] = -(N_n2_face[j + 1] - N_n2_face[j]) / dxj

            if self.thermal_coupled:
                # Strictly positive effective volumetric heat capacity C_eff(x, T)
                c_eff_j = (
                    float(s.rho_cp_dry[j])
                    + (q_n[j] + q_l[j]) * M_H2O * cp_l
                    + (q_f[j] + q_i[j]) * M_H2O * cp_i
                    + q_v[j] * M_H2O * cp_v
                    + q_h2[j] * M_H2 * cp_h2
                    + q_o2[j] * M_O2 * cp_o2
                    + q_n2[j] * M_N2 * cp_n2
                )
                # Exact chain-rule RHS: C_eff * dT/dt = dH/dt - sum_k h_k * dq_k/dt
                q_ohm_j = (q_ohm_watts_m2[j] / dxj) if use_ohm else 0.0
                q_act_j = q_act[j] if use_act else 0.0
                q_rev_j = q_rev[j] if use_rev else 0.0

                # Species reaction enthalpy contribution referenced uniformly to liquid
                # product water (matching E_rev and q_rev HHV basis) so direct vapor
                # injection (w_v > 0) pays M_H2O * L_vap(T) in the temperature DAE.
                water_prod_j = s_rxn_n[j] + s_rxn_l[j] + s_rxn_v[j]
                species_h_rxn = (
                    water_prod_j * h_water[j]["l"]
                    + s_rxn_h2[j] * h_gas[j]["h2"]
                    + s_rxn_o2[j] * h_gas[j]["o2"]
                )
                species_h_dq = (
                    dq_n[j] * h_water[j]["n"]
                    + dq_f[j] * h_water[j]["f"]
                    + dq_v[j] * h_water[j]["v"]
                    + dq_l[j] * h_water[j]["l"]
                    + dq_i[j] * h_water[j]["i"]
                    + dq_h2[j] * h_gas[j]["h2"]
                    + dq_o2[j] * h_gas[j]["o2"]
                    + dq_n2[j] * h_gas[j]["n2"]
                )
                # Note: when use_lat is True, -(s_phase * h) inside -species_h_dq IS +q_latent[j]!
                # If use_lat is False, remove latent heat explicitly.
                # Channel advected enthalpy enters anode GDL boundary cell and leaves cathode GDL boundary cell
                ch_adv_src: Any = 0.0
                if j == an_gdl_left_cell:
                    ch_adv_src = ch_adv_src + q_adv_an_ch / dxj
                if j == ca_gdl_right_cell:
                    ch_adv_src = ch_adv_src - q_adv_ca_ch / dxj

                lat_adjust = 0.0 if use_lat else -q_latent[j]
                dH_dt_j = (
                    -(q_cond_face[j + 1] - q_cond_face[j]) / dxj
                    - (q_adv_face[j + 1] - q_adv_face[j]) / dxj
                    + ch_adv_src
                    + q_ohm_j
                    + q_act_j
                    + q_rev_j
                    + species_h_rxn
                    + lat_adjust
                )
                dT[j] = (dH_dt_j - species_h_dq) / c_eff_j

        # Pack ODE vector in StateRegistry order
        ode_list: list[Any] = []
        ode_map = {
            "q_n": dq_n,
            "q_f": dq_f,
            "q_v": dq_v,
            "q_l": dq_l,
            "q_i": dq_i,
            "q_h2": dq_h2,
            "q_o2": dq_o2,
            "q_n2": dq_n2,
            "T": dT,
        }
        for name, fs in reg.diff_fields.items():
            src_arr = ode_map[name]
            for g in fs.cell_indices:
                ode_list.append(src_arr[g])

        # Pack algebraic residual vector in StateRegistry order
        alg_list: list[Any] = []
        for name, fs in reg.alg_fields.items():
            if name == "phi_s":
                for g in fs.cell_indices:
                    dxj = float(s.dx_m[g])
                    alg_list.append((i_s_face[g + 1] - i_s_face[g]) + dxj * j_rxn[g])
            elif name == "phi_m":
                for g in fs.cell_indices:
                    dxj = float(s.dx_m[g])
                    alg_list.append((i_m_face[g + 1] - i_m_face[g]) - dxj * j_rxn[g])
            elif name == "I_load":
                if self.protocol.mode == "voltage":
                    v_target = self.protocol.evaluate(t_s)
                    alg_list.append(V_cell - v_target)
                elif self.protocol.mode == "power":
                    p_target = load_scale * self.protocol.evaluate(t_s)
                    alg_list.append(V_cell * I_load - p_target)

        # 7. Exact conservation quadrature rates (integrated by IDAS alongside DAE)
        qdot_water_bdry = (
            N_v_face[an_ch_face]
            + N_l_face[an_ch_face]
            - N_v_face[ca_ch_face]
            - N_l_face[ca_ch_face]
        )
        qdot_water_rxn: Any = 0.0
        qdot_h2_rxn: Any = 0.0
        qdot_o2_rxn: Any = 0.0
        qdot_charge_an: Any = 0.0
        qdot_charge_ca: Any = 0.0
        qdot_energy_rxn: Any = 0.0

        for j in range(n_cells):
            dxj = float(s.dx_m[j])
            if s.is_anode_cl[j]:
                qdot_h2_rxn = qdot_h2_rxn + dxj * s_rxn_h2[j]
                qdot_charge_an = qdot_charge_an + dxj * j_rxn[j]
                qdot_energy_rxn = qdot_energy_rxn + dxj * s_rxn_h2[j] * h_gas[j]["h2"]
            elif s.is_cathode_cl[j]:
                qdot_water_rxn = qdot_water_rxn + dxj * (s_rxn_n[j] + s_rxn_l[j] + s_rxn_v[j])
                qdot_o2_rxn = qdot_o2_rxn + dxj * s_rxn_o2[j]
                qdot_charge_ca = qdot_charge_ca + dxj * (-j_rxn[j])
                e_chem_j = (-j_rxn[j]) * e_rev_cell[j] + (q_rev[j] if use_rev else 0.0)
                water_prod_j = s_rxn_n[j] + s_rxn_l[j] + s_rxn_v[j]
                sp_h_j = water_prod_j * h_water[j]["l"] + s_rxn_o2[j] * h_gas[j]["o2"]
                qdot_energy_rxn = qdot_energy_rxn + dxj * (e_chem_j + sp_h_j)
            # Keep energy quadrature synchronized when optional heat-source toggles are disabled
            if not use_ohm:
                qdot_energy_rxn = qdot_energy_rxn - q_ohm_watts_m2[j]
            if not use_act:
                qdot_energy_rxn = qdot_energy_rxn - dxj * q_act[j]
            if not use_lat:
                qdot_energy_rxn = qdot_energy_rxn - dxj * q_latent[j]

        qdot_h2_bdry = N_h2_face[an_ch_face]
        qdot_o2_bdry = -N_o2_face[ca_ch_face]
        qdot_n2_bdry = -N_n2_face[ca_ch_face]
        qdot_energy_bdry = q_cond_face[0] - q_cond_face[n_cells] + q_adv_an_ch - q_adv_ca_ch
        qdot_energy_elec = I_load * V_cell

        quad_list = [
            qdot_water_bdry,
            qdot_water_rxn,
            qdot_h2_bdry,
            qdot_h2_rxn,
            qdot_o2_bdry,
            qdot_o2_rxn,
            qdot_n2_bdry,
            qdot_energy_bdry,
            qdot_energy_rxn,
            qdot_energy_elec,
            qdot_charge_an,
            qdot_charge_ca,
        ]

        observables: dict[str, Any] = {
            "T": T_cell,
            "s_l": s_l,
            "s_i": s_i,
            "lam": lam,
            "P_gas": P_gas,
            "p_v": p_v,
            "c_o2": c_o2,
            "eta_cell": eta_cell,
            "j_rxn": j_rxn,
            "V_cell": V_cell,
            "I_load": I_load,
        }

        return SystemEvaluation(
            ode=_pack(ode_list, use_ca),
            alg=_pack(alg_list, use_ca),
            quad=_pack(quad_list, use_ca),
            voltage_v=V_cell,
            current_a_per_m2=I_load,
            observables=observables,
        )

    def stored_inventories(self, x: np.ndarray) -> dict[str, float]:
        """Compute exact integrated stored water, species [mol/m^2], and total enthalpy [J/m^2]."""
        p = self.params
        s = self.stack
        reg = self.registry
        dx = s.dx_m
        t_init = p.get_constant("macro.t_init")
        cp_l = p.get_constant("thermal.cp.liquid")
        cp_i = p.get_constant("thermal.cp.ice")
        cp_v = p.get_constant("thermal.cp.vapor")
        cp_h2 = p.get_constant("thermal.cp.h2")
        cp_o2 = p.get_constant("thermal.cp.o2")
        cp_n2 = p.get_constant("thermal.cp.n2")
        l_fus_ref = p.get_constant("thermal.latent.fusion_ref")
        l_vap_ref = p.get_constant("thermal.latent.vaporization_ref")

        unpacked = reg.unpack_x(x)
        T_arr = unpacked["T"] if self.thermal_coupled else np.full(s.n_cells, t_init)

        def _sum_field(name: str) -> float:
            fs = reg.diff_fields[name]
            return float(np.sum(dx[fs.cell_indices] * unpacked[name]))

        water_total = (
            _sum_field("q_n")
            + _sum_field("q_f")
            + _sum_field("q_v")
            + _sum_field("q_l")
            + _sum_field("q_i")
        )
        h2_total = _sum_field("q_h2")
        o2_total = _sum_field("q_o2")
        n2_total = _sum_field("q_n2")

        # Total stored enthalpy H [J/m^2]
        h_total = float(np.sum(dx * s.rho_cp_dry * (T_arr - T_MELT_WATER)))
        for name, phase_key in (
            ("q_n", "n"),
            ("q_f", "f"),
            ("q_v", "v"),
            ("q_l", "l"),
            ("q_i", "i"),
        ):
            fs = reg.diff_fields[name]
            t_sub = T_arr[fs.cell_indices]
            hw = molar_enthalpies_water(
                t_sub,
                cp_liquid=cp_l,
                cp_ice=cp_i,
                cp_vapor=cp_v,
                l_fus_ref=l_fus_ref,
                l_vap_ref=l_vap_ref,
            )
            h_total += float(np.sum(dx[fs.cell_indices] * unpacked[name] * hw[phase_key]))

        for name, mol_m, cp_g in (
            ("q_h2", M_H2, cp_h2),
            ("q_o2", M_O2, cp_o2),
            ("q_n2", M_N2, cp_n2),
        ):
            fs = reg.diff_fields[name]
            t_sub = T_arr[fs.cell_indices]
            h_total += float(
                np.sum(
                    dx[fs.cell_indices] * unpacked[name] * (mol_m * cp_g * (t_sub - T_MELT_WATER))
                )
            )

        return {
            "water_mol_per_m2": water_total,
            "h2_mol_per_m2": h2_total,
            "o2_mol_per_m2": o2_total,
            "n2_mol_per_m2": n2_total,
            "enthalpy_j_per_m2": h_total,
        }
