# Changelog

All notable changes to `pemfrost` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.5] - 2026-12-28

### Fixed

- **Picard failed-refinement micro-call attribution (`pemfrost.bridge.online_coupler`)**:
  - Recorded each refined Picard candidate's microscale feedback evaluation
    count and added the winning candidate's count to
    `n_failed_refinement_updates` whenever post-refinement terminal-endpoint
    guard validation rejects that candidate (while keeping explicit-mode
    `n_failed_refinement_updates == 0` and avoiding double-counting with
    in-refinement exceptions).

### Documentation

- Updated `README.md` version strings to `v0.2.5` and clarified that
  `RunManifest.config_hash` hashes the listed deterministic configuration
  fields (custom `CallableProtocol` closures capturing different parameters
  should provide a parameterized `label` to distinguish runs).

## [0.2.4] - 2026-12-28

### Fixed

- **Refined terminal-endpoint event guard validation (`pemfrost.macro.solver`, `pemfrost.bridge.online_coupler`)**:
  - Verified finiteness of all terminal event indicators on the selected
    refined terminal state before committing history, budgets, or physical
    termination across `MacroSolver`, `picard_tight`, and `explicit_event`;
    non-finite endpoint guards now back off `dt` or terminate cleanly with
    `numerical_failure` while preserving the last valid left state and budget.
- **Component-accurate closure fingerprint scope (`pemfrost.macro.solver`)**:
  - Assembled `fingerprint_scope` strictly from present components (`metadata`,
    `tables` only when embedded tables exist, and scalar probe status).
- **Deterministic callable protocol description and scoped `config_hash` (`pemfrost.macro.protocols`, `pemfrost.macro.solver`)**:
  - Overrode `CallableProtocol.description()` to use an optional `label` or
    callable `__qualname__` instead of object memory addresses.
  - Folded `model_protocol`, `protocol`, and online coupling input configuration
    (`online_coupling`, `micro_geometry_hash`, `micro_seed`, excluding runtime
    counters) into `RunManifest.config_hash`.

## [0.2.3] - 2026-12-28

### Fixed

- **Exhaustive initial-state terminal event checking (`pemfrost.macro.solver`, `pemfrost.bridge.online_coupler`)**:
  - Evaluated all terminal event indicators at `t = 0` before selecting the
    first violated finite event, so non-finite (`NaN`/`±inf`) terminal
    indicators always classify as `numerical_failure` regardless of event
    registration order.
- **Fault-isolated custom closure probing (`pemfrost.macro.solver`)**:
  - Isolated each scalar probe point in `_fingerprint_cathode_closures` so a
    domain error on one probe does not discard valid earlier probe values,
    recorded `probe_succeeded` and `probe_total`, and distinguished
    `"probe_only"`, `"probe_partial"`, and `"probe_failed"` scopes.
- **Unified failed-refinement telemetry (`pemfrost.bridge.online_coupler`)**:
  - Incremented `n_failed_refinements` on failed frozen-parameter event
    refinements in `explicit_event` mode as well as `picard_tight` mode
    (while keeping `n_failed_refinement_updates == 0` for explicit mode).
- **Explicit capillary provenance metadata (`pemfrost.bridge.upscaling`)**:
  - Recorded `include_capillary` and `capillary_exported` explicitly in
    `_pemfrost_closure_metadata` returned by `to_macro_closures`.

## [0.2.2] - 2026-12-27

### Added

- **Initial-state event checking and piecewise protocol breakpoints (`pemfrost.macro.solver`, `pemfrost.bridge.online_coupler`)**:
  - Evaluated terminal event indicators immediately after consistent algebraic
    initialization at `t = 0` so initial-state violations terminate cleanly at
    `t = 0.0` instead of stepping over them.
  - Added interior `PiecewiseProfile.times_s` knots as mandatory stepping
    breakpoints in both `MacroSolver.solve` and `OnlineMacroMicroCoupler.run`
    so transient piecewise excursions are not stepped over.
- **Built-in closure provenance metadata (`pemfrost.bridge.upscaling`, `pemfrost.macro.solver`)**:
  - Attached explicit `_pemfrost_closure_metadata` (including
    `ecsa_liquid_weight`, `diffusivity_mode`, floors, and table digest) onto
    closures produced by `to_macro_closures`.
  - Expanded `_fingerprint_cathode_closures` to hash closure metadata and
    multi-point `(eps, s_l, s_i)` probes (including non-zero `s_l`) and record
    `"fingerprint_scope"` (`"metadata+tables+probes"` vs. `"probe_only"`).
- **Failed-refinement attempt counter (`pemfrost.bridge.online_coupler`)**:
  - Added `n_failed_refinements` to `OnlineCoupledResult` and `RunManifest`
    closures to distinguish failed event-refinement attempts from
    `n_failed_refinement_updates` (micro feedback evaluations consumed during
    failed refinements).

## [0.2.1] - 2026-12-27

### Added

- **Per-slice localized parity mode (`pemfrost.bridge.online_coupler`)**:
  - Added `localize_cl_slices: bool = False` to `OnlineCouplingConfig` to
    evaluate each cathode CL slice on a replicated uniform CL saturation state
    while retaining identical dry baselines, Pt weights, and online MPL
    feedback, enabling exact uniform-state parity checks and pure isolation of
    nonlocal through-plane shadowing.
- **Mesh and scoped-closure manifest fingerprinting (`pemfrost.macro`)**:
  - Added `LayerStack.geometry_hash()` and recorded `stack_n_cells`,
    `stack_geometry_hash`, and `cathode_cl_mpl_closures` digests inside
    `RunManifest.closures` and `RunManifest.config_hash`.
- **Step-backoff and refinement-retry telemetry (`pemfrost.bridge.online_coupler`)**:
  - Added `n_step_backoffs` (covering both `explicit_event` and `picard_tight`)
    and `n_failed_refinement_updates` to `OnlineCoupledResult`.

### Fixed

- **Post-sync event detection in explicit online coupling (`pemfrost.bridge.online_coupler`)**:
  - Re-evaluated terminal event indicators after post-step microscale feedback
    updates and algebraic re-initialization in `explicit_event` mode so voltage
    cutoffs triggered across the algebraic sync step are captured immediately
    instead of being missed.
- **Non-finite event indicator guard (`pemfrost.macro.solver`, `pemfrost.bridge.online_coupler`)**:
  - Validated finiteness of every evaluated event indicator during stepping and
    event refinement so `NaN`/`Inf` indicators raise `SolverConvergenceError`
    rather than allowing later events to win silently.
- **Exact micro-evaluation telemetry accounting (`pemfrost.bridge.online_coupler`)**:
  - Counted all `evaluate_micro_feedback` invocations during `run()` directly at
    entry (excluding post-run snapshot captures), ensuring failed coupled
    event-refinement retries are included in `n_micro_updates`.
- **Strict disjoint pore-slice mapping (`pemfrost.bridge.online_coupler`)**:
  - Replaced silent nearest-pore borrowing for empty fine-grid slices in
    `build_spatial_slice_map` with an explicit `ParameterError`, guaranteeing
    disjoint pore ownership and exact global projection mass auditing.

## [0.2.0] - 2026-12-27

### Added

- **Provenance and cross-scale parity controls**:
  - Added deterministic package `source_hash` (SHA-256 over package modules) to
    `RunManifest`.
  - Added optional `d_mol_o2_fn` injection across `pemfrost.micro.transport`,
    `run_mode_a_sweep`, and `OnlineMacroMicroCoupler` so microscale and
    macroscale solvers share the exact same molecular O₂ diffusivity closure.
  - Added optional `cathode_cl_mpl_closures` scoping in `MacroModel` and
    `solve_macro` so offline pore-network closures can target cathode CL/MPL
    cells identically to online coupling without modifying anode or GDL layers.
  - Added optional `frozen_mpl_network` / per-edge deterministic throat radius
    helpers for paired CL topology studies at fixed MPL structure.

### Fixed

- **Joint event-coupled Picard refinement (`pemfrost.bridge.online_coupler`)**:
  - Re-solves the in-step Picard fixed point at every candidate event time
    during root refinement so terminal states satisfy both the event bracket
    and the coupling tolerance, aligning terminal history and micro snapshots.
- **Non-silent event refinement and ordering (`pemfrost.macro.solver`, `pemfrost.bridge.online_coupler`)**:
  - Removed silent fallback to the unrefined full-step endpoint when event
    bisection encounters a solver exception; failures now trigger adaptive
    step-size backoff and return `numerical_failure` when unrecoverable,
    preventing multi-event ordering inversions.
- **Unified reference-state enthalpy for vapor product water (`pemfrost.macro.model`)**:
  - Evaluated ORR product-water enthalpy at the unified liquid-water reference
    state matching $E_{\text{rev}}$ and $\dot{q}_{\text{rev}}$, ensuring direct
    vapor injection ($w_v > 0$) deducts the exact latent heat of vaporization
    in the temperature DAE without double-counting upon condensation.
- **Mass-conserving pore-scale projection and audited snapshot residuals (`pemfrost.bridge.online_coupler`)**:
  - Converted Gibbs–Thomson unfrozen pore-ice excess to supercooled liquid
    using exact water mass conservation ($\rho_i / \rho_l$) and recorded
    measured projection mass residuals in `capture_micro_snapshot` instead of
    placeholder zeros.

## [0.1.0] - 2026-12-24

### Added

- **Core infrastructure (`pemfrost.core`)**:
  - Pure-SI schema-validated `ParameterSet` supporting four uniform input forms:
    scalar constants, named registered correlations, user callables built on
    `pemfrost.core.ops`, and tabulated curves (`Tabulated1D` PCHIP/cubic/linear
    and `Tabulated2D` bicubic/bilinear) shared across NumPy and CasADi backends.
  - Dual-backend smooth math operators (`pemfrost.core.ops`), correlation and
    preset registries, typed exception hierarchy, and deterministic `RunManifest`
    provenance tracking with SHA-256 configuration and output digests.
- **Shared constitutive physics library (`pemfrost.physics`)**:
  - Directed, water-conserving multiphase `PhaseChangeGraph` with
    Gibbs–Thomson pore freezing-point depression, smooth equilibrium gate,
    metastable supercooling trigger, and heterogeneous classical nucleation
    theory (CNT) kinetics.
  - Thermodynamically consistent Kirchhoff latent heats and molar enthalpies
    alongside dual Murphy–Koop liquid/ice and polynomial saturation vapor
    pressures.
  - Gas binary diffusivities (power-law and Fuller–Schettler–Giddings),
    Bosanquet/Knudsen and percolation effective diffusivity closures,
    Vogel–Fulcher–Tammann supercooled water viscosity, Leverett-J and
    van Genuchten capillary pressure curves, and C²-regularized and literal
    ionomer water transport correlations.
  - Symmetric/asymmetric Butler–Volmer, Tafel, and spherical-agglomerate ORR
    kinetics, local Pt-surface series O₂ resistance (ionomer + solid-ice film),
    linear and Kirchhoff reversible cell potentials, decoupled ECSA ice
    deactivation models, and dry/volume-mixture thermal conductivities.
- **Immutable literature and calibrated presets (`pemfrost.presets`)**:
  - Direct-prediction presets (`standard`, `standard_literal`, `huo2019`,
    `huo2019_literal`, `tajiri2007_supercooled`) and transparently documented
    calibrated presets (`standard_calibrated`, `tajiri2007_minus20c_calibrated`)
    recording fitted degrees of freedom and validity ranges.
- **1D through-plane MEA cold-start DAE model (`pemfrost.macro`)**:
  - Graded 11-layer `LayerStack`, monolithic CasADi AD + SUNDIALS IDAS solver
    (`MacroModel`, `MacroSolver`, `solve_macro`), Darcy gas pressure venting,
    continuous capillary liquid flux, and energy-conservative implicit
    chain-rule temperature integration.
  - Operating load protocols (`ConstantCurrent`, `ConstantVoltage`,
    `ConstantPower`, `PiecewiseProfile`, `CallableProtocol`) and explicitly
    classified termination events and domain guards (`physical`, `domain_guard`,
    `numerical`).
- **3D T2 pore-network microscale model (`pemfrost.micro`)**:
  - Pure-SI layered CL and CL+MPL network generator with agglomerate-backbone
    bimodal topology (`build_cl_standard`, `build_cl_mpl_composite`).
  - Quasi-static chain (`run_mode_a_sweep`): Washburn and Purcell capillary
    invasion percolation, exact mass-conserving 8.7% freezing volume expansion,
    dead-cluster percolation pruning with three-state pore accessibility
    (`ACCESSIBLE`, `PLUGGED`, `INACCESSIBLE`), Bosanquet and restricted
    configurational O₂ transport, and three-mechanism Pt deactivation analysis.
  - Transient dynamic pore-network solver (`run_dynamic_pnm`) with per-pore
    water inventories, Hagen–Poiseuille supercooled capillary flow, implicit
    vapor diffusion, coupled O₂ reaction–diffusion, and ParaView `.vtp` export.
- **Multiscale coupling (`pemfrost.bridge`)**:
  - Offline microscale-to-macroscale homogenization (`EffectivePropertyTable`
    with PAVA isotonic monotone projection, multi-realization statistics,
    SHA-256 JSON persistence, and C¹/C² PCHIP macro closure export).
  - Online two-way in-time-step coupling (`OnlineMacroMicroCoupler` and
    `run_online_coupled_cold_start`) supporting explicit event-triggered and
    in-step Picard iteration modes with Dirichlet-energy slice diffusivity
    decomposition.
- **Diagnostics, benchmarks, visualization, and packaging metadata**:
  - Water, gas-species, charge, and energy conservation auditing
    (`audit_conservation`, `format_budget_table`), pre-integration
    smoothness/monotonicity linting (`lint_model`), and pore-network auditing
    (`audit_network`).
  - Digitized Huo (2019) / Tajiri (2007) cold-start reference curves, controlled
    7-case mechanism ablation suite, spatial grid-convergence study, and
    publication-style 2D/3D tube visualizations (`pemfrost.viz`).
  - Software citation metadata (`CITATION.cff`), curated repository
    bibliography (`docs/references.bib`), project URLs in `pyproject.toml`,
    and runnable quickstart and study scripts under `examples/`.

### Fixed

- Decoupled thermodynamic ice melting from the primary freezing nucleation
  barrier so existing ice remains stable in metastable supercooled regimes.
- Added adaptive sub-stepping for `t_eval_s`, physically scaled absolute
  tolerances, pore-overflow guards, and synchronized energy-budget accounting
  in `MacroSolver`, preserving the final accepted state on solver failure.
- Enforced non-silent Picard convergence/backoff handling, exact Dirichlet
  energy slice diffusivity decomposition, layered saturation overflow
  resilience, and REV-aware capillary closure export in `pemfrost.bridge`.
- Delegated `cathode_match` anode water-vapor diffusivity to active cathode
  overrides and aligned `huo2019` direct-prediction presets with documented
  paper corrections and anode vapor transport.
- Enforced 100% AST docstring coverage and Sphinx/Napoleon syntax hygiene
  across all public modules, classes, methods, and functions.

[Unreleased]: https://github.com/JayWillow0/pemfrost/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/JayWillow0/pemfrost/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/JayWillow0/pemfrost/commits/v0.1.0
