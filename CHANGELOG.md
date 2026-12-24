# Changelog

All notable changes to `pemfrost` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/JayWillow0/pemfrost/commits/main
