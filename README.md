# pemfrost

[![CI](https://github.com/JayWillow0/pemfrost/actions/workflows/ci.yml/badge.svg)](https://github.com/JayWillow0/pemfrost/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Website & Docs](https://img.shields.io/badge/docs-pemfrost--site-0b7285.svg)](https://jaywillow0.github.io/pemfrost-site/)

**Website & Documentation**: [jaywillow0.github.io/pemfrost-site](https://jaywillow0.github.io/pemfrost-site/) — bilingual guides, case gallery, and [API reference](https://jaywillow0.github.io/pemfrost-site/api/).

Open-source, extensible Python framework for simulating the sub-zero **cold start**
of proton exchange membrane fuel cells (PEMFCs). It couples two independent scales
that share one set of physical closures, so every constitutive law stays
inspectable, citable and replaceable:

- `pemfrost.macro` — 1D through-plane MEA transient cold-start model, solved as a
  monolithic stiff DAE with CasADi and SUNDIALS IDAS.
- `pemfrost.micro` — 3D T2 pore-network model of the catalyst layer (CL) and
  microporous layer (MPL): capillary water invasion, supercooled freezing with
  volume expansion, percolation ice blockage, oxygen transport and Pt active-site
  deactivation.
- `pemfrost.bridge` — connects the two scales, either offline by homogenizing
  pore-network results into smooth macro-scale closures, or online by two-way
  coupling inside one cold-start run.

![pemfrost architecture](docs/source/_static/pemfrost_architecture.jpeg)

`pemfrost` is currently in alpha (`0.1.0.dev0`). Install it from source as
described below.

## Design principles

- **Pure SI internally**: m, s, kg, mol, K, Pa, A, V, J, W. Units are converted
  only at input and output boundaries, and the conversion is explicit.
- **Write physics once**: `pemfrost.physics` closures use `pemfrost.core.ops` and
  run on both NumPy arrays and CasADi symbolic expressions.
- **Conservation audited by default**: water, gas species, charge and energy
  budgets are computed for every macro run; freezing mass and network oxygen flux
  are audited in micro runs.
- **No silent clipping or fallback**: typed exceptions, and every termination is
  classified as `physical`, `domain_guard` or `numerical`.
- **Direct prediction vs calibration**: literature presets adopt published
  physical and geometric parameters while explicitly documenting 1D boundary
  assumptions and any unreported or adjusted parameter values in preset
  metadata; calibrated presets are kept separate and record their fitted
  degrees of freedom.
- **Reproducible runs**: every result carries a `RunManifest` with the model
  protocol id, the resolved parameters and their sources, configuration and source
  hashes, and dependency versions.

## Packages

| Package | Extra | Contents |
| --- | --- | --- |
| `pemfrost.core` | — | SI parameter schema, registries, tabulated curves, run manifest, typed exceptions, NumPy/CasADi `ops` layer |
| `pemfrost.physics` | — | Pointwise closures: phase change, thermodynamics, transport, electrochemistry, thermal |
| `pemfrost.presets` | — | Named, versioned parameter presets |
| `pemfrost.micro` | — | 3D T2 network generator, quasi-static sweeps, transient dynamic pore network, VTP export |
| `pemfrost.diagnostics` | — | Conservation audit, smoothness linter, network audit |
| `pemfrost.macro` | `macro` | 1D MEA cold-start DAE, IDAS solver, load protocols, termination events |
| `pemfrost.benchmarks` | `macro` | Digitized literature curves, ablation suite, grid-convergence study |
| `pemfrost.bridge` | `macro` | Offline homogenization and online two-way coupling |
| `pemfrost.viz` | `viz` | Publication-style 2D figures and 3D tube rendering |

The `Extra` column names the install extra needed to *run* the package; see
[Installation](#installation). Importing any package works without its extra.

## Getting the code

```bash
git clone https://github.com/JayWillow0/pemfrost.git
cd pemfrost
```

You can also clone over SSH (`git@github.com:JayWillow0/pemfrost.git`). There
are no submodules or Git LFS files.

## Prerequisites

| Tool | Version | Check |
| --- | --- | --- |
| Python | 3.11 or newer; 3.11 is the development baseline | `python3.11 --version` |
| Git | any recent release | `git --version` |

Python 3.11 is the minimum because `pemfrost` declares `requires-python = ">=3.11"`,
and `pip` refuses older interpreters. On macOS, `brew install python@3.11` provides
it. No compiler is needed: every dependency, including CasADi and VTK, is published
as a prebuilt wheel.

## Installation

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[all,dev]"
.venv/bin/python -c "import pemfrost; print(pemfrost.__version__)"
```

The last command prints `0.1.0.dev0`. All commands in this README run from the
clone root.

| Extra | Installs | Needed for |
| --- | --- | --- |
| *(none)* | NumPy, SciPy | `core`, `physics`, `presets`, `micro`, `diagnostics` |
| `macro` | CasADi | `macro`, `benchmarks`, `bridge` |
| `micro` | NetworkX | declared for `micro`; the base install already runs it |
| `viz` | Matplotlib, PyVista | `viz` and the figure examples |
| `docs` | Sphinx toolchain | optional Sphinx documentation build |
| `dev` | pytest, Ruff, mypy | tests and static checks |
| `all` | `macro`, `micro`, `viz` | everything except `docs` and `dev` |

## Quick start

Save a snippet to a file and run it with `.venv/bin/python <file>`.

### 1. Pore-network sweep (base install, about 1 s)

```python
from pemfrost.diagnostics import audit_network
from pemfrost.micro import build_cl_mpl_composite, run_mode_a_sweep

net = build_cl_mpl_composite(n_pores_cl=1200, n_pores_mpl=1800, seed=42)
print("network audit ok:", audit_network(net).ok)

# Quasi-static chain at -10 degC: invasion -> freezing -> O2 transport -> Pt activity
sweep = run_mode_a_sweep(net, sat_levels=(0.0, 0.1, 0.2, 0.3), temperature_k=263.15)
for p in sweep.points:
    print(
        f"ice={p.ice_saturation_cl:.3f}  D_eff/D0={p.relative_diffusivity_z:.4f}"
        f"  Pt_active={p.active_pt_ratio:.3f}"
    )
```

Output:

```text
network audit ok: True
ice=0.000  D_eff/D0=0.0245  Pt_active=1.000
ice=0.388  D_eff/D0=0.0127  Pt_active=0.615
ice=0.777  D_eff/D0=0.0004  Pt_active=0.236
ice=0.986  D_eff/D0=0.0000  Pt_active=0.016
```

Each line reports the CL ice saturation, the through-plane effective O₂ diffusivity
relative to the molecular value, and the fraction of Pt sites still active.

### 2. 1D MEA cold start (`macro` extra, about 2 s)

```python
from pemfrost.diagnostics import format_budget_table
from pemfrost.macro import solve_macro

# -20 degC, 1000 A/m^2, membrane water content lambda = 6
res = solve_macro(
    "tajiri2007_supercooled",
    t_end_s=30.0,
    overrides={"macro.t_init": 253.15, "macro.t_ambient": 253.15, "macro.lambda_init": 6.0},
)
term = res.termination
print(f"{term.status} ({term.classification}) at t = {term.time_s:.2f} s")
v = res.scalars["voltage_v"]
print(f"voltage: {v[0]:.4f} V -> {v[-1]:.4f} V")
print(format_budget_table(res.budget))
```

Output (residual digits vary slightly between runs):

```text
event:voltage_cutoff (physical) at t = 27.38 s
voltage: 0.7562 V -> 0.3000 V
| Quantity | Relative Residual |
|---|---|
| Total water (5 phases) | `1.741e-12` |
| Total energy (enthalpy) | `2.431e-11` |
| Charge (anode vs cathode) | `1.932e-12` |
| Gas species `h2` | `4.200e-09` |
| Gas species `n2` | `2.564e-09` |
| Gas species `o2` | `2.472e-09` |
```

The run stops at the 0.3 V voltage-cutoff event, classified `physical`. `res`
holds the saved `times_s`, per-cell `fields`, `scalars`, the `budget`, the
`manifest` and the `termination` record.

> [!NOTE]
> SUNDIALS IDAS may print messages such as
> `Newton/Linesearch algorithm failed to converge` to stderr during a run. They
> are numerical step-control diagnostics. Read the real stop reason from
> `res.termination.classification`, which is `physical`, `domain_guard` or
> `numerical`.

### 3. Online two-way coupling

```bash
.venv/bin/python examples/online_coupled_cold_start.py
```

This compares four coupling levels in one benchmark case: the uncoupled macro
model, the offline bridge, online event-triggered coupling, and online in-step
Picard coupling. To script it yourself, use
`pemfrost.bridge.run_online_coupled_cold_start` with an `OnlineCouplingConfig`.

## Examples

Each script in `examples/` is runnable from the clone root:

```bash
.venv/bin/python examples/macro_cold_start_ablation.py
```

| Script | What it shows | Output under `runs/` | Runtime* |
| --- | --- | --- | --- |
| `quickstart_custom_diffusivity.py` | Four-form `ParameterSet`, custom `ops`-based diffusivity, `@register_correlation`, and `lint_model` smoothness checks | — (console) | < 1 s |
| `quickstart_solver_and_results.py` | `ConstantCurrent` / `PiecewiseProfile`, `SolverOptions`, `EventSpec`, field extraction, and `format_budget_table` conservation audit | — (console) | ≈ 2 s |
| `macro_cold_start_ablation.py` | Lints five presets, then runs one cold start, the 7-case mechanism ablation suite and a grid-convergence study | — (console) | ≈ 16 s |
| `bridge_micro_to_macro.py` | Offline bridge end to end: homogenize, save and reload the JSON table, export closures, compare baseline and bridged runs | `bridge/cl_mpl_effective_props.json` | ≈ 4 s |
| `online_coupled_cold_start.py` | Uncoupled, offline-bridged, online explicit and online Picard cold starts | `viz/07_online_coupled_comparison.png`, `viz/08_online_coupled_micro_evolution.png`, metrics & audit CSVs, VTP | ≈ 20 s |
| `plot_macro_tajiri_comparison.py` | Voltage trajectories against the digitized Huo (2019) and Tajiri (2007) curves, with an RMSE table | `viz/06_macro_huo_tajiri_comparison.png`, metrics CSV | ≈ 21 s |
| `render_micro_pyvista.py` | Quasi-static CL+MPL sweep rendered as 3D tubes | `viz/01_cl_mpl_cross_section_evolution.png`, `viz/02_cl_mpl_3d_tubes.png`, `viz/03_mode_a_mechanistic_curves.png`, `viz/cl_mpl_s016.vtp` | ≈ 5 s |
| `render_micro_dynamic.py` | Transient dynamic pore-network cold start and its evolution figure | `viz/04_dynamic_cl_mpl_evolution.png`, `viz/05_dynamic_mechanistic_curves.png`, `viz/cl_mpl_dynamic_final.vtp` | ≈ 4 s |
| `micro_cl_mpl_sweep.py` | 10 000-pore CL+MPL quasi-static sweep and a contact-angle sensitivity study | `micro_cl_mpl_s04.vtp` | ≈ 47 s |
| `plot_verification_and_scaling.py` | Grid convergence, pore-count scaling, conservation residuals and wall time | `viz/09_verification_and_scaling.png`, metrics CSV | sweep |
| `plot_macro_physics_ablation.py` | Effect of the nucleation, gas-transport, product-water and thermal closures | `viz/11_macro_physics_ablation.png`, metrics CSV | sweep |
| `plot_coupled_microstructure_design.py` | Coordination-number, porosity, topology and load maps from online coupling | `viz/10_coupled_microstructure_design.png`, metrics CSV | sweep |
| `plot_coupling_convergence.py` | Coupling time-step convergence and cost-accuracy trade-off | `viz/12_coupling_convergence.png`, metrics CSV | sweep |
| `plot_offline_vs_online_divergence.py` | Where an offline lookup table departs from online coupling | `viz/13_offline_vs_online_divergence.png`, metrics & slice-audit CSVs | sweep |

\* Wall time measured once on an Apple Silicon machine; treat it as an order of
magnitude. Scripts marked *sweep* run many simulations and take longer.

The plotting and rendering scripts take `--out <dir>` (default `runs/viz`) and
`--pdf` / `--svg` to add editable vector output. `runs/` is not tracked by git.

> [!TIP]
> 3D rendering uses an off-screen VTK window. On a headless Linux machine, run the
> rendering scripts inside a virtual display such as `xvfb-run`.

## Verification

```bash
.venv/bin/ruff format --check src tests
.venv/bin/ruff check src tests
.venv/bin/mypy src/pemfrost/core src/pemfrost/physics
.venv/bin/pytest -q
```

The full test suite runs in about one minute. Use `-m "not slow"` to skip the
10 000-pore benchmarks during rapid iteration, or `-m slow` to run only those
benchmarks.

| Directory | Tests |
| --- | --- |
| `tests/unit/` | Single correlations, operators, data structures and repository hygiene |
| `tests/conservation/` | Discrete identities and budgets |
| `tests/verification/` | Grid convergence, event classification and mechanistic sensitivity checks |
| `tests/adversarial/` | Bypass attempts against each fix |

To build a wheel locally:

```bash
.venv/bin/python -m pip wheel --no-deps -w dist .
```

## Presets

List the macro presets with `pemfrost.presets.list_presets()`. The two micro
presets are added to the list once `pemfrost.micro` is imported. Load a preset
with `load_preset(name)`, or pass its name to `solve_macro`.

| Preset | Type | Description |
| --- | --- | --- |
| `standard` | direct prediction | General 1D cold-start baseline (Jiao & Li 2009 / Motupally 2000 lineage) with C²-regularized ionomer diffusivity |
| `standard_literal` | direct prediction | Same baseline with the literal discontinuous two-branch ionomer diffusivity |
| `huo2019` | direct prediction | Huo et al. (2019) parameter set with C²-blended ionomer diffusivity |
| `huo2019_literal` | direct prediction | Huo et al. (2019) parameter set with the exact discontinuous four-branch correlation |
| `tajiri2007_supercooled` | direct prediction | Darcy gas pressure, dual Murphy–Koop saturation pressures, Robin vapor boundary conditions and a supercooling trigger |
| `standard_calibrated`, `huo2019_calibrated` | calibrated (3 degrees of freedom) | Same preset (legacy alias): fitted to Tajiri et al. (2007) Fig. 4 (−10 °C, default MEA stack) on `electrochem.cathode.a_j0_ref`, `electrochem.contact_resistance`, `electrochem.ecsa.beta_ice` |
| `tajiri2007_minus20c_calibrated` | calibrated (2 degrees of freedom) | Fitted at −20 °C on the Huo (2019) Table 1 MEA stack against Tajiri et al. (2007) Fig. 3 & Fig. 9: `electrochem.cathode.alpha`, `electrochem.cathode.a_j0_ref` |
| `cl_standard`, `cl_mpl_composite` | micro | 2 000-pore CL and 10 000-pore CL+MPL networks |

## Literature benchmarks

- Huo, S., Jiao, K., Park, J. W. (2019). On the water transport behavior and phase
  transition mechanisms in cold start operation of PEM fuel cell. *Applied Energy*
  233–234, 776–788. <https://doi.org/10.1016/j.apenergy.2018.10.068> — parameter
  source of the `huo2019` presets and of the digitized Fig. 4a / 5a voltage curves.
- Tajiri, K., Tabuchi, Y., Kagami, F., Takahashi, S., Yoshizawa, K., Wang, C.-Y.
  (2007). Effects of operating and design parameters on PEFC cold start.
  *Journal of Power Sources* 165, 279–286.
  <https://doi.org/10.1016/j.jpowsour.2006.12.017> — −20 °C experimental voltage
  curves (Fig. 9).
- Ye et al. (2019). Pore network modeling of catalyst deactivation by coking, from
  single site to particle, during propane dehydrogenation. *AIChE Journal* 65(1),
  140–150. <https://doi.org/10.1002/aic.16410> — accessible / plugged /
  inaccessible pore classification and Pt site deactivation, adapted to CL ice.

The reference voltage curves in `pemfrost.benchmarks` are digitized from published
figures with an estimated reading uncertainty. They are not the original authors'
data.

## Scope and known limits

- The macro model is 1D through-plane. There are no 2D/3D macroscale models,
  channel CFD, or stack and system models.
- Direct-prediction presets follow published physical and geometric parameters
  as closely as possible, but exact agreement with literature voltage curves
  is not expected because some sub-model parameters (such as sub-zero ORR
  kinetic constants), 1D channel boundary treatments, and closure details cannot
  be matched identically across independent implementations. These parameter
  assumptions are documented in preset metadata, and
  `examples/plot_macro_tajiri_comparison.py` reports the comparison table
  alongside the calibrated preset.
- A single run does not prove spatial convergence: `res.convergence` is
  `not_established_by_single_run`. Use `run_grid_convergence_study()`.
- Results from different model protocols (`res.manifest.model_protocol`) must not
  be mixed in one figure without labelling.

## Contributing

Report bugs and request features in
[GitHub Issues](https://github.com/JayWillow0/pemfrost/issues). Follow these
conventions when contributing:

- Write code, comments, docstrings, documentation and commit messages in English.
- Compute in pure SI. Convert units only at input and output boundaries, and say so.
- Test new physics against a value from its source. Give conservation-relevant code
  a discrete identity test.
- Raise typed exceptions. Never clip a state or fall back silently.
- Closures used inside the DAE must be C¹-smooth. Literal discontinuous forms from
  papers are non-default options that the linter flags.
- `pemfrost.macro` and `pemfrost.micro` never import each other; only
  `pemfrost.bridge` imports both. `pemfrost.physics` functions are pointwise and
  know nothing about meshes or networks.
- Leave no hardcoded absolute paths and no references to internal planning
  documents. `tests/unit/test_hygiene.py` enforces both.

Open pull requests from a feature branch against `main`. Use Conventional Commit
prefixes (`feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`,
`chore`) and keep one concern per commit.

## Citation

If you use `pemfrost` in academic work, please cite it using GitHub's **Cite this
repository** button or the metadata in [CITATION.cff](CITATION.cff). Literature
sources for all implemented physical correlations are collected in
[docs/references.bib](docs/references.bib).

## License

MIT — see [LICENSE](LICENSE). The license covers the code only. Literature
methods, data and figures remain with their authors and publishers.
