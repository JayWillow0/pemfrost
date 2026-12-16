# pemfrost

Open-source, extensible Python framework for simulating Proton Exchange Membrane
Fuel Cell (PEMFC) sub-zero **cold start** across two parameter-sharing scales:

- `pemfrost.macro` — 1D through-plane MEA transient cold-start model solved as
  a monolithic stiff DAE with CasADi + SUNDIALS IDAS.
- `pemfrost.micro` — 3D T2 catalyst-layer / MPL pore-network model for
  capillary water invasion, supercooled freezing with volume expansion,
  percolation ice blockage, Bosanquet oxygen transport, and Pt active-site
  deactivation.
- `pemfrost.bridge` — one-way microscale-to-macroscale effective-property
  homogenization and smooth CasADi-compatible closure export (`EffectivePropertyTable`
  and `Tabulated1D` surrogates).

## Design principles

- **Pure SI internally**: m, s, kg, mol, K, Pa, A, V, J, W.
- **Write physics once**: `pemfrost.physics` closures use `pemfrost.core.ops`
  and run on both NumPy arrays and CasADi symbolic expressions.
- **Conservation audited by default**: water, gas species, charge, and energy
  budgets are computed and attached to every macro run; freezing mass and
  network oxygen flux conservation are audited in micro runs.
- **No silent clipping or fallback**: typed exceptions and explicit
  `physical` / `domain_guard` / `numerical` termination classifications.
- **Direct prediction vs calibration**: literature presets keep published values;
  calibrated presets are separate, named, and document fitted degrees of freedom.

## Installation (development)

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e ".[all,dev]"
```

Base installation (`pip install -e .`) requires only NumPy and SciPy.

## Verification

```bash
.venv/bin/ruff format --check src tests
.venv/bin/ruff check src tests
.venv/bin/mypy src/pemfrost/core src/pemfrost/physics
.venv/bin/pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
