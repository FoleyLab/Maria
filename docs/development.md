# Development

## Package layout

```
src/maria/
  config.py         CQEDConfig: cavity and electronic-structure settings
  calculator.py     CQEDCalculator: the user-facing facade
  analysis.py       Mulliken populations from converged AO densities
  scf/              restricted (QED-RHF/RKS) and unrestricted (QED-UHF/UKS) SCF
  gradients/        analytic nuclear gradients
  sapt/             QED-SAPT0 driver, DSE integral contexts, results
  response/         QED-CIS and the Davidson solver
  dynamics/         BFGS optimization, velocity-Verlet MD, observables
  utils/            constants, geometry parsing, output control
  correlated/       reserved for QED-FCI/CASCI/CASSCF (see below)
tests/              pytest suite and reference data
examples/           runnable scripts, grouped by method
docs/               this documentation (Sphinx + MyST)
```

Every module ported from cqed-scf starts with a comment naming its original
path.

## Development to-dos

- [ ] **Centralize physical constants and unit conversions.** Collect the
  constants in `maria.utils.helpers` and the Hartree-to-wavenumber conversion
  in a dedicated Maria module. Keep existing imports working and verify
  harmonic and DVR frequencies against Psi4.
- [ ] **Design a shared molecule class.** Explore a `maria.geometry(...)`
  constructor modeled on `psi4.geometry()`. Give single-point energies,
  gradients, Hessians, DVR scans, and geometry optimization one way to
  update coordinates while preserving atom order, units, charge,
  multiplicity, and the laboratory frame relative to the cavity.

## Writing examples

Follow the [example style guide](examples.md#writing-examples) for scripts
and notebooks. It covers the public API, standalone execution, comments
and scientific checks.

## Running the tests

```bash
pytest -m "not slow"   # fast suite, a few minutes
pytest                 # everything, including DF, large-basis and finite-difference tests
pytest tests/test_qedsapt0_driver.py   # one file
```

Tests that need reference data read it from `tests/data/` and
`tests/reference/`. Continuous integration runs the fast suite on every push
and pull request (`.github/workflows/tests.yml`).

## Building the documentation

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

Psi4 is mocked during the docs build, so it is not needed.

## Adding correlated methods and compiled code

Correlated methods from [qed-ci](https://github.com/FoleyLab/qed-ci) go in
`maria.correlated`, one module per method family (for example
`maria.correlated.fci`, `maria.correlated.casscf`). Their C/C++ kernels go in
`src/maria/correlated/_native/` and are loaded with `ctypes`, as in qed-ci.
When the first native kernel lands, the build backend in `pyproject.toml` moves
from plain setuptools to a setuptools `build_ext` step (or scikit-build-core
with CMake) that compiles `_native`; the pure-Python parts of Maria should keep
working when the native library is absent, and correlated tests should be
skipped in that case.

## Making a release

1. Update `src/maria/version.py` and add a section to `CHANGELOG.md`.
2. Update `version` and `date-released` in `CITATION.cff`.
3. Merge to `main`, then create a GitHub release with tag `vX.Y.Z`.
4. With the Zenodo GitHub integration switched on for FoleyLab/Maria, Zenodo
   archives the release and mints a DOI automatically, using `.zenodo.json`
   for the metadata. Add the DOI badge to the README and the DOI to
   `CITATION.cff` after the first release.
