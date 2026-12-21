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
  correlated/       lazy loader for the optional CI and orbital kernels
native/             separate maria-qed-native distribution
tests/              pytest suite and reference data
examples/           runnable scripts, grouped by method
docs/               this documentation (Sphinx + MyST)
```

Every module ported from cqed-scf starts with a comment naming its original
path.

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

Keep Python drivers in `maria.correlated`. Call the internal
`maria.correlated._native.load_backend()` when a driver needs the library.
It checks the companion ABI and required symbols and caches the handle.
The ordinary Maria wheel remains pure Python. The separate
`maria-qed-native` package contains the platform-specific library and its
GPL-3.0-only notices. See {doc}`installation` for the build environment.

The five source files in `native/kernels` match
[QED-CI 864dc59](https://github.com/mapol-chem/qed-ci/tree/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a/src).
Review source digest changes against that snapshot. Bump the ABI version
in the companion and loader together for incompatible calling conventions.
The build checks symbols in a child process before replacing the library.
An in-tree build records compiler commands, input hashes and the binary hash
in `native/build/backend/manifest.json`. Builds from a source archive use
its temporary build directory.

To check packaging with the Python `build` frontend, run

```bash
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m build native
python -m pip install --force-reinstall --no-deps native/dist/*.whl
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_*.py
```

The native job runs both LAPACK drivers and replays the frozen LiH CASCI
problem through the native Davidson solver. Only core-only jobs may
skip the native numerical tests. The frozen LiH and water data in
`benchmarks/correlated` use the upstream Python driver until the Maria
reference adapter and solvers are available.

## Making a release

1. Update `src/maria/version.py` and add a section to `CHANGELOG.md`.
2. Update `version` and `date-released` in `CITATION.cff`.
3. Merge to `main`, then create a GitHub release with tag `vX.Y.Z`.
4. With the Zenodo GitHub integration switched on for FoleyLab/Maria, Zenodo
   archives the release and mints a DOI automatically, using `.zenodo.json`
   for the metadata. Add the DOI badge to the README and the DOI to
   `CITATION.cff` after the first release.
