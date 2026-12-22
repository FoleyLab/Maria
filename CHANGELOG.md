# Changelog

All notable changes to Maria are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

First release. Ports the capabilities of
[cqed-scf](https://github.com/FoleyLab/cqed-scf) (main at `b84072b`) into the
`maria` package.

### Added

- QED-CASSCF analytic state gradients, full and ETF derivative couplings,
  energy-scaled numerators and response diagnostics.

- QED-RHF/RKS (`maria.scf.restricted`) and QED-UHF/UKS
  (`maria.scf.unrestricted`) energies, with spin diagnostics for unrestricted
  references.
- Analytic nuclear gradients for restricted references (`maria.gradients`).
- QED-SAPT0 interaction energies and components with dense and density-fitted
  backends (`maria.sapt`).
- QED-CIS polaritonic excited states with dense and Davidson solvers
  (`maria.response`).
- BFGS optimization, projected gradients, and velocity-Verlet molecular
  dynamics (`maria.dynamics`).
- `CQEDConfig` and `CQEDCalculator` as the user-facing interface.
- Test suite, examples, Sphinx documentation, citation metadata, and CI.
- Optional `maria-qed-native` build and lazy loader for the QED-CI solver
  and orbital kernels, with frozen upstream benchmarks.
- Fixed-orbital `CQEDCalculator.fci()` and `casci()` with Maria RHF references,
  Davidson and dense solvers, spin selection, dipoles, photon properties and
  reduced density matrices.
- Ground-state and state-averaged `CQEDCalculator.casscf()` with orbital
  optimization, weighted densities, convergence records and orbital restarts.

### Changed relative to cqed-scf

- Modules regrouped into subpackages: `references` became `maria.config`,
  `scf`/`uscf` became `maria.scf.restricted`/`unrestricted`,
  `gradients`/`ugradients` became `maria.gradients.restricted`/`unrestricted`,
  `response`/`davidson` moved to `maria.response`, `drivers` and
  `observables` moved to `maria.dynamics`, and `geometry`/`output`/`utils`
  moved to `maria.utils`. Top-level imports (`from maria import
  CQEDCalculator, CQEDConfig, ...`) are unchanged apart from the package name.
- DIIS extrapolation falls back to a least-squares solve when the DIIS matrix
  is singular, instead of stopping the SCF. This happens when a monomer such
  as He converges in the first iterations.
- Unrestricted reference tests read their data from
  `tests/data/unrestricted_reference/`.
