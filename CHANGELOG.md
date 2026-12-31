# Changelog

All notable changes to Maria are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.2.1] - 2026-12-31

[Zenodo archived v0.2.1](https://doi.org/10.5281/zenodo.25818761) from
commit `5efcc79`, also tagged `v0.2.0`. Both tags contain the same code.
The package and citation metadata in the archive say `0.2.0` and were
corrected on `main` after publication.

### Added

- Optional `maria-qed-native` package for QED-FCI, QED-CASCI and ground-state
  and state-averaged QED-CASSCF with Maria RHF references.
- Analytic QED-CASSCF state gradients and derivative couplings, orbital
  restarts, overlap-based state tracking and minimum-energy crossing searches.
- Mulliken and Löwdin population analysis and a two-photon absorption example.
- Method-specific developer credits and BibTeX references.

### Changed

- Expanded the software citation to eleven authors and aligned author order
  across the README, startup banner, GitHub and Zenodo.

### Validation

- At high symmetry Davidson can miss a lower root even with a small residual.
  Compare seeded guesses and inspect state character near degeneracies.
  The [Linux validation report](docs/notes/qed_ci_linux_validation.md)
  records remaining LiH and ethylene discrepancies and incomplete tight
  finite-difference checks.

## [0.1.0] - 2026-12-06

First release. Ports the capabilities of
[cqed-scf](https://github.com/FoleyLab/cqed-scf) (main at `b84072b`) into the
`maria` package.

### Added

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
- Empty `maria.correlated` subpackage reserved for QED-FCI/CASCI/CASSCF.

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
