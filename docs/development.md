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
  correlated/       RHF references, CI, CASSCF and lazy native kernel loader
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

The native job runs both LAPACK drivers and replays LiH CASCI through
Davidson with frozen inputs and with fresh Maria integrals. Only core-only
jobs may skip the native numerical tests.

### Correlated SCF references

Use the internal `calc._correlated_reference(geometry, photon_basis=...)`
for singlet RHF calculations in C1. Both routes retain the final Maria
canonicalization, including MO signs. For `"coherent"` the SCF uses the
configured coupling. For `"number"` it uses a copy of the configuration
with zero coupling. The physical CI coupling stays in `lambda_vector` and
the actual SCF coupling in `scf_lambda_vector`. The calculator configuration
is unchanged.

For the selected determinant read `reference.energy` or
`reference.wfn.energy()`. The wavefunction's alpha and beta Fock matrices
are updated with the converged Maria Fock. Psi4's named `HF TOTAL ENERGY`
and `SCF TOTAL ENERGY` variables still describe its conventional calculation.

The reference keeps read-only snapshots of the orbitals, one-spin density,
Fock matrix and AO operators. The displacement x is the projected electronic
dipole in the coherent representation and minus the projected nuclear dipole
in the number representation. Use the scaled one-body term −x d and scalar
x²/2 with the projected quadrupole. Add the two-electron DSE once during
the integral transformation. The bare one-electron energy is twice the trace
of the one-spin density times the sum of kinetic and nuclear attraction matrices.

The private `_pf_inputs()` mapping supplies independent writable arrays and
a copy of the wavefunction to the upstream comparison driver. It is a
validation interface. Native Maria drivers can consume the typed reference
directly. See `benchmarks/correlated/README.md` for the comparison commands.

### Fixed-orbital CI checks

The integral transformation contracts the doubly occupied inactive orbitals
into the scalar, active one-electron operator and photon coupling. Keep the
full projected quadrupole when truncating the MO space. At zero coupling the
photon blocks are copies of the electronic Hamiltonian shifted by nω. A full
active space must recover FCI.

Maria's block Davidson solver uses native Hamiltonian products and projects
both guesses and corrections when targeting spin. The dense check constructs
the zero- and one-photon blocks from electronic replacement tables and
diagonalizes them directly. Both routes check each final residual with the
native product. The CI dimension is (n_photon + 1) times the square of the
number of alpha strings. Dense storage grows quadratically in this dimension.
The driver checks estimated storage against the Psi4 memory setting.

### Step 5 — ground-state and state-averaged QED-CASSCF

The fifth implementation milestone corresponds to row 4 (orbital optimization)
in the zero-based [migration plan](notes/qed_ci_migration.md). The calculator
now exposes `casscf()`. See the [user guide](user_guide.md) for options and
the [LiH example](../examples/qed-ci/lih_casscf.py) for a complete calculation.

The Python driver in `correlated/casscf.py` prepares one Maria reference per
job. Each macroiteration solves Davidson CI and forms the weighted spin-free
one-, two- and photon-electron densities. The SCF displacement stays fixed.
The one-body operator includes the full PF quadrupole and −x d. Add d ⊗ d
once to the chemists' ERIs. The mixed density enters the orbital energy as
−√(ω/2) times its contraction with d. With zero photons this term vanishes
and the DSE remains. At zero coupling and zero cutoff this reduces to
electronic CASSCF.

`correlated/_orbitals.py` rotates between inactive, active and external
subspaces with a real skew matrix exponential. It symmetrizes the two-RDM
within integral pairs for differentiation and preserves the public CI RDM
convention. The unchanged native `build_sigma_reduced` kernel applies the
fixed-CI orbital Hessian to unit generators. Microiterations use an augmented
Hessian and a trust-region boundary solve. Acceptance compares the predicted
decrease with the weighted energy after solving CI again. The Python optimizer
uses dense MO tensors and a dense reduced Hessian, so memory grows as the
fourth power of the basis size. It checks an estimate against Psi4 memory.
Upstream iteration counts and large-system streaming performance can differ.

The orbital convergence tests use the Euclidean norm of the independent
rotation derivatives and the absolute change in the weighted energy. A
stationary starting point can converge at iteration zero. Text restarts use
ordered orthogonalization in the new AO overlap metric. Keep the same basis,
center order and frame. The initial reference and final coefficients are
separate. The derivative driver consumes both sets of orbitals.

Run the native checks from the repository root with the companion installed.

```bash
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_casscf.py
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_*.py
```

The LiH tests check both roots against QED-CI `864dc59` to 1e-8 Eh and the
weighted objective to 1e-9 Eh for equal, unequal and zero weights. They align
the optimized active subspace before comparing averaged densities. Further
checks cover directional orbital derivatives, the full-active FCI limit,
photon representations, DSE-only calculations, symmetry restrictions,
iteration caps and geometry restarts. The asymmetric water CAS(6,5)/6-31G
test compares central differences of each root and the weighted objective
against the Molpro z gradient of the second hydrogen for equal and 5:2:1
weights. It uses steps of 0.0002 and 0.0001 Bohr. The same test checks the
analytic derivatives and the full coupling between the two excited roots.

The single-threaded LiH validation with Python 3.13.13 and Psi4 1.10 gave
the following absolute deviations from the frozen two-root calculations.

| Weights | Accepted steps | Largest root error (Eh) | Mean energy error (Eh, weighted) | Orbital gradient norm |
|---|---:|---:|---:|---:|
| 1, 0 | 11 | 3.44e-11 | 3.38e-14 | 7.60e-8 |
| 0.5, 0.5 | 11 | 7.85e-12 | 1.87e-14 | 3.58e-8 |
| 0.75, 0.25 | 10 | 2.52e-11 | 3.29e-14 | 6.94e-8 |

### Step 6 — analytic QED-CASSCF derivatives

This milestone implements row 5 of the zero-based migration plan. The
[LiH derivative example](../examples/qed-ci/lih_derivatives.py) evaluates
both states and two coupling conventions from a single optimization.

The Python implementation follows the conventions of QED-CI
[`nuclear_grad.py` at 864dc59](https://github.com/mapol-chem/qed-ci/blob/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a/src/nuclear_grad.py).
It uses Maria's existing native Hamiltonian products, RDMs and orbital
Hessian. No upstream Python installation is required.

1. `correlated/_response.py` forms the fixed-CI orbital Hessian and
   differentiates the Hamiltonian with respect to independent orbital
   rotations. The mixed blocks use √(2w) times the projected Hamiltonian
   derivative on each positive-weight root. The CI block applies H − E
   with native sigma products. Project out only equal-weight internal
   rotations. Retain mixing with unequal-weight and zero-weight partners.
2. A preconditioned GMRES solve gives the adjoint for the selected state or
   transition. Check the unpreconditioned residual. Results retain solver
   diagnostics keyed by (bra, ket, form, photon_frame). A failed response
   raises and can be retried without repeating the optimization.
3. `correlated/_derivatives.py` differentiates the state-average RDMs along
   the adjoint and adds the state or transition RDM. Transform to the AO
   basis and contract with Psi4 integral derivatives. Include the overlap
   derivative through symmetric metric transport. The two-body DSE contributes
   once to the effective dipole density. A coherent displacement requires a
   separate RHF adjoint. The number-state displacement is −λ·μ_nuc.
4. The full numerator includes the orbital and AO basis connection. ETF
   omits these terms. The coherent photon connection uses the antisymmetric
   ladder matrix element times the derivative of the total projected RHF
   dipole divided by √(2ω). Its electronic and nuclear derivatives cancel
   for neutral rigid translation. Disable it with `photon_frame=False` for
   the original frozen LiH fixture. Both scaled forms avoid gap division.

The orbital and mixed blocks and AO two-electron derivatives are dense.
Use a full-rank AO basis and PK SCF. Finite-coupling coherent derivatives
reject DF references. A symmetry-constrained solution must also be stationary
in the unrestricted set of spatial orbital rotations.

Run the native checks above. They include signed determinant and displaced
photon overlaps, central differences, translation, Molpro values, the
zero-photon DSE limit, a resonant LiH splitting and degenerate photon
replicas. See the [ethylene comparison](../benchmarks/correlated/README.md)
for the larger restart check.

## Making a release

1. Update `src/maria/version.py` and add a section to `CHANGELOG.md`.
2. Update `version` and `date-released` in `CITATION.cff`.
3. Merge to `main`, then create a GitHub release with tag `vX.Y.Z`.
4. With the Zenodo GitHub integration switched on for FoleyLab/Maria, Zenodo
   archives the release and mints a DOI automatically, using `.zenodo.json`
   for the metadata. Add the DOI badge to the README and the DOI to
   `CITATION.cff` after the first release.
