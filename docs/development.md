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
replicas. See the [ethylene comparison](https://github.com/FoleyLab/Maria/blob/main/benchmarks/correlated/README.md#derivative-checks)
for the larger restart check.

### Step 7 handoff — research workflows and release

Start from Maria `36317e1` (Step 6). Step 7 is row 6 of the zero-based
[migration plan](notes/qed_ci_migration.md). Steps 7a–c cover minimum-energy
crossing point (MECP) optimization, examples and the research API. See the
paper-driver mapping below for the handoff to paper reproduction and release
validation.

#### Local environment and first checks

Use the `maria` conda environment created from `environment.yml`. The local
build and tests succeeded there with the optional companion installed.
The older `p4dev` build failed and its cause was not isolated. For a new
environment follow the [native installation instructions](installation.md#optional-correlated-backend).
From the repository root, check which library Python actually loads.

```bash
conda activate maria
python -c "import sys, maria, psi4; from maria.correlated._native import load_backend; print(sys.executable, maria.__file__, psi4.__version__, load_backend()._name)"
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_*.py
python examples/qed-ci/lih_derivatives.py
```

The verified local environment used Python 3.13.18 and Psi4 1.11. These
versions describe one working installation. Record the resolved environment
and binary hash for each reproduction run.

#### First integration target — the LiH crossing

Use QED-CI `864dc59` for comparisons. The sibling checkout may be on a
research branch. Inspect the pinned files with
`git -C ../qed-ci show 864dc59:examples/canonical/lih_polaritonic_mecp.py`.
Also review `src/mecp_optimizer.py` and `validation/test_mecp_optimizer.py`
at that revision. Check license terms before copying upstream source.

1. Test the optimizer independently on a model cone, then connect it to
   one `calc.casscf()` job per evaluated geometry. Reuse `job.energies`,
   `job.gradient(i)` and `job.derivative_coupling(i, j, ...)`. Check all
   convergence records and reject nonfinite steps. Pass the last converged
   `job.orbitals` as `orbital_guess` in the same AO order and fixed C1 frame.
2. Match the canonical CAS(4,9)/6-311G example. Average three singlet roots
   equally and target roots 1 and 2. Use one photon, λz = 0.05 and
   ω = 3.086 eV converted to Hartree. Start at 1.88 Å and 85° to z.
   Remove translations and only the rotation about z. Tilting the bond
   changes its coupling to the cavity.
3. The upstream optimizer takes the **ETF direction** (`form="etf"`).
   For the undivided branching vector use `form="scaled_etf"`.
   Maria's `"scaled"` includes the full basis connection. Avoid division
   near zero gap and test continuation when a branching direction loses
   rank. Set `photon_frame` explicitly for parity. Maria defaults to
   `True` while the pinned upstream default is `False`.
4. Match the upstream cone step, 0.10 Bohr trust radius, 1e-6 Eh gap
   threshold and 5e-4 Eh/Bohr projected seam-gradient threshold. Check
   both criteria at the geometry actually evaluated. The reported crossing
   near 1.857 Å and 90° is a comparison target. Test iteration caps,
   restarts and invariance under a relative CI sign change.

#### Paper and release checks

Document the existing `job.ci_vectors`, state and transition RDMs,
`job.photon_weights`, `job.spin_squared` and `job.save_orbitals(path)`
before adding accessors. Track roots by overlaps and character near
crossings. Keep legacy array and log conversions in the paper drivers.

The [Step 6 ethylene benchmark](https://github.com/FoleyLab/Maria/blob/main/benchmarks/correlated/README.md#derivative-checks)
compares one Maria restart to archived analytic and finite-difference
values. Fresh displaced jobs, the 63-point restart replay and the full
ethylene workflow remain separate checks. Follow the gradient-paper gates
in the migration plan, including the water and LiH comparisons. Write to
new output directories and preserve the original records. Before release,
run the full suite in clean core and native environments and record any
untested platforms or workflows alongside the comparison results.

### Step 7a–c implementation and paper-driver mapping

The LiH crossing and state-tracking examples now run through Maria.
The table maps the research scripts at `qed_casscf_gradient_results`
revision `7a24487` to Maria. Here `job` is a converged CASSCF result and
`ci` is `job.ci` or a fixed-orbital FCI/CASCI result.

| QED-CI quantity or operation | Maria equivalent |
|---|---|
| `eigenvals`, `CIeigs` | `ci.energies` in Eh |
| `CIvecs`, `num_det`, `num_alpha` | `ci.ci_vectors`, `ci.ci_blocks.shape[2] ** 2`, `ci.ci_blocks.shape[2]` |
| `c_index_to_string`, `Y` | `ci.string_occupations` gives MO columns. Subtract `ci.inactive_orbitals` for active-relative indices. |
| `n_in_a`, `n_act_a`, `n_act_orb`, `n_occupied` | `ci.inactive_orbitals`, `ci.active_electrons // 2`, `ci.active_orbitals`, inactive plus active orbitals |
| `N_p`, sector norms | `ci.n_photon`, `ci.photon_weights` |
| `opt_C`, `wfn`, Cartesian AO dipoles | `ci.orbitals`, `ci.reference.wfn`, `ci.reference.dipoles` in x, y, z order |
| `c_build_one_rdm`, `c_build_two_rdm` | `ci.one_rdm(i, j)`, `ci.two_rdm(i, j)` |
| Normalized sector density in `sp_sector.py` | Divide `ci.one_rdm(i, photon=n)` by `ci.photon_weights[i, n]` only above the paper's weight threshold. |
| `compute_grad(i, i)`, `total_gradient` | `job.gradient(i)` |
| ETF direction and numerator | `job.derivative_coupling(i, j, form="etf", photon_frame=False)` and `form="scaled_etf"`. Check the convention of each legacy contraction. |
| Orbital files | `job.save_orbitals(path)` and `orbital_guess=path` |
| Crossing optimization | `maria.dynamics.mecp.casscf_mecp` for LiH, `MECPOptimizer.step` for custom drivers |

The sector density includes twice the projected bra-ket overlap on each
inactive diagonal. Using the complete-root normalization for one sector
would double-count core populations. The overlap implementation forms
one determinant overlap matrix for the two spin sectors and contracts
it on both sides of each CI block. Its storage is quadratic in the number
of spin strings. Tests compare signed overlaps to an independent direct
product calculation and check sector traces against determinant weights.

For Step 7d keep CSV conversion, symmetry labels, state assignments and
seed protocols in the paper repository. Audit the ethylene D2h projection,
constrained searches and solver controls separately. The LiH search does
not implement those protocols. The canonical LiH example uses 3.086 eV
while the paper uses 0.11342269942 Eh. See the two controls in
`benchmarks/correlated/README.md`.

## Software authorship

For each release, review cumulative contributions to the design and
implementation of methods, testing, benchmarking and scientific validation.
Order authors by the scope and intellectual independence of their contributions,
with the greatest contribution first and the principal investigator last.
Code volume is one consideration. Method-specific developer credits and
publication author lists retain their own ordering.

Update the general list in `src/maria/data/contributors.json` and run
`python docs/update_credits.py` to refresh the README credits. Use the same
order in `CITATION.cff`, `.zenodo.json` and both software citations in the
README. Use formal names for citations and preserve verified ORCIDs.

## Making a release

1. Update `src/maria/version.py` and add a section to `CHANGELOG.md`.
2. Check the author order, set `version` and `date-released` in `CITATION.cff`
   and verify the README citation year. Run `pytest tests/test_credits.py`.
3. Merge to `main` and choose **Draft a new release** on GitHub. Create
   a new tag `vX.Y.Z` on the tested commit and verify that the tag matches
   the package version before publishing. Leave previous releases intact.
4. With the Zenodo GitHub integration switched on for FoleyLab/Maria, Zenodo
   archives the release and mints a DOI automatically, using `.zenodo.json`
   for the metadata. Keep the concept DOI for the software and record the
   version-specific DOI alongside the corresponding release in the README.
