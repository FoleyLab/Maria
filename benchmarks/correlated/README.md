# Frozen QED-CI reference calculations

These small fixtures precede the Maria correlated implementation. They use
[upstream main at 864dc59](https://github.com/mapol-chem/qed-ci/tree/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a),
the revision recorded for the gradient paper's reruns. They test the reference
and solver interfaces. Reproducing the paper's production data is a separate
[migration milestone](../../docs/notes/qed_ci_migration.md).

With Maria and its native companion installed, run the seven frozen FCI and
CASCI cases through the calculator without an upstream checkout.

```bash
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_ci.py -k test_upstream
```

Omit `-k test_upstream` to include dense comparisons, spin targeting, density
matrices and energy reconstruction.

Run the three optimized LiH cases with
`MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_casscf.py -k test_upstream`.
The comparison aligns active orbitals and symmetrizes the first pair of
two-RDM indices to match upstream's orbital intermediate. Maria's public
averaged two-RDM retains the original spin-free CI indices.

## What to compare

The LiH geometry and solver settings follow upstream `examples/canonical`
with explicit neutral singlet charge and multiplicity, one thread, seed 12345
and the paper's DF guess disabled. The bond is 1.4 Å along +z with Li at the
origin. All calculations use STO-3G and PK. Unless specified, LiH uses
λz = 0.05 au, ω = 0.12 Eh and photon occupations 0 and 1.

| Case | Purpose | Lowest total energy (Eh) |
| --- | --- | ---: |
| water_fci_zero | Electronic FCI control from upstream `test_helperPFCI.py` with the duplicate photon sector removed | -75.012980182718 |
| lih_fci_zero | Electronic FCI, λ = ω = 0 and no excited photon sectors | -7.878453652319 |
| lih_fci | Coherent QED-RHF reference | -7.874946784710 |
| lih_fci_number | Canonical RHF and photon-number basis | -7.874789381443 |
| lih_casci | Fixed CAS(2,2) with inactive Li core | -7.856984580557 |
| lih_casci_full | CAS(4,6) should recover FCI | -7.874946784710 |
| lih_casci_dse | CAS(2,2), ω = 0 and zero-photon cutoff, DSE retained | -7.856860510549 |
| lih_casscf | CAS(2,2), weights (1, 0) | -7.873402749676 |
| lih_sa | CAS(2,2), equal weights and derivatives | -7.873402727695 |
| lih_unequal | CAS(2,2), weights (0.75, 0.25) | -7.873402744189 |

[reference.json](reference.json) records the exact input geometries, effective
options, energies in Eh, convergence histories, properties and build identity.
Use zero-based roots. The canonical case preserves upstream's unavailable SCF
diagnostics. Its RHF energy is checked against the zero-coupling reference.
The two representations can differ at finite photon cutoff.

* Start with `lih_casci.arrays` under `cases`. Compare one-spin AO density D,
  electronic dipole projection `d_exp` (Maria `d_exp_el`), quadrupole and
  dipole matrices, then transformed one-body and occupied two-body blocks and
  core energy. Align MO signs and degenerate subspaces before comparing MO
  tensors. The number-state displacement uses the negative nuclear projection.
* For orbital optimization compare initial CI energies, optimized root energies,
  weighted objective and final residuals. `lih_sa` includes optimized orbitals
  and the upstream flattened average density arrays. Preserve their index order.
* Compare both state gradients in Eh/Bohr. Apply one relative state phase to
  the full derivative coupling in Bohr⁻¹ and its energy-scaled vector in
  Eh/Bohr. Only the gradients are tested for zero net translation here.
  The coupling identity checks units and sign convention. Independent finite
  differences and signed overlap checks are in `tests/test_correlated_casscf.py`.

## Derivative checks

For the moving-frame LiH regressions, use the same pinned source, geometry,
seed and controls as the recorder below. Set `QED_PHOTON_FRAME=1` before
importing the solver. Use the `nuclear_grad` branch of `record` for
`lih_sa`, `lih_unequal` and `lih_casscf`. Evaluate `compute_grad(0, 1)`
for ETF in addition to the two gradients and the full coupling. The
tests compare both forms with a single relative phase for each job.

For the tight ethylene check, use the gradient results repository at
`7a24487caa7e1744d67033e78c989b081186e79e`. The command reads the stored
geometry, compressed orbitals and seed 12345 rows from the 2026-12-18
derivative table. It runs one Maria optimization with two threads and a
6 GB Psi4 memory setting. It compares four components of each gradient and
the full coupling to both archived analytic and finite-difference values.
It does not rerun the displaced ethylene jobs or the paper workflow.

```bash
python benchmarks/correlated/ethylene_derivatives.py ../qed_casscf_gradient_results
```

With the local native build the gap was 0.15214855 eV and the orbital
gradient norm was 8.61e-11. Maximum absolute deviations over the four
components were as follows.

| Quantity | Archived analytic | Archived finite difference |
|---|---:|---:|
| State 0 gradient (Eh/Bohr) | 2.08e-8 | 3.06e-9 |
| State 1 gradient (Eh/Bohr) | 1.57e-8 | 2.50e-9 |
| Full coupling (1/Bohr) | 3.64e-6 | 3.72e-7 |

## Reproduce

Use a fresh source checkout in a scientific environment with the
[upstream native dependencies](https://github.com/mapol-chem/qed-ci/blob/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a/docs/installation.md).
From Maria's root with the conda environment active, run

```bash
work=$(mktemp -d)
git clone https://github.com/mapol-chem/qed-ci.git "$work/qed-ci"
git -C "$work/qed-ci" checkout --detach 864dc59bd1856c0e40be2f78ef8ccb3df2e6962a
(cd "$work/qed-ci" && python tools/build_backend.py --prefix "$CONDA_PREFIX")
python benchmarks/correlated/capture.py --upstream "$work/qed-ci" --output "$work/run1.json"
python benchmarks/correlated/capture.py --upstream "$work/qed-ci" --output "$work/run2.json"
cmp "$work/run1.json" "$work/run2.json"
python -m pytest -q tests/test_correlated_baselines.py
```

The recorder starts one process per case and refuses to overwrite a file.
The pytest command checks the committed fixture and runs Maria's LiH SCF when
Psi4 is installed. It requires no upstream checkout. For a new platform compare
the numerical fields of the new output with the committed data separately.
Use absolute differences, starting at 1e-8 Eh for energies and 1e-6 Eh/Bohr
for gradients as investigation thresholds. Inspect convergence, basis, phase
and state identity before accepting any change. Keep new runs separate until
reviewed.

### Compare Maria's SCF with the upstream solver

After building the upstream checkout above, run from Maria's root

```bash
python benchmarks/correlated/capture.py --upstream "$work/qed-ci" \
    --maria-reference --output "$work/maria-reference.json"
```

Each isolated process prepares one Maria reference and supplies it to the
pinned Python solver at its SCF call site. This substitution is confined to
the benchmark. The output records Maria source hashes and each case's signed
SCF coefficients, orbital energies and SCF coupling in `maria_scf`. In the
number basis the orbitals come from Maria at λ = 0, while the CI integrals
use the finite physical coupling. Compare signs directly within the same
Maria run. Between independent implementations allow orbital signs and
degenerate subspace rotations to differ.

The comparison checks reference, initial CI, final and weighted energies to
1e-8 Eh, gradients and scaled coupling to 1e-6 Eh/Bohr, and the full derivative
coupling to 1e-6 Bohr⁻¹. A common relative state phase is allowed for the two
coupling vectors. A mismatch fails the command and preserves the output.

### Replay the CI kernel inside Maria

With the optional native package installed, run

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/correlated/replay_casci.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/correlated/replay_casci.py --maria-reference
```

Both commands check the two Davidson roots, residual and vector orthonormality.
The first uses frozen integral blocks. The second runs Maria SCF, builds the
occupied ERIs with the two-electron DSE, and checks the transformed blocks
after sign alignment. It retains Maria's original signs for the solve.
Both use the small diagonal and integer tables recorded at the first
`c_get_roots` call of upstream `examples/canonical/qed_casci_energy.py`.
The inputs are specific to this geometry, orbital ordering and photon cutoff.
Run the test in a separate process because it configures the ctypes signature.

Two captures on Apple Silicon with Psi4 1.10 produced identical files with
SHA-256 `eb5ec50ba7bc807e5f9d6b86151b1ba791dd70d008891e241f1b6287fc575a98`.
This establishes repeatability on that build only.

## LiH polaritonic crossing

Run the [canonical search](../../examples/qed-ci/lih_mecp.py) with the native
companion. The standalone tests use a known cone and the native regression
interrupts the LiH search after two evaluations and restarts from the last
evaluated geometry and orbitals. A restart resets the trust radius and BFGS
matrix.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/qed-ci/lih_mecp.py
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_mecp.py tests/test_correlated_mecp.py
```

For QED-CI `864dc59` parity use the ETF numerator with `photon_frame=False`.
The Newton correction closes the linearized gap while keeping the coupling
component zero. The numerator avoids division by the gap. BFGS minimizes
the mean energy along the remaining seam directions. The stopping norm
removes the Cartesian branching plane before projecting out rigid motion.
For LiH at a tilt, translation and rotation about z leave two coordinates.
Both belong to the branching plane, so the seam norm should be near zero
throughout. The energy gap controls the trust radius in this case.

Single-thread controls from 1.88 Å and 85° with Python 3.13.18, Psi4 1.11
and native library SHA-256
`dcf3dec446eafbe2335faed5bcf12c69d2e29cfe40d150cf82e282bd5c65de34`
gave the following results after five evaluations each.

| Frequency input | Distance (Å) | Angle (degrees) | Gap (Eh) |
|---|---:|---:|---:|
| Canonical example, 3.086 eV | 1.8571291 | 89.999945 | 1.58e-8 |
| Gradient paper, 0.11342269942 Eh | 1.8568607 | 89.999945 | 1.57e-8 |

The second control changes only the frequency. Use the full Hartree value
from `qed_casscf_gradient_results` at `7a24487`, Result 2, for paper
comparisons. Both runs agree with the rounded 1.857 Å target. These checks
do not cover the paper's full set of starting geometries or seeds.

## Gradient paper reruns

See `../qed_casscf_gradient_results/MARIA.md` from the Maria repository
root for the workstation commands and preliminary differences. The paper
adapter lives with the drivers. Its omission tests deliberately remove
individual response terms and are private validation controls. Keep the
archived QED-CI data as the reference until the numerical checks pass.

## Source inventory

Upstream `pyproject.toml` declares GPL-3.0-only. Maria declares
GPL-3.0-or-later. Preserve the upstream LICENSE and attribution when porting
and resolve the distribution metadata with maintainers before shipping.
`helper_PFCI.py` and `nuclear_grad.py` credit the Psi4NumPy Developers,
Foley Lab and Mapol Project (2014–2023) and declare GNU-GPL-3.
`helper_cqed_rhf.py` credits the Psi4NumPy Developers (2014–2018) and
declares BSD-3-Clause. It is a comparison source for the Maria reference.
The separate [native distribution](../../native/NOTICE) preserves upstream
licensing and records the origin of the C kernels, headers and build helpers.
The optional `psi4_dpd_shim.cpp` and Python solver modules are still upstream.
