# AGENTS.md

## Project overview

Maria is a Psi4-based Python package for molecular cavity quantum
electrodynamics using the Pauli–Fierz Hamiltonian. The preferred user-facing
interface is `CQEDConfig` plus `CQEDCalculator`:

```python
from maria import CQEDCalculator, CQEDConfig

config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "cc-pVDZ", "scf_type": "df"},
    reference="rhf",
    functional=None,
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
)
calc = CQEDCalculator(config=config)
energy = calc.energy(geometry)
```

Use the high-level calculator for ordinary calculations. Use the lower-level
SCF, SAPT, response, or gradient classes only when a workflow needs diagnostic
data or functionality not exposed by the facade.

The package is research software. Preserve numerical conventions, validate
against the existing tests and examples, and do not silently change a physics
definition to make an example pass.

## Environment and validation

Requirements include Python >= 3.9, Psi4, NumPy, SciPy, and `opt-einsum`.
Psi4 is intentionally not listed as a pip dependency in `pyproject.toml`.

From the repository root:

```bash
pip install -e .
pytest
```

For focused validation, prefer the smallest relevant test file, for example:

```bash
pytest tests/test_qedsapt0_driver.py
pytest tests/test_unrestricted_plumbing.py
pytest tests/test_fd_gradient_qed_dft.py
pytest tests/test_qed_cis_dense.py
```

Canonical examples are organized by method into dedicated subfolders of
`examples/`: `qed-rhf/`, `qed-rks/`, `qed-uhf/`, `qed-sapt0/`
(with a `scans/` subfolder), `qed-cis/`, `optimization/`,
`molecular-dynamics/`, and `pqed/`. Lower-level diagnostic and development scripts
remain in the original cqed-scf repository and were not ported. New examples should use `CQEDConfig` and `CQEDCalculator`
unless they intentionally demonstrate a lower-level diagnostic interface.

<!-- user-guide-start -->

## Configuration rules

Keep standard electronic-structure options in `psi4_options`:

- `basis`
- `scf_type` (`"pk"` or `"df"`)
- SCF convergence thresholds
- DFT grid settings
- other ordinary Psi4 options

Keep CQED settings in `CQEDConfig`:

- `lambda_vector`: three Cartesian coupling components, in atomic units;
- `omega`: photon frequency, in Hartree;
- `reference`: `"rhf"`, `"uhf"`, `"rks"`, or `"uks"`;
- `functional`: required for RKS/UKS and omitted for RHF/UHF;
- `density_fitting`;
- `charge` and `multiplicity`;
- `dispersion_policy`: `"none"`, `"post_scf"`, or `"scf"`.

The geometry and configuration must agree on charge and multiplicity. Include a
leading charge/multiplicity line in every geometry string, even when Psi4 could
infer it. Do not put `reference` inside `psi4_options`; set it on
`CQEDConfig`.

`reference=None` defaults to RKS when a functional is supplied and RHF
otherwise. Do not rely on multiplicity alone to select an unrestricted method;
use `reference="uhf"` or `reference="uks"` explicitly.

For known dispersion-augmented functionals such as `wb97x-d`, the default
`dispersion_policy="post_scf"` strips the dispersion suffix for the CQED-SCF
reference and adds the correction afterward. Set the policy deliberately when
reproducing a published protocol.

## Single-point energies

### QED-RHF

Use `reference="rhf"` and `functional=None`:

```python
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "cc-pVDZ", "scf_type": "pk"},
    reference="rhf",
    functional=None,
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
)
energy = CQEDCalculator(config=config).energy(geometry)
```

Reference example: `examples/qed-rhf/cqed_rhf_energy.py`.

### Mulliken and Löwdin populations

Run one SCF calculation and reuse its converged density for several quantities.
This works for RHF, RKS, UHF and UKS with all-electron, non-ghost centers.

```python
analysis = CQEDCalculator(config=config).analyze(geometry)
charges = analysis.charges("mulliken")
electrons = analysis.populations("mulliken")
spins = analysis.spin_populations("mulliken")
```

Arrays follow `analysis.symbols` in molecular order. Use `"lowdin"` for
Löwdin populations. See `examples/qed-rhf/mulliken_charges.py` and
`examples/qed-rhf/lowdin_charges.py` for comparisons with Psi4.
Mayer bond orders remain a human learning exercise.

### QED-UHF

Use `reference="uhf"` and an appropriate open-shell multiplicity:

```python
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "6-31g", "scf_type": "df"},
    reference="uhf",
    functional=None,
    charge=0,
    multiplicity=2,
    dispersion_policy="none",
)
energy = CQEDCalculator(config=config).energy(open_shell_geometry)
```

Unrestricted energies and spin diagnostics are implemented. Unrestricted
analytic gradients, QED-CIS, and response methods are not implemented.

### QED-RKS

Use `reference="rks"` and provide the functional:

```python
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "6-311g", "scf_type": "df"},
    reference="rks",
    functional="PBE0",
    density_fitting=True,
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
)
energy = CQEDCalculator(config=config).energy(geometry)
```

The same path supports pure, global-hybrid, and supported range-separated
restricted Kohn–Sham functionals. See
`examples/qed-rks/cqed_dft_energy_gradient.py` for a complete configuration.

### QED-UKS

Use `reference="uks"`, a functional, and the correct multiplicity:

```python
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "6-31g", "scf_type": "df"},
    reference="uks",
    functional="PBE0",
    density_fitting=True,
    charge=0,
    multiplicity=2,
    dispersion_policy="none",
)
energy = CQEDCalculator(config=config).energy(open_shell_geometry)
```

The unrestricted path uses Psi4 `VBase` and JK-backed Coulomb/exchange builds.
Use `tests/test_uhf_jk_backend.py` and the unrestricted examples as references
when changing this path.

### QED-SAPT0

QED-SAPT0 takes a two-fragment Psi4 molecule. Use the restricted RHF or RKS
monomer reference path:

```python
components = calc.sapt0_components(
    psi4.geometry(dimer),
    integral_backend="full_eri",  # or "df"
    include_cavity_terms=True,
    monomer_reference_frame="monomer_com",
)

print(components.elst10)
print(components.exch10)
print(components.ind20)
print(components.exch_ind20)
print(components.disp20)
print(components.exch_disp20)
print(components.total)
```

`calc.sapt0_energy(...)` returns only the total. `calc.sapt0_components(...)`
returns a `QEDSAPT0Results` object containing the six named components and
metadata. Use `integral_backend="df"` for larger calculations and
`"full_eri"` for dense verification. The DF path uses JKFIT-like fitting for
Coulomb terms and RIFIT-like fitting for correlation/dispersion terms.

For intermolecular distance scans, prefer
`monomer_reference_frame="monomer_com"`. CQED orbital gaps are origin
dependent even though the total energy and density are translation invariant;
the intrinsic monomer frame avoids an artificial long-range dispersion error.

### QED-CIS

QED-CIS is called through `calc.cis(...)` on a restricted CQED-HF or CQED-KS
reference:

```python
results = calc.cis(
    geometry,
    nroots=6,
    n_photon=1,
    solver="davidson",  # use "dense" for small-system verification
)
```

The result contains eigenvalues relative to the SCF reference, excitation
energies, photon numbers, block weights, transition dipoles, and oscillator
strengths. This is configuration interaction in a composite electron–photon
Fock basis, not linear-response QED-TDDFT. `calc.tddft()` is deliberately not
implemented and should not be used as an alias for QED-CIS.

### QED-FCI and QED-CASCI

Install the optional `maria-qed-native` package and use a closed-shell singlet
RHF reference with `symmetry c1`. For a small system such as LiH/STO-3G,
compare the full space with two electrons in two active orbitals.

```python
full = calc.fci(geometry, nroots=2, n_photon=1)
cas = calc.casci(geometry, active_electrons=2, active_orbitals=2,
                 nroots=2, n_photon=1, spin="singlet")
print(cas.energy, cas.energies, cas.excitation_energies)
print(cas.photon_numbers, cas.spin_squared, cas.residual_norms)
transition = cas.one_rdm(0, 1)
```

CASCI freezes the lowest (total electrons − active electrons)/2 orbitals
as doubly occupied and uses the next `active_orbitals` canonical orbitals.
The active electron count must be positive and even. Both methods keep
orbitals fixed. Use QED-CASSCF for orbital optimization.

- `photon_basis="coherent"` uses Maria's QED-RHF orbitals. `"number"` uses
  Maria's zero-coupling RHF orbitals. Both CI Hamiltonians use the configured
  coupling. Photon weights and mean occupations refer to the selected basis.
- `n_photon` is the highest included occupation. At zero cutoff the dipole
  self-energy remains for nonzero coupling. Use `solver="davidson"` (default)
  for general cutoffs. The small-system `"dense"` check requires `n_photon=1`.
- `spin="no"` includes all spins at Ms = 0. Use `"singlet"`, `"triplet"` or
  `"quintet"` to target a sector. Root indices start at zero within the
  requested spectrum. Energies are absolute Hartree and excitation energies
  are relative to the first returned root. The default residual tolerance is
  1e-9 Hartree. Davidson raises on failure to converge within 100 iterations
  by default. Set `tol` and `max_iterations` to adjust these limits.
- For FCI, CASCI or CASSCF, `ci_guess_seed=12345` supplements Davidson's
  diagonal guesses with reproducible random vectors in the requested spin
  space. The default is `None`. At high symmetry a small residual can hide
  a skipped lower root. Compare several seeds and check against dense CI
  where feasible before assigning states.
- `one_rdm()`, `two_rdm()` and `photon_electron_rdm()` return spin-summed
  MO densities including inactive orbitals and excluding external virtuals.
  Pass a bra and ket index for transition densities. `dipoles[i, j]` gives
  the Cartesian dipole in atomic units, including nuclei on the diagonal.
  Oscillator strengths use root zero as the initial state.

See `examples/qed-ci/lih_fci_casci.py` for a complete calculation.

### Ground-state and state-averaged QED-CASSCF

Use the same singlet RHF reference, C1 geometry, native package and active
space conventions as CASCI. A single root optimizes the ground state. With
multiple roots the default objective is their equally weighted mean.

```python
space = dict(active_electrons=2, active_orbitals=2, n_photon=1)
ground = calc.casscf(geometry, **space)
sa = calc.casscf(geometry, **space, nroots=2, state_weights=(3, 1))
if not sa.converged:
    raise RuntimeError(f"{sa.reason} at iteration {sa.iterations}")
print(ground.energy, sa.energies, sa.state_average_energy)  # Hartree
print(sa.state_weights, sa.gradient_norm, sa.residual_norms)
print(sa.average_one_rdm(), sa.one_rdm(1), sa.photon_numbers)
```

- Supply one finite nonnegative weight per root with a positive sum. Maria
  normalizes the weights. With `(1, 0)` the second root is solved but makes
  no contribution to the objective. Root indices follow energy order in the
  selected spin sector. Check state character near crossings.
- Only Davidson CI is supported. `tol` and `max_iterations` control each CI
  solve. The orbital defaults are `gradient_tol=1e-7`, `energy_tol=1e-10`,
  `max_macroiterations=100` and `max_microiterations=4`. The gradient is with
  respect to orbital rotations. Use `gradient(state)` for nuclear derivatives.
- `sa.orbitals` contains optimized AO-by-MO coefficients. `sa.reference`
  preserves the original SCF. `sa.ci` provides final CI properties including
  transition densities and oscillator strengths in the optimized basis.
- Restart with `orbital_guess=sa.orbitals` or pass the path written by
  `sa.save_orbitals(path)`. Use the same basis, AO ordering and frame.
  `orbital_output_file=path` automatically writes converged orbitals only.
  An orbital iteration cap leaves `history`, `reason` and restart orbitals
  available. Accessing final energies then raises. CI failure raises immediately.
- Optional `orbital_symmetry` takes one label per starting MO. Only orbitals
  with equal labels can mix. Assign labels consistent with the cavity and
  molecular symmetry. Maria does not infer them from the C1 reference.

This implementation stores full MO integrals and a dense orbital Hessian.
Start with small systems such as `examples/qed-ci/lih_casscf.py`.

### QED-CASSCF nuclear gradients and derivative couplings

Use `scf_type="pk"` in `psi4_options`, `density_fitting=False` in `CQEDConfig`
and a fixed C1 frame with `no_com` and `no_reorient`. Reuse the converged
job for all derivatives at one geometry.

```python
g0 = sa.gradient(state=0)
g1 = sa.gradient(state=1)
d01 = sa.derivative_coupling(0, 1, form="full")
etf = sa.derivative_coupling(0, 1, form="etf")
h01 = sa.derivative_coupling(0, 1, form="scaled")
print(sa.response_diagnostics)
```

- Arrays have shape `(natom, 3)`. Gradients and scaled vectors use Eh/Bohr.
  Full and ETF couplings use inverse Bohr. The full coupling is
  ⟨i|∂j⟩ including the electronic basis contribution. The electron translation
  factor (ETF) convention omits that contribution.
- `"scaled"` and `"scaled_etf"` return the corresponding numerators directly.
  Away from degeneracy each equals the coupling times E[j] − E[i]. Use
  `"scaled_etf"` for the branching plane. Division is blocked for gaps below
  1e-10 Eh. Track state identity and relative phases between geometries.
- `photon_frame=True` includes coherent photon basis motion. Set it to
  `False` to reproduce fixed-frame couplings. Number states have no frame motion.
- Check convergence before using results. Both response solves use absolute
  residual tolerance `response_tol=1e-9` and `response_max_iterations=500`.
  Failure raises. Derivatives require stationarity in the full orbital space.
  Finite-coupling coherent response requires conventional SCF integrals.
- For a single state use `energy, gradient = calc.casscf_energy_and_gradient(
  geometry, **space, state=0)`. Supply the same root count and weights as in
  the intended optimization. See `examples/qed-ci/lih_derivatives.py`.

### Inspecting correlated states

For FCI or CASCI use the returned result directly as `ci`. For a converged
CASSCF calculation use `ci = sa.ci`. The latter uses the optimized orbitals.
Keep the initial SCF coefficients in `sa.reference.coefficients` separate.
All root, MO and photon indices start at zero.

```python
import numpy as np

ci = sa.ci
root = 1
print(ci.energies[root], ci.spin_squared[root], ci.photon_weights[root])
n, a, b = np.unravel_index(abs(ci.ci_blocks[root]).argmax(), ci.ci_blocks[root].shape)
print(n, ci.string_occupations[a], ci.string_occupations[b])
print(ci.ci_blocks[root, n, a, b])
print(ci.dipoles[0, root], ci.oscillator_strengths[root])
```

- `ci_vectors` has one real row per root. `ci_blocks` views the same data
  as (root, photon number, alpha string, beta string), with beta varying
  fastest. `string_occupations` lists occupied **active** columns of
  `ci.orbitals` for either spin. Also occupy the first `ci.inactive_orbitals`
  columns in both spins. The largest coefficient depends on the MO basis.
- `photon_weights[i, n]` sums squared coefficients over both string indices.
  `photon_numbers[i]` is the mean occupation. At cutoffs above one, the
  probability of a nonzero occupation is `1 - ci.photon_weights[i, 0]`.
  Both quantities refer to the selected photon representation.
- `one_rdm(i, j)`, `two_rdm(i, j)` and `photon_electron_rdm(i, j)` use bra
  i and ket j. Omit j for a state density. For a CASSCF average use
  `sa.average_one_rdm()`, `sa.average_two_rdm()` or
  `sa.average_photon_electron_rdm()`. These averages apply the normalized
  state weights. The mixed density includes the photon ladder operators.
- `one_rdm(i, j, photon=n)` selects the contribution from occupation n.
  Sum over n to recover the complete density. A state contribution has
  trace N times its photon weight, including the inactive electrons.
  Divide by a well-resolved weight to get a conditional state density.
  Individual transition contributions can have nonzero trace even though
  their sum has zero trace for distinct orthonormal states.

For an AO one-electron operator, use the same orbitals as the RDM. For
example, recover a transition dipole in atomic units with

```python
d = ci.one_rdm(0, 1)
c = ci.orbitals[:, :d.shape[0]]
mu = np.einsum("xpq,pq->x", c.T @ ci.reference.dipoles @ c, d)
np.testing.assert_allclose(mu, ci.dipoles[0, 1], atol=1e-10)
```

Add `ci.reference.nuclear_dipole` for a permanent dipole. Maria includes
this term on the diagonal of `ci.dipoles`.

### Following roots between geometries

For two converged CASSCF jobs in the same fixed frame, compute
`overlap = previous.ci.state_overlaps(current.ci)`. Rows label previous
roots and columns label current roots. This signed matrix includes AO
overlap, the occupied determinants and the change of coherent photon
displacement. Raw CI dot products omit basis motion.

Keep the atom order, active space, inactive count, photon cutoff, photon
basis, frequency and coupling fixed. Use `photon_frame=False` for an
electronic comparison with fixed photon labels, including zero-frequency
DSE-only scans. The full displaced-oscillator overlap at positive frequency
also accounts for displacement of the vacuum at zero cutoff.

Match roots one-to-one by maximizing the sum of absolute overlaps. Use
the signs of matched overlaps to align phases before comparing transition
properties. A transition between two roots picks up both signs. At a
degeneracy inspect the singular values of the overlap between the two
subspaces. Individual vectors can rotate freely. Check spin, photon
weights and densities, shorten the step or include more roots if an
assignment is ambiguous. Orbital restarts improve the initial guess and
do not enforce state identity.

See `examples/qed-ci/lih_state_tracking.py` for a complete scan.

### Minimum-energy crossing points

Use a fixed C1 frame and the same PK derivative settings as above.
For the LiH example with three equally weighted singlets, follow the
crossing between the two excited roots.

```python
from maria.dynamics.mecp import casscf_mecp

search = casscf_mecp(
    calc, geometry, states=(1, 2), active_electrons=4, active_orbitals=9,
    nroots=3, spin="singlet", state_weights=(1, 1, 1), n_photon=1,
    energy_tol=1e-11, photon_frame=False, trust=0.10, max_steps=30,
    gap_tol=1e-6, seam_tol=5e-4,
)
last = search.history[-1]
print(search.converged, last.gap, last.seam_norm, last.coords_bohr)
```

Each evaluation reuses one CASSCF job for both gradients and the scaled
ETF coupling. The default fixed photon frame matches QED-CI. The driver
removes translations and rotations about the polarization axis at finite
coupling. At zero coupling it removes all rotations. It uses energy-ordered
roots throughout. Check that the intended pair stays isolated.

Both the gap (Eh) and projected Cartesian seam gradient (Eh/Bohr) must
pass at the same evaluated geometry. `last.continued` reports reuse of a
previous branching direction when the coupling loses rank. If the search
hits `max_steps`, inspect `search.history`. Restart with `search.geometry`
and `orbital_guess=search.job.orbitals` using the same options. This resets
the optimizer Hessian and trust radius. Electronic and response failures
raise immediately. See `examples/qed-ci/lih_mecp.py` for the complete setup.

## Energy scans

For a scan, build one calculator for fixed electronic and cavity settings, then
loop over geometries and record the returned values. Rebuild the Psi4 geometry
for each point and keep charge/multiplicity consistent.

```python
rows = []
for distance, geometry in scan_geometries:
    energy = calc.energy(geometry)
    rows.append({"distance": distance, "energy": energy})
```

For QED-SAPT0, record each `QEDSAPT0Results` field and the selected backend.
For QED-CIS, record excitation energies and state-character data rather than
calling the result a ground-state energy. Track states by photon character,
block weights, or overlaps when a scan can reorder roots; root index alone is
only safe in simple weak-coupling cases.

Use the scan examples under
`examples/qed-sapt0/scans/water_methylamine_qed_sapt0_scan.py`,
`examples/qed-cis/` as starting points.

## QED-SAPT0 energy decomposition

### Standard six components

The ordinary public decomposition is:

| Result field | Meaning |
|---|---|
| `elst10` | electrostatics |
| `exch10` | exchange, S² convention |
| `ind20` | induction-response |
| `exch_ind20` | exchange induction-response |
| `disp20` | dispersion |
| `exch_disp20` | exchange dispersion |

The public total is the sum of these six components. QED-SAPT0 in this package
does not add Psi4's `delta_HF` correction, so compare component by component
with conventional SAPT0 unless the protocols explicitly match.

### Dispersion standard/cavity partition

`Disp20` is quadratic in the interaction numerator. The result metadata exposes
the exact three-way partition:

```python
partition = components.metadata["disp20_partition"]
standard = partition["standard"]
cross = partition["cross"]
cavity = partition["cavity"]
total = partition["total"]
assert np.isclose(standard + cross + cavity, total)
```

Here `standard` is Coulomb–Coulomb, `cross` contains both Coulomb–DSE cross
orderings, and `cavity` is DSE–DSE. Do not expect `standard + cavity` to equal
the total; the cross term is required.

### Advanced lower-level operator contexts

For diagnostics that are not exposed by the facade, construct a
`QEDSAPT0Driver` directly:

```python
import psi4
from maria.sapt import QEDSAPT0Driver

dimer_mol = psi4.geometry(dimer)
driver = QEDSAPT0Driver(
    dimer_geometry=dimer_mol,
    config=config,
    integral_backend="full_eri",  # or "df"
    include_cavity_terms=True,
    monomer_reference_frame="monomer_com",
)
driver.prepare_monomers()
driver.build_integrals()

for context in ("standard", "cavity", "total"):
    eri_like_block = driver.v("abrs", context=context, df_role="corr")
    interaction_block = driver.vt("abab", context=context, df_role="scf")
    print(context, eri_like_block.shape, interaction_block.shape)
```

The valid operator contexts are:

- `"standard"`: ordinary Coulomb/exchange and nuclear interaction terms;
- `"cavity"`: cavity/DSE contribution only;
- `"total"`: standard plus cavity operator.

Use `df_role="scf"` for electrostatics, exchange, and induction-like
quantities; use `df_role="corr"` for dispersion and exchange-dispersion
quantities. The dense `full_eri` path does not use the fitting role, but keeping
the role explicit makes a diagnostic harness portable between backends.

The driver also provides useful context-aware primitives:

```python
parts = driver.vt_partitions("abab")
for context in ("standard", "cavity", "total"):
    print(context, parts[context]["eri"])
    print(context, parts[context]["potential_A"])
    print(context, parts[context]["potential_B"])
    print(context, parts[context]["constant"])
    print(context, parts[context]["total"])

driver.diagnostic_summary(print_output=True)
driver.diagnostic_chf_rhs("A", context="cavity")
driver.diagnostic_chf_matrix("A", context="cavity")
```

Important implementation details for an all-six-component context study:

1. The current public `compute_Elst100()`, `compute_Exch100()`,
   `compute_Eind200()`, and `compute_Eexchind200()` methods do not accept a
   `context` keyword. Do not invent one at a call site and do not claim that
   these methods already return standard/cavity decompositions.
2. The current `compute_Edisp200(..., context=...)` path is context-aware, but
   the driver caches dispersion amplitudes. Rebuild amplitudes for each context
   and verify `driver.t_rsab_context` before evaluating exchange-dispersion.
3. The current exchange-dispersion routine consumes the cached amplitudes and
   its operator contractions are not a complete public context API. A robust
   diagnostic harness must thread `context` through every `v()`/`vt()` call and
   through the corresponding dispersion-amplitude and response intermediates.
4. Induction and exchange-induction require context-specific response solves.
   Reusing a total-context CPHF solution for a standard- or cavity-context
   contraction is invalid.
5. Standard plus cavity equals total at the operator/tensor level. It is not
   automatically an additive identity for response-dependent energies. For
   `Disp20`, use the existing `dispersion_energy_partition()` three-way
   decomposition instead of a naive two-way sum.

When implementing or extending this diagnostic path, use a fresh driver or
explicitly clear/rebuild context-sensitive caches for every context. Compare
the total-context values with `driver.run_components()` and use
`include_cavity_terms=False` and/or `lambda_vector=(0, 0, 0)` as controls.
`src/maria/sapt/qed_sapt0.py`, `tests/test_qedsapt0_driver.py`,
`tests/test_dse_df.py`, `examples/qed-sapt0/cqed_sapt0_he_dimer_full_eri.py`, and
`examples/qed-sapt0/cqed_sapt0_benzene_dimer_density_fitting.py`.

## Gradients and geometry optimization

Restricted QED-RHF and QED-RKS support analytic nuclear gradients:

```python
energy, gradient, coupling = calc.energy_and_gradient(geometry)
```

The gradient is in Hartree/Bohr. `canonical="psi4"` uses the Psi4-backed
canonical path; `canonical="exact"` selects the exact alternative where
supported.

Use the BFGS driver for optimization:

```python
from maria.dynamics.drivers import bfgs_optimize

result, observer_data = bfgs_optimize(
    calculator=calc,
    geometry=geometry,
    canonical="psi4",
    gtol=1e-5,
    maxiter=50,
    debug=True,
)
optimized_coords_bohr = result.x
```

For a fixed Cartesian translation/rotation-free optimization subspace, pass
`project_tr_rot=True`. This projects both the gradient and BFGS coordinate
steps; projecting only the gradient is insufficient because the inverse Hessian
can reintroduce rigid modes. See
`examples/optimization/h2o_optimization_projected.py`.

Optimization currently requires a restricted reference because unrestricted
analytic gradients are not implemented. Keep `no_reorient` and, when needed,
`no_com` explicit so Psi4 does not silently alter the coordinate frame.

## Molecular dynamics

Use the velocity-Verlet driver with a restricted gradient-capable calculator:

```python
from maria.dynamics.drivers import velocity_verlet_md

trajectory, observer_data = velocity_verlet_md(
    calculator=calc,
    geometry=geometry,
    dt=10.0,       # atomic units
    nsteps=50,
    canonical="psi4",
    observers=None,
    debug=True,
)
```

The returned trajectory stores energies, Cartesian coordinates in Angstrom and
Bohr, velocities, forces, and the effective cavity coupling. Use
`freeze_atoms=[...]` for frozen nuclei and observers with an
`observe(coords_bohr)` method for custom measurements. Write frames with
`maria.utils.write_xyz` when a persistent trajectory is needed.

MD also requires restricted analytic gradients. Check timestep stability and
energy drift for every new system; do not treat a short trajectory as evidence
of production-level numerical stability.

## Unsupported or intentionally reserved features

- Unrestricted analytic gradients are not implemented.
- Unrestricted QED-CIS and unrestricted response are not implemented.
- Linear-response QED-TDDFT is not implemented; `tddft()` is reserved for that
  distinct formalism.
- QED-SAPT0 currently uses restricted RHF/RKS monomer references.
- The lower-level SAPT context primitives are diagnostic interfaces, not a
  stable high-level result schema.

<!-- user-guide-end -->

## Development conventions

- Prefer `apply_patch` for source and documentation edits.
- Preserve unrelated user changes and inspect `git status` before editing.
- Add or update a focused regression test for numerical or API changes.
- Before creating or editing examples, follow the
  [example style guide](examples/README.md#writing-examples). Keep examples
  self-contained and show the `CQEDConfig` and `CQEDCalculator` calls.
- Run formatting/linting tools only when configured by the repository; do not
  introduce a new formatter as part of an unrelated change.
- For physics changes, document the operator convention and the relevant
  limiting-case control, especially λ=0, cavity-off, dense-vs-DF, or
  translation/origin behavior.

## Useful references

- `README.md`: package overview and public examples.
- `examples/README.md`: canonical versus diagnostic examples.
- `docs/theory/qed_sapt0_formalism.tex`: QED-SAPT0 formalism and cavity partitions.
- `docs/theory/SAPT_NOTE.md`: SAPT implementation notes.
- `tests/test_qedsapt0_driver.py`: SAPT driver and component regressions.
- `tests/test_dse_df.py`: dense/DF operator-context and DSE checks.
- `tests/test_unrestricted_plumbing.py`: UHF/UKS configuration and guards.
- `tests/test_cartesian_projection.py`: projected-gradient optimization.
- `tests/test_qed_cis_dense.py`: QED-CIS dense/Davidson validation.
