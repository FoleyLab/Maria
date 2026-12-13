# Proposed wavefunction analysis for CQED-SCF

A first user example should answer “Which atoms gain electron density when I
turn on the cavity?” with two calculations at the same geometry, basis, and
orientation. A table of atomic charges and their changes is enough to answer
that question. Bond orders and spatial plots can then show where the bonding
changes. The methods and interface below are proposals for ground-state
CQED-HF and CQED-KS determinants.

## Quantities Maria already computes

Use real atom-centered basis functions $\chi_\mu$, their overlap
$S_{\mu\nu}=\langle\chi_\mu|\chi_\nu\rangle$, and an AO-to-atom map from the
actual Psi4 orbital basis, including every angular component of each shell.
For spin $\sigma$, the occupied coefficient matrix gives
$P^\sigma=C^\sigma_{\rm occ}(C^\sigma_{\rm occ})^T$. Write
$P=P^\alpha+P^\beta$ for the electron density matrix and
$R=P^\alpha-P^\beta$ for the spin density matrix.

| SCF result | Matrices for analysis |
| --- | --- |
| RHF or RKS | `density` is the one-spin matrix $D$. Use $P=2D$ and $R=0$. The occupied coefficients are in `Co`. |
| UHF or UKS | `Da`, `Db`, `Coa`, and `Cob` are the converged spin blocks. Take $P=D_a+D_b$ and $R=D_a-D_b$. |

Both drivers return `mints` for AO integrals and `wfn` for basis and
molecule metadata. The restricted driver updates the Psi4 wavefunction with
the final CQED orbitals. The unrestricted driver keeps its Psi4 reference
wavefunction and returns the final CQED orbitals separately. Use the result
arrays for electronic data in both cases. An analysis object that outlives
the calculation should own its arrays. See the
[Psi4 array aliasing note](../notes/psi4_array_aliasing.md).

In each spin channel $\mathrm{Tr}(P^\sigma S)=N_\sigma$. For an all-electron
molecule the atomic charge in elementary charge units is $q_A=Z_A-N_A$,
where $N_A$ counts electrons assigned to atom $A$. Positive
$\Delta q_A=q_A(\lambda)-q_A(0)$ means electron loss on that atom. The cavity
enters through the converged orbitals. The population operators below act on
electrons.

## Atomic populations and bond orders

**Mulliken.** Assign half of each shared AO overlap population to each
partner. For real symmetric $P$ and $S$ this gives

$$
N_A^{\rm M}=\sum_{\mu\in A}(PS)_{\mu\mu}.
$$

**Löwdin.** Symmetrically orthogonalize the basis. If
$S=V\,\mathrm{diag}(s)\,V^T$, use its positive square root
$S^{1/2}=V\,\mathrm{diag}(\sqrt{s})\,V^T$. The density matrix in the
orthogonalized basis gives

$$
N_A^{\rm L}=\sum_{\mu\in A}(S^{1/2} P S^{1/2})_{\mu\mu}.
$$

The orthogonalized functions inherit their original AO labels. Both sums
recover $\mathrm{Tr}(PS)$. Applying either expression to $R$ gives atomic
spin populations summing to $N_\alpha-N_\beta$. Report the basis alongside
the method because both partitions depend on it. [Population analysis conventions](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/population.html)

**Mayer.** For distinct atoms, set $K=PS$ and $L=RS$. Adopt the spin-resolved
Mayer index

$$
B_{AB}=\sum_{\mu\in A}\sum_{\nu\in B}
\left(K_{\mu\nu}K_{\nu\mu}+L_{\mu\nu}L_{\nu\mu}\right).
$$

The reverse-index factor matters because $PS$ can be nonsymmetric.
The spin term vanishes for a restricted closed shell. Report dimensionless
indices once per unordered atom pair. [Mayer's review](https://doi.org/10.1002/jcc.20494)

**Hirshfeld.** Use spherical, neutral, free-atom electron densities
$\rho_A^0(|\mathbf r-\mathbf R_A|)$ centered at the molecular nuclei. For
$\rho(\mathbf r)=\sum_{\mu\nu}P_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)$,
the stockholder weights and electron counts are

$$
w_A(\mathbf r)=\frac{\rho_A^0(|\mathbf r-\mathbf R_A|)}
{\sum_B\rho_B^0(|\mathbf r-\mathbf R_B|)},\qquad
N_A^{\rm H}=\int w_A(\mathbf r)\rho(\mathbf r)\,d^3r .
$$

On a molecular quadrature grid, multiply each quadrature weight by $w_A$ and
the molecular density. The stockholder weights sum to one wherever the
promolecule density is positive. Record the proatom source, its electronic
method, grid settings, and integrated electron-count residual so differences
between protocols can be reproduced. [Hirshfeld's original formulation](https://doi.org/10.1007/BF00549096)

## Occupied orbital localization

For each occupied spin space choose an orthogonal rotation $U$ and form
$C'=C_{\rm occ}U$. Then $C'^T S C'=I$ and $C'C'^T=P^\sigma$. A restricted
calculation needs one rotation shared by both spins. An unrestricted
calculation needs a separate optimization for each occupied spin space.

**Foster–Boys.** Minimize the total spatial spread

$$
\Omega=\sum_i\left(\langle r^2\rangle_i-
|\langle\mathbf r\rangle_i|^2\right).
$$

The first sum is invariant within a fixed occupied subspace, so the solver
can maximize the sum of squared orbital centroids. Each centroid component is
$c_i^T r_k c_i$ with $(r_k)_{\mu\nu}=\langle\chi_\mu|r_k|\chi_\nu\rangle$.
Use the position-operator sign for reported centroids, particularly when
reusing electronic dipole integrals.

**Pipek–Mezey.** Specify the atomic partition as part of the method. For the
proposed Mulliken, exponent-two variant, use a unit-occupation population
$p_{Ai}$ for each rotated column $c_i$ and maximize

$$
F_{\rm PM}=\sum_{i,A}p_{Ai}^2,\qquad
p_{Ai}=\sum_{\mu\in A}c_{\mu i}(S c_i)_\mu .
$$

Return the localized coefficients, rotation, spin label, objective, and
convergence status. Localized columns can differ by sign, permutation, or
equivalent extrema. Compare the objective and the occupied projector when
validating them. [Orbital localization criteria](https://manual.q-chem.com/6.4/sect_localization.html)

## Priorities and implementation plan

### Prerequisite: a common AO density accessor

Given a converged SCF result dictionary, obtain a read-only snapshot with

```python
from maria.scf import ao_density

density = ao_density(scf_results)
electron_count = density.expectation(scf_results["mints"].ao_overlap().np)
```

For RHF/RKS, `density.alpha` and `density.beta` share a single copy of
the one-spin matrix. For UHF/UKS, they are separate copies of the converged
spin blocks. The accessor computes `density.total` and `density.spin` on
demand. Editing a source array after construction leaves the snapshot intact.
The original SCF dictionary retains the conventions in the table above.

For a spin-independent one-electron operator $O$, `density.expectation(O)`
computes $\mathrm{Tr}(PO)$. A stack of three electronic dipole AO matrices
gives the Cartesian electronic dipole. The restricted SCF driver takes this
expectation after final canonicalization. SAPT uses the same contraction when
rebasing a monomer dipole into the dimer frame.

The explicit restricted canonical and quadrupole gradient contractions take
the total density. Dipole self-energy exchange uses a single spin block twice
in the bilinear contraction and sums the two equal spin contributions. The
Psi4 canonical gradient consumes the updated restricted wavefunction.

**ROHF sequencing.** Start wavefunction analysis with the existing reference
families. A future high-spin ROHF determinant has common spatial orbitals
with different spin occupations. For example, the alpha projector contains
the doubly and singly occupied columns, and the beta projector contains the
doubly occupied columns for a highest-weight state. That solver could supply
the same two spin densities. Keep the equal-spin shortcut specific to RHF/RKS.
Treat ROHF orbital optimization, convergence, and validation as a separate
method milestone.

### User-facing milestones

1. **Atomic charge and spin tables.** Use the common SCF density accessor in
   a proposed `maria.analysis` module. Expose the analysis through a proposed
   `analysis = calc.analyze(geometry)` that uses the existing
   `CQEDCalculator._run_scf` dispatch once. A result can then serve
   `analysis.charges("mulliken")` and `analysis.charges("lowdin")` from the
   same state. Preserve the scalar contract of `energy()`. Return numeric
   arrays with atom index, element, basis, reference and coupling metadata.
   Begin with all-electron real atoms and diagnose ghost centers and ECPs
   explicitly until their charge conventions are specified. Check the
   overlap spectrum against a documented roundoff tolerance before taking
   its square root. Verify charge and spin sums for closed-shell water and
   doublet OH, including RHF/RKS and UHF/UKS. At zero coupling compare with
   Psi4 populations using the same partition. At finite coupling reconstruct
   the density from the CQED occupied columns and verify that the reported
   populations follow that density. Include a charged molecule to check the
   charge sign and a call-count test for repeated analyses.
2. **Mayer bond orders and first visualizations.** Reuse the AO map and
   density-overlap products. A minimal-basis, symmetry-equivalent two-center
   H$_2$ determinant should give $B_{12}=1$; an analogous one-electron
   H$_2^+$ determinant gives $1/2$ with the spin convention above. Verify
   atom reordering and closed-shell agreement across spin paths. Add a
   calculator example plotting charge changes and a labeled bond-order
   matrix from the returned data. Keep plotting imports in the example.
3. **Boys and Pipek–Mezey occupied orbitals.** Try Psi4's localizers with
   explicit CQED occupied columns and the orbital basis. Check the backend
   population definition against the proposed PM objective before exposing
   its name. Test orthonormality, density preservation, and objective
   improvement or equality, including a one-orbital spin channel. Verify that
   later consumers still see the original canonical orbitals.
4. **Spatial visualization.** Add cube export for a selected canonical or
   localized orbital $\phi_i(\mathbf r)=\sum_\mu c_{\mu i}\chi_\mu(\mathbf r)$,
   total density, spin density, and fixed-geometry density differences.
   Evaluate AOs in blocks. Record the frame, grid origin, axes and spacing
   in Bohr, orbital spin and index, and field units. Sample cavity-on and
   cavity-off densities on the same grid with the same atom ordering and
   frame. Check that refining and enlarging the grid recovers the electron
   count, and that an equal-electron density difference integrates to zero.
   A cube readable in an external viewer gives users a first 3D workflow.
5. **Hirshfeld charges.** Reuse the AO density evaluator on atom-centered
   molecular quadrature grids. Select and document a reproducible proatom
   source with element coverage and radial normalization before exposing
   this method. Specify interpolation and tail handling, measure the electron
   count in discarded grid points, and test convergence under grid
   refinement. Validate a neutral free atom, equivalent atoms in a symmetric
   molecule, and an independent molecular reference with matching proatoms.
   Check both individual charges and their sum.

The first milestone can ship independently. It gives users two ways to
interpret charge transfer from one SCF calculation and establishes the spin
and atom conventions that every subsequent feature consumes.
