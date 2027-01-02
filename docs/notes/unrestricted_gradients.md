# First hour of QED-UHF and QED-UKS gradients

Aim for a fixed C1 frame, `canonical="psi4"` and `dispersion_policy="none"`.
Start with OH and repeat with UKS once the UHF derivative passes. No new
production module or public method is needed.

## 0–15 minutes · Prepare the converged state

In `src/maria/scf/unrestricted.py`, add the existing `d_ao` and the scalar
`d_exp = Tr((Da + Db) d_ao) + lambda · mu_nuc` to the result. Follow
`scf/restricted.py` for the nuclear dipole. The nuclear term matters for
the calculator's third return value even though it cancels in the DSE.

The returned `wfn` still holds the starting Psi4 solution. Before calling
`scfgrad`, copy `Ca/Cb`, `Da/Db` and `orbital_energies_a/b` into the
corresponding wavefunction matrices and epsilon vectors. In C1 use
`.nph[0][...] = values` as in the restricted wavefunction update, with
independent beta data. Preserve the reference orbital energy snapshots.
Check both spin blocks at finite coupling. Zero coupling can mask a stale
wavefunction. Hilbert's `pymodule.py::run_qed_scf_gradient` shows this step.

## 15–35 minutes · Assemble the derivative

Implement `CQEDUGradient.compute` in `src/maria/gradients/unrestricted.py`
using the module equations and `ao_density(scf_results)`. Copy the result
of `psi4.core.scfgrad(wfn)` into an owned NumPy array. For UKS verify that
the XC potential uses both updated densities. Reuse the quadrupole
contraction in `gradients/restricted.py` with the total density. For the
dipole term form `-(Da @ d_ao @ Da + Db @ d_ao @ Db)`, symmetrize, convert
to a Psi4 Matrix, then contract `mints.dipole_grad(matrix)` with the
coupling vector and reshape to (natom, 3). Return all four component keys
listed on the class. Check that the components sum to the total.

## 35–45 minutes · Connect the calculator

In `src/maria/calculator.py`, `_run_scf` already dispatches by reference.
In `energy_and_gradient` replace only the unrestricted gradient guard
and branch on `self.config.is_unrestricted` when constructing the engine.
Use `CQEDUGradient(self.config, canonical=canonical, debug=self.config.debug)`
for UHF/UKS. Keep the restricted constructor unchanged. Share the one SCF
run, output, cleanup and return tuple `(energy, total_grad, g)`, where
`g = sqrt(omega / 2) * data["d_exp"]`. The projected wrapper delegates
to this method. Keep the CIS and response guards.

Reject unsupported unrestricted options before SCF. In particular, defer
`canonical="exact"` and post-SCF dispersion until validated. The dispersion
helper clears the reference options and subtracts the supplied canonical
gradient from a separate dispersion-inclusive gradient. At finite coupling
the former uses cavity orbitals. Isolate dispersion with matched ordinary
references before enabling that path.

## 45–60 minutes · Validate

Replace the two blanket gradient refusal tests in
`tests/test_unrestricted_plumbing.py` with dispatch, projected wrapper and
unsupported-option checks. Put numerical checks in
`tests/test_uhf_jk_backend.py` or a focused `tests/test_unrestricted_gradients.py`.
Refresh the placeholder description in `gradients/__init__.py` and the
user-facing support statements once the checks pass.

### Two open-shell checks

Use STO-3G, DF (`density_fitting=True`, `scf_type="df"`), energy and density
thresholds 1e-10, PBE grid 75 radial × 590 spherical, omega 0.1 Eh and
lambda along z. Use the following separate geometries.

```text
0 2
O 0 0 0
H 0 0 1.831711533406273
units bohr
no_com
no_reorient
symmetry c1
```

```text
1 2
O 0 0 0
H 0 -1.5 1.15
H 0  1.5 1.15
units bohr
no_com
no_reorient
symmetry c1
```

Local results with Psi4 1.11 for the **last H, z derivative** in Eh/Bohr.
FD denotes centered differences of Maria calculator energies. Displace
only that H and divide by twice the step in Bohr.

| System | Psi4 analytic, λ = 0 | FD, λ = 0, h = 0.0005 | FD, λ = 0.05, h = 0.001 | FD, λ = 0.05, h = 0.0005 |
|---|---:|---:|---:|---:|
| OH UHF | -0.0566731042 | -0.0566732030 | -0.0544539795 | -0.0544537247 |
| H₂O⁺ UKS/PBE | -0.0423737440 | -0.0423736125 | -0.0412526641 | -0.0412526504 |

Compare the full zero-coupling array with a fresh `psi4.gradient("scf")`
or `psi4.gradient("pbe")` after explicitly setting the matching Psi4
reference and options. Check both explicit cavity arrays vanish. At
finite coupling start with absolute tolerance 1e-6 Eh/Bohr for the FD
comparison. Then try a mixed polarization such as (0, 0.03, 0.04) to
exercise the yz quadrupole coefficient. Use raw Cartesian gradients.

### Hilbert UKS regression

In the sibling Hilbert checkout see `tests/qed_dft_gradient/input.dat`
and `output.ref` (first Polaritonic Gradient, line 5707). Use Maria's
`WATER_SINGLET` from `tests/test_unrestricted_plumbing.py` with the same
DF/PBE settings above, omega 0.07349864501573 Eh and lambda (0, 0, 0.05).
Hilbert takes `cavity_coupling_strength = lambda / sqrt(2 omega)`.
Its stored analytic gradient in O, H, H order is in Eh/Bohr.

```text
0.0   0.0000000000   0.0618204586
0.0   0.0124379087  -0.0309100983
0.0  -0.0124379087  -0.0309100983
```

Maria's last-H z finite difference at h = 0.0005 Å gave -0.0309100809
Eh/Bohr after unit conversion. Hilbert compares numerical and analytic
derivatives for z and rotates both molecule and polarization for y and x.
This singlet checks the restricted limit. Keep the open-shell tests to
catch accidental reuse of alpha data. No corresponding UHF regression
was found in Hilbert's tests. Its gradient driver registers `qed-scf`
for a future UHF comparison and `qed-dft` for UKS.
