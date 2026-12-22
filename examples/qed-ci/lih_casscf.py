"""How does state averaging change the LiH ground-state energy?

Run python examples/qed-ci/lih_casscf.py with Psi4 and maria-qed-native.
The script prints energies in Hartree and writes no orbital files.
"""
from maria import CQEDCalculator, CQEDConfig


geometry = """0 1
Li 0 0 0
H  0 0 1.4
units angstrom
symmetry c1
no_reorient
no_com
"""

psi4_options = {
    "basis": "sto-3g",
    "scf_type": "pk",
    "e_convergence": 1e-10,
    "d_convergence": 1e-10,
}
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),  # Polarization along the bond.
    omega=0.12,
    psi4_options=psi4_options,
    reference="rhf",
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
    quiet=True,
)
calc = CQEDCalculator(config=config)

# The Li core stays doubly occupied while the orbitals relax.
space = dict(active_electrons=2, active_orbitals=2, n_photon=1)
ground = calc.casscf(geometry, **space)
average = calc.casscf(geometry, **space, nroots=2, state_weights=(0.5, 0.5))
for job in (ground, average):
    if not job.converged:
        raise RuntimeError(f"{job.reason}, final orbital gradient norm {job.gradient_norm:.3e}")

print(f"Ground-state optimization E0 (Eh)  {ground.energy:.12f}")
print(f"Shared orbitals E0           (Eh)  {average.energy:.12f}")
print(f"Shared orbitals E1           (Eh)  {average.energies[1]:.12f}")
print(f"Equal-weight mean            (Eh)  {average.state_average_energy:.12f}")

# For these two stationary solutions, sharing the orbitals costs a little
# ground-state energy. Both optimizations use the same photon cutoff.
assert ground.energy <= average.energy + 1e-9
assert abs(average.state_average_energy - average.energies.mean()) < 1e-12
