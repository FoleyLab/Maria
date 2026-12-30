"""How much correlation does a two-orbital active space recover for LiH?

Run python examples/qed-ci/lih_fci_casci.py with Psi4, Maria and the optional
maria-qed-native package installed. The script writes only to the console.
"""
import numpy as np

from maria import CQEDCalculator, CQEDConfig


geometry = """
0 1
Li 0.0 0.0 0.0
H  0.0 0.0 1.4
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

# Polarization along the bond. The photon sectors are zero and one.
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.12,
    psi4_options=psi4_options,
    reference="rhf",
    functional=None,
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
    quiet=True,
)
calc = CQEDCalculator(config=config)

# Freeze the Li core and correlate the two valence electrons in two orbitals.
small = calc.casci(geometry, active_electrons=2, active_orbitals=2, nroots=2, n_photon=1)
full = calc.fci(geometry, nroots=2, n_photon=1)

# Including all four electrons and all six STO-3G orbitals must recover FCI.
# The small dimension also permits an independent dense calculation.
check = calc.casci(geometry, active_electrons=4, active_orbitals=6,
                   nroots=2, n_photon=1, solver="dense")
np.testing.assert_allclose(check.energies, full.energies, atol=1e-9, rtol=0)

print("Method          E0 (Eh)          E1 (Eh)      <n> ground state")
for label, result in [("CAS(2,2)", small), ("FCI", full)]:
    print(f"{label:9s} {result.energy:15.10f} {result.energies[1]:15.10f}"
          f" {result.photon_numbers[0]:16.8f}")
print(f"Correlation missed by CAS(2,2) = {small.energy - full.energy:.10f} Eh")
print(f"Electrons including the frozen core = {np.trace(small.one_rdm()):.6f}")
