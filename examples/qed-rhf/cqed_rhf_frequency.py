"""How does a mass-weighted LiH stretch move the two nuclei?

Run python examples/qed-rhf/cqed_rhf_frequency.py from the repository root.
Requires Maria and Psi4. Prints the stretch and displaced positions, no files.
"""

import numpy as np
import psi4

from maria import CQEDCalculator, CQEDConfig

geometry = """
0 1
Li 0 0 -0.5
H  0 0  0.5
units angstrom
no_com
no_reorient
symmetry c1
"""

options = {"basis": "cc-pVDZ", "scf_type": "pk",
           "e_convergence": 1e-10, "d_convergence": 1e-9}
config = CQEDConfig(
    lambda_vector=(0., 0., 0.), omega=0.1, psi4_options=options,
    reference="rhf", functional=None, charge=0, multiplicity=1,
    dispersion_policy="none", quiet=True,
)
calc = CQEDCalculator(config=config)

# Compare both Hessians at the same optimized, cavity-free geometry.
psi4.set_options(options)
mol = psi4.geometry(geometry)
_, opt = psi4.optimize("scf", molecule=mol, return_wfn=True)
_, ref = psi4.frequency("scf", molecule=mol, ref_gradient=opt.gradient(), return_wfn=True)
energy, result = calc.frequency(mol, return_wfn=True)
k, = result.vibrational_indices
print(f"Electronic energy (Eh) {energy:.10f}")
print(f"Maria stretch (cm^-1) {result.frequencies_cm1()[k]:.4f}")
print(f"Psi4 stretch  (cm^-1) {ref.frequency_analysis['omega'].data[k].real:.4f}")

# The lighter H moves farther. Choose the phase so positive Q stretches LiH.
direction = result.mode_displacement(k)
sign = np.sign(direction[1, 2] - direction[0, 2])
print("dR/dQ (electron mass^-1/2)")
print(sign * direction)
print("Positions at Q = +5 (Bohr)")
print(result.displaced_geometry(k, Q=sign * 5.))
