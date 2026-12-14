"""Which atoms gain electron density when water couples to a z-polarized cavity?

Run with python examples/qed-rhf/mulliken_charges.py from the repository root.
"""

import numpy as np
import psi4

from maria import CQEDCalculator, CQEDConfig


# Keep the water bisector along z in all three calculations.
geometry = """
0 1
O  0.0   0.000  0.000
H  0.0  -0.757  0.586
H  0.0   0.757  0.586
units angstrom
symmetry c1
no_com
no_reorient
"""

psi4_options = {
    "basis": "cc-pVDZ",
    "scf_type": "pk",
    "e_convergence": 1e-10,
    "d_convergence": 1e-9,
}

# Obtain an independent cavity-free RHF reference from Psi4.
mol = psi4.geometry(geometry)
psi4.set_options(psi4_options)
energy, wfn = psi4.energy("SCF", molecule=mol, return_wfn=True)
psi4.oeprop(wfn, "MULLIKEN_CHARGES")
psi4_charges = np.array(wfn.variable("MULLIKEN CHARGES"), copy=True)

# Maria should recover the same charges when the coupling is zero.
config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.0),
    omega=0.1,
    psi4_options=psi4_options,
    reference="rhf",
    functional=None,
    charge=0,
    multiplicity=1,
    dispersion_policy="none",
    quiet=False,
)
calc = CQEDCalculator(config=config)
free = calc.analyze(geometry)
free_charges = free.charges("mulliken")
np.testing.assert_allclose(free_charges, psi4_charges, atol=1e-7, rtol=0)

# Change only the coupling. Each analysis uses its own converged density.
cavity_config = config.copy_with(lambda_vector=(0.0, 0.0, 0.05))
cavity_calc = CQEDCalculator(config=cavity_config)
cavity = cavity_calc.analyze(geometry)
cavity_charges = cavity.charges("mulliken")
delta = cavity_charges - free_charges

print("\nWater, cc-pVDZ   Mulliken charges (e)")
print("Atom     Psi4 RHF    Maria RHF      QED-RHF      Delta q")
for i, symbol in enumerate(free.symbols):
    print(f"{symbol:<4} {psi4_charges[i]:12.7f} {free_charges[i]:12.7f}"
          f" {cavity_charges[i]:12.7f} {delta[i]:+12.7f}")
print("Negative Delta q means the atom gained electron density.")
