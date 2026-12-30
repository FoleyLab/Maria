import numpy as np
import psi4

import maria
from maria import CQEDCalculator, CQEDConfig

# Keep the water bisector along z in all three calculations.
water = """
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
    quiet=True,
)

calc = CQEDCalculator(config=config)
analysis = calc.analyze(water)

Na, Nb, M = analysis.count_spins()

print(f"Number of alpha electrons in water: {Na}")
print(f"Number of beta electrons in water: {Nb}")
print(f"Spin multiplicity of water: {M}")