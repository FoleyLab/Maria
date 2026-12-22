"""Where do LiH's first two excited singlet polaritons cross?

Run python examples/qed-ci/lih_mecp.py with Psi4 and maria-qed-native.
The script prints the search history and writes no result files.
"""
import numpy as np
import psi4

from maria import CQEDCalculator, CQEDConfig
from maria.dynamics.mecp import casscf_mecp
from maria.utils import HARTREE_TO_EV

# Start at 1.88 Angstrom, tilted 85 degrees from the cavity polarization.
theta = np.deg2rad(85)
geometry = f"""0 1
Li 0 0 0
H {1.88*np.sin(theta)} 0 {1.88*np.cos(theta)}
units angstrom
symmetry c1
no_reorient
no_com
"""
psi4.set_num_threads(1)
psi4_options = {
    "basis": "6-311g", "scf_type": "pk", "df_scf_guess": False,
    "e_convergence": 1e-10, "d_convergence": 1e-10,
}
config = CQEDConfig(
    lambda_vector=(0., 0., 0.05), omega=3.086 / HARTREE_TO_EV,
    psi4_options=psi4_options, reference="rhf", functional=None,
    charge=0, multiplicity=1, density_fitting=False,
    dispersion_policy="none", quiet=True,
)
calc = CQEDCalculator(config=config)

# Average all three states but close only the gap between roots 1 and 2.
# Keep the photon frame fixed for comparison with QED-CI 864dc59.
result = casscf_mecp(
    calc, geometry, states=(1, 2), active_electrons=4, active_orbitals=9,
    nroots=3, state_weights=(1, 1, 1), spin="singlet", n_photon=1,
    energy_tol=1e-11, gradient_tol=1e-7, tol=1e-9, photon_frame=False,
    trust=0.10, gap_tol=1e-6, seam_tol=5e-4, max_steps=30,
)

print("Step   R (Angstrom)   Angle (deg)    Gap (Eh)    Seam gradient (Eh/Bohr)")
for step, point in enumerate(result.history):
    bond = point.coords_bohr[1] - point.coords_bohr[0]
    length = np.linalg.norm(bond)
    distance = length * psi4.constants.bohr2angstroms
    angle = np.degrees(np.arccos(bond[2] / length))
    print(f"{step:4d}   {distance:12.7f}   {angle:11.6f}   {point.gap:.3e}   {point.seam_norm:.3e}")
if not result.converged:
    raise RuntimeError("MECP search reached the geometry limit")

# The QED-CI crossing has the bond perpendicular to the polarization.
np.testing.assert_allclose(distance, 1.857, atol=0.001)
np.testing.assert_allclose(angle, 90, atol=0.1)
