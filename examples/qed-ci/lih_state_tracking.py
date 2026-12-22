"""How does a LiH polariton change character as the bond stretches?

Run python examples/qed-ci/lih_state_tracking.py with Psi4 and maria-qed-native.
The script prints state assignments and phase-aligned transition dipoles.
It writes no result files.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from maria import CQEDCalculator, CQEDConfig


def geometry(distance):
    return f"""0 1
Li 0 0 0
H  0 0 {distance}
units angstrom
symmetry c1
no_reorient
no_com
"""


psi4_options = {
    "basis": "sto-3g", "scf_type": "pk",
    "e_convergence": 1e-10, "d_convergence": 1e-10,
}
config = CQEDConfig(
    lambda_vector=(0., 0., 0.05), omega=0.12,
    psi4_options=psi4_options, reference="rhf", functional=None,
    charge=0, multiplicity=1, density_fitting=False,
    dispersion_policy="none", quiet=True,
)
calc = CQEDCalculator(config=config)

# Track all three singlets together so two labels cannot select the same root.
previous = None
roots = np.arange(3)
phases = np.ones(3)
print("R (Angstrom)  Root  |Overlap|   P(1 photon)   Transition z (e Bohr)")
for distance in np.linspace(1.4, 2.1, 8):
    job = calc.casscf(
        geometry(distance), active_electrons=2, active_orbitals=2,
        spin="singlet", nroots=3, state_weights=(1, 1, 1), n_photon=1,
        orbital_guess=None if previous is None else previous.orbitals,
    )
    if not job.converged:
        raise RuntimeError(job.reason)

    if previous is None:
        matched = np.ones(3)
    else:
        # Adjacent jobs use different MOs and coherent photon displacements.
        overlap = previous.ci.state_overlaps(job.ci)[roots]
        rows, roots = linear_sum_assignment(-abs(overlap))
        matched = overlap[rows, roots]
        if min(abs(matched)) < 0.9:  # A check specific to this short scan.
            raise RuntimeError("Inspect state mixing or reduce the distance step")
        phases *= np.sign(matched)

    # Follow the state that started as root 1. Its one-photon weight can
    # change even when the overlap with the preceding state stays large.
    target = roots[1]
    weight = job.photon_weights[target, 1]
    mu_z = phases[0] * phases[1] * job.dipoles[roots[0], target, 2]
    score = f"{abs(matched[1]):.5f}" if previous is not None else "   --  "
    print(f"{distance:12.2f}  {target:4d}  {score:>9}   {weight:11.6f}   {mu_z:21.7f}")

    # The unnormalized sector density counts four electrons times its weight.
    sector = job.one_rdm(target, photon=1)
    np.testing.assert_allclose(np.trace(sector), 4 * weight, atol=1e-10)
    previous = job
