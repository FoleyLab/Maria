"""How do the two lowest LiH polaritons respond to a bond stretch?

Run python examples/qed-ci/lih_derivatives.py with Psi4 and maria-qed-native.
The script prints derivatives along the bond and writes no result files.
"""
import numpy as np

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
    "basis": "sto-3g", "scf_type": "pk",
    "e_convergence": 1e-10, "d_convergence": 1e-10,
}
config = CQEDConfig(
    lambda_vector=(0., 0., .05), omega=.12, psi4_options=psi4_options,
    reference="rhf", charge=0, multiplicity=1, density_fitting=False,
    dispersion_policy="none", quiet=True,
)
calc = CQEDCalculator(config=config)
job = calc.casscf(geometry, active_electrons=2, active_orbitals=2,
                  nroots=2, state_weights=(1, 1), n_photon=1)
if not job.converged:
    raise RuntimeError(job.reason)

# Moving H along +z increases the bond length. A negative slope means
# stretching lowers the energy locally. Rigid translation leaves it unchanged.
for state in range(2):
    gradient = job.gradient(state)
    print(f"State {state} bond slope (Eh/Bohr)  {gradient[1, 2]: .9f}")
    np.testing.assert_allclose(gradient.sum(axis=0), 0., atol=1e-8)

# The sign depends on the relative phase of the two CI vectors.
full = job.derivative_coupling(0, 1)
etf = job.derivative_coupling(0, 1, form="etf")
scaled = job.derivative_coupling(0, 1, form="scaled")
print(f"Full H z coupling (1/Bohr)  {full[1, 2]: .9f}")
print(f"ETF  H z coupling (1/Bohr)  {etf[1, 2]: .9f}")
np.testing.assert_allclose(scaled, (job.energies[1]-job.energies[0])*full, atol=1e-10)
