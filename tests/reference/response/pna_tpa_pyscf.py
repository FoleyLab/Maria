"""Independent cavity-free CIS reference for examples/qed-cis/pna_tpa.py.

Run with PySCF and NumPy. Only the nuclear geometry is shared with the
example. Solve for the intermediate response in the particle-hole basis
and integrate the probe orientations numerically, without Maria or Psi4.
"""

import ast
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf, tdscf


def orientations(tensor):
    """Integrate quartic polarization factors over the sphere."""
    linear = circular = 0.0
    nodes, weights = np.polynomial.legendre.leggauss(5)
    for z, weight in zip(nodes, weights):
        rho = np.sqrt(1 - z*z)
        for phi in np.arange(12) * np.pi / 6:
            a, b = np.cos(phi), np.sin(phi)
            radial = np.array([rho*a, rho*b, z])
            theta = np.array([z*a, z*b, -rho])
            azimuth = np.array([-b, a, 0])
            helicity = (theta + 1j * azimuth) / np.sqrt(2)
            linear += weight * abs(radial @ tensor @ radial)**2 / 24
            circular += weight * abs(helicity @ tensor @ helicity)**2 / 24
    return linear, circular


def reference():
    path = Path(__file__).resolve().parents[3] / "examples/qed-cis/pna_tpa.py"
    geometry = next(ast.literal_eval(node.value) for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.Assign) and node.targets[0].id == "PNA")
    atoms = [line for line in geometry.splitlines() if len(line.split()) == 4]
    mol = gto.M(atom="\n".join(atoms), basis="sto-3g", unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    # The singlet TDA A matrix for closed-shell HF is the CIS Hamiltonian.
    a, _ = tdscf.rhf.get_ab(mf)
    no, nv = a.shape[:2]
    a = a.reshape(no*nv, no*nv)
    energies, vectors = np.linalg.eigh(a)
    final = vectors[:, 3].reshape(no, nv)  # fourth excited singlet
    omega = energies[3] / 2
    mu = -mf.mo_coeff.T @ mol.intor_symmetric("int1e_r", comp=3) @ mf.mo_coeff
    source = np.sqrt(2) * mu[:, :no, no:].reshape(3, -1)
    response = np.linalg.solve(a - omega * np.eye(len(a)), source.T)
    tensor = np.empty((3, 3))
    for axis, vector in enumerate(response.T):
        x = vector.reshape(no, nv)
        # Transition density between response vector and final CIS state,
        # with the ground-state expectation removed.
        density = np.zeros_like(mu[0])
        density[:no, :no] = -x @ final.T
        density[no:, no:] = x.T @ final
        tensor[axis] = np.einsum("aij,ij->a", mu, density)
    linear, circular = orientations(tensor + tensor.T)
    # Single beam, Lorentzian peak. Use explicit cgs constants and HWHM.
    hwhm = 0.05 / 27.211386245988
    scale = (4 * np.pi**2 * 0.0072973525693 * (5.29177210903e-9)**5
             * omega**2 / (2.99792458e10 * hwhm * 1e-50))
    return dict(pyscf=pyscf.__version__, excitation_hartree=2*omega,
                abs_mu_x=abs(source[0] @ vectors[:, 3]),
                delta_linear=linear, delta_circular=circular,
                sigma_linear_gm=linear*scale, sigma_circular_gm=circular*scale)


if __name__ == "__main__":
    print(json.dumps(reference(), indent=2))
