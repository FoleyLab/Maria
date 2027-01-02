"""Analytic gradient target for coherent-state QED-UHF and QED-UKS.

Use real AO matrices and one occupied electron per spin orbital. For
sigma in {a, b}, let D_sigma = C_occ,sigma C_occ,sigma^T and D = Da + Db.
With Psi4's signed electronic dipoles mu_i and quadrupoles Q_ij, define

    d = sum_i lambda_i mu_i
    Q_PF = -1/2 sum_ij lambda_i lambda_j Q_ij

The double sum counts mixed components twice (Psi4 order xx, xy, xz,
yy, yz, zz). In CQEDUSCF the coherent displacement cancels the direct
dipole term. The remaining cavity energy and spin Fock correction are

    E_cav = Tr(D Q_PF) - 1/2 sum_sigma Tr(D_sigma d D_sigma d)
    F_cav,sigma = Q_PF - d D_sigma d

For nuclear Cartesian coordinate X in Bohr at fixed lambda, primes denote
explicit AO integral derivatives. At SCF stationarity (gradient in Eh/Bohr),

    G_X = G_canonical,X + Tr(D Q_PF') - sum_sigma Tr(D_sigma d D_sigma d')
    G_canonical,X = (partial E_ordinary / partial X)_Da,Db
                    - sum_sigma Tr(W_sigma S')
    W_sigma = C_occ,sigma diag(eps_occ,sigma) C_occ,sigma^T

E_ordinary includes nuclear repulsion and the ordinary HF or KS terms
(including XC grid derivatives for UKS). S is the AO overlap. Use the
converged CQED coefficients, densities and orbital energies for BOTH spins
in psi4.core.scfgrad. It supplies G_canonical including the overlap term.
No separate density response or second Pulay correction is needed.

Contract multipole_grad with D for the quadrupole term. For the dipole
term pass -(Da d Da + Db d Db) to dipole_grad and project its three
columns onto lambda. There is no opposite-spin exchange or functional
exchange fraction in this term. Da = Db recovers the restricted factor
of two. At zero coupling both explicit terms vanish and G reduces to
the ordinary Psi4 UHF/UKS gradient.
"""
# Ported from cqed-scf (https://github.com/FoleyLab/cqed-scf), src/cqed_scf/ugradients.py.
# Copyright (c) the Maria contributors. Distributed under GPL-3.0; see LICENSE.

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import opt_einsum as oe
import psi4
from maria.config import CQEDConfig
from maria.scf import ao_density
from maria.utils import output


class CQEDUGradient:
    """Placeholder unrestricted gradient driver.

    The planned input is the spin-resolved result from CQEDUSCF. Return
    canonical_grad, quadrupole_grad, dipole_dipole_grad and total_grad as
    (natom, 3) arrays, following CQEDGradient.
    """

    def __init__(self, config: CQEDConfig, canonical: str = "psi4", debug: bool = False):
        self.config = config
        self.canonical = canonical
        self.debug = debug
        self.lambda_vector = config.lambda_vector

    def compute(self, scf_results: Mapping[str, Any]):
        """Compute future unrestricted CQED gradients."""
        output.method_banner("scf_gradient")
        # collect the spin-resolved densities and converged SCF quantities
        density = ao_density(scf_results)
        total_density = density.total
        Da = density.alpha
        Db = density.beta
        Ca = scf_results["Ca"]
        Cb = scf_results["Cb"]
        Coa = scf_results["Coa"]
        Cob = scf_results["Cob"]
        Fa = scf_results["Fa"]
        Fb = scf_results["Fb"]
        wfn = scf_results["wfn"]

        # update the wavefunction object with the current CQED-SCF state for future Psi4 gradient calls
        wfn = self._update_wfn_with_cqed(wfn, scf_results)

        # grab d_exp from scf_results
        d_exp = scf_results["d_exp"]

        # get mints object from scf_results
        mints = scf_results["mints"]

        # call canonical gradient driver with updated wavefunction and densities
        canonical_grad = np.array(psi4.core.scfgrad(wfn), copy=True)

        dse_grad = self._quadrupole_gradient(scf_results, total_density)


    def _update_wfn_with_cqed(self, wfn, scf_results):
        """ Update a Psi4 wavefunction's C, D, and eps to reflect the current CQED-SCF state. This is needed for gradients and future SAPT0 integrals. """

        Ca = scf_results["Ca"]
        Cb = scf_results["Cb"]
        Da = scf_results["Da"]
        Db = scf_results["Db"]
        Fa = scf_results["Fa"]
        Fb = scf_results["Fb"]
        eps_a = scf_results["orbital_energies_a"]
        eps_b = scf_results["orbital_energies_b"]
        wfn.Ca().nph[0][:, :] = Ca
        wfn.Cb().nph[0][:, :] = Cb
        wfn.Da().nph[0][:, :] = Da
        wfn.Db().nph[0][:, :] = Db
        wfn.Fa().nph[0][:, :] = Fa
        wfn.Fb().nph[0][:, :] = Fb
        wfn.epsilon_a().nph[0][:] = eps_a
        wfn.epsilon_b().nph[0][:] = eps_b

        return wfn

    def _quadrupole_gradient(self, scf, total_density):
        mints = scf["mints"]
        natom = scf["natom"]
        lam = self.lambda_vector

        multipole = np.asarray(
            mints.multipole_grad(
                psi4.core.Matrix.from_array(total_density),
                2,
                [0.0, 0.0, 0.0],
            )
        )
        #==========================
        # Quadrupole contribution 
        #==========================

        # define coefficient vector
        lx, ly, lz = lam
        coeffs = np.array([
            -0.5 * lx**2, -lx * ly, -lx * lz,
            -0.5 * ly**2, -ly * lz,
            -0.5 * lz**2
        ])

        dse_grad = multipole[:, 3:9] @ coeffs
        dse_grad = dse_grad.reshape((natom, 3))
        if self.debug:
            print("\nQuadrupole gradient:\n", dse_grad)

        return dse_grad

    
    def _dipole_dipole_gradient(self, scf, Da, Db):
        # The two identical closed-shell spin channels each contribute exchange.
  
        d_ao = scf["d_ao"]
        mints = scf["mints"]
        natom = scf["natom"]
        lam = self.lambda_vector

        #dipole term form `-(Da @ d_ao @ Da + Db @ d_ao @ Db)`, symmetrize, convert
        #to a Psi4 Matrix, then contract `mints.dipole_grad(matrix)` with the
        #coupling vector and reshape to (natom, 3). Return all four component keys
        #listed on the class. Check that the components sum to the total.

        dd_matrix = -(Da @ d_ao @ Da + Db @ d_ao @ Db)
        dd_matrix = 0.5 * (dd_matrix + dd_matrix.T)
        dd_matrix = psi4.core.Matrix.from_array(dd_matrix)

        dipole_grad = np.asarray(mints.dipole_grad(dd_matrix))

        # Project onto the cavity coupling vector
        grad = (dipole_grad @ lam).reshape((natom, 3))

        if self.debug:
            print("\nDipole–dipole gradient:\n", grad)

        return grad

        


        



        raise NotImplementedError(
            "CQEDUGradient is an architecture placeholder. "
            "Unrestricted CQED gradient physics has not been implemented yet."
        )


CQEDUHFGradient = CQEDUGradient
