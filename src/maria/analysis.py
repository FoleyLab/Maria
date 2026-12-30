"""Atomic populations from a converged CQED-SCF determinant."""

import numpy as np

from .scf import ao_density


class WavefunctionAnalysis:
    """Snapshot the density and AO metadata needed for atom-resolved analysis.

    Use calc.analyze(geometry) or supply an existing Maria SCF result dictionary.
    Atoms follow the Psi4 molecule order. Only all-electron molecules without
    ghost centers are supported.
    """

    def __init__(self, scf_results):
        wfn = scf_results["wfn"]
        mol = wfn.molecule()
        basis = wfn.basisset()
        if basis.n_ecp_core():
            raise NotImplementedError("Population analysis with ECPs is not implemented")
        atoms = range(mol.natom())
        self.nuclear_charges = np.array([mol.Z(i) for i in atoms])
        if np.any(self.nuclear_charges == 0):
            raise NotImplementedError("Population analysis with ghost centers is not implemented")

        self.symbols = tuple(mol.symbol(i) for i in atoms)
        self.basis = basis.name()
        self.reference = scf_results["reference"]
        self.lambda_vector = tuple(scf_results["lambda_vector"])
        self.density = ao_density(scf_results)
        self.overlap = np.array(scf_results["mints"].ao_overlap(), copy=True)
        self.ao_to_atom = np.array([basis.function_to_center(i) for i in range(basis.nbf())])

    def _mulliken(self, matrix):
        """Sum the diagonal of P S by atom without forming the full product."""
        # Keep AO index i and sum over its overlap with every AO j.
        gross_ao = np.einsum("ij,ji->i", matrix, self.overlap)
        # Each AO contributes to the atom that carries its basis function.
        return np.bincount(self.ao_to_atom, weights=gross_ao, minlength=len(self.symbols))

    def _lowdin(self, matrix):
        """A method to perform Löwdin population analysis. 
        
        Arguments:
            matrix: The density matrix to analyze.

        Returns:
            A numpy array containing the Löwdin populations for each atom.

        Key equations:
            1. Compute the symmetric orthogonalization matrix S^(1/2):
                S^(1/2) = U * D^(1/2) * U^T
                where S = U * D * U^T is the eigenvalue decomposition of the overlap matrix S.
            2. Transform the density matrix to the orthogonalized basis:
                P' = S^(1/2) * P * S^(1/2)
            3. Compute the Löwdin populations by summing the diagonal elements of P' for each atom:
                P_Lowdin(atom) = sum_{i in atom} P'_{ii}
        """
        D, U = np.linalg.eigh(self.overlap)
        S_half = U @ np.diag(np.sqrt(D)) @ U.T
        P_prime = S_half @ matrix @ S_half
        gross_ao = np.diagonal(P_prime)
        return np.bincount(self.ao_to_atom, weights=gross_ao, minlength=len(self.symbols))

        raise NotImplementedError("Löwdin populations are a student exercise")

    def _partition(self, matrix, method):
        if method.lower() == "mulliken":
            return self._mulliken(matrix)
        if method.lower() == "lowdin":
            return self._lowdin(matrix)
        raise ValueError(f"Unknown population method {method!r}")

    def populations(self, method="mulliken"):
        """Electron counts per atom, summed over alpha and beta spins."""
        return self._partition(self.density.total, method)

    def charges(self, method="mulliken"):
        """Atomic charges in elementary charge units, positive for electron loss."""
        return self.nuclear_charges - self.populations(method)

    def spin_populations(self, method="mulliken"):
        """Alpha minus beta electron counts per atom."""
        return self._partition(self.density.spin, method)

    def bond_orders(self, method="mayer"):
        """Student exercise: implement spin-resolved Mayer indices for atom pairs."""
        if method.lower() != "mayer":
            raise ValueError(f"Unknown bond order method {method!r}")
        raise NotImplementedError("Mayer bond orders are a student exercise")

    def count_spins(self):
        """
        Function to count the number of alpha and beta electrons in the system

        Arguments:
            self.overlap: Overlap matrix of the system
            self.density.alpha: Alpha spin density matrix of the system
            self.density.beta: Beta spin density matrix of the system

        Returns:
            N_a: Number of alpha electrons
            N_b: Number of beta electrons
            M: Spin multiplicity
        
            Examples:
                >>> analysis = WavefunctionAnalysis(H2O)
                >>> N_a, N_b, M = analysis.count_spins()
                >>> assert np.isclose(N_a, N_b)
                >>> assert np.isclose(N_a, 5)
                >>> assert np.isclose(M, 0)

                >>> analysis = WavefunctionAnalysis(OH)
                >>> N_a, N_b, M = analysis.count_spins()
                >>> assert np.isclose(N_a, 5)
                >>> assert np.isclose(N_b, 4)
                >>> assert np.isclose(M, 1)
        """
        S = self.overlap
        alpha = self.density.alpha
        beta = self.density.beta

        # take the trace of P_s @ S to get number of electrons with spin s
        N_a = np.trace(alpha @ S)
        N_b = np.trace(beta @ S)
        M = N_a - N_b 

        return N_a, N_b, M

