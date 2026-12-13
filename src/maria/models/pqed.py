"""Single-mode length-gauge Pauli–Fierz model in an electronic eigenbasis."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


def _hermitian(array, shape, name):
    matrix = np.asarray(array)
    if (matrix.shape != shape or not np.all(np.isfinite(matrix))
            or not np.allclose(matrix, matrix.conj().swapaxes(-1, -2), rtol=1e-9, atol=1e-10)):
        raise ValueError(f"{name} must be finite and Hermitian with shape {shape}")
    return matrix


@dataclass
class PQEDResults:
    """Dressed states, ordered by energy, with eigenvectors stored as columns.

    Each photon block contains the input electronic states in their original
    order. reference_weights[p, n] is the weight of |0,n> in root p.
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    excitation_energies: np.ndarray
    state_dipoles: np.ndarray
    reference_weights: np.ndarray
    photon_numbers: np.ndarray
    oscillator_strengths: np.ndarray

    def polariton_indices(self, count=2, photon_state=1):
        """Select excited roots by bare photon weight, then order by energy."""
        if not 1 <= photon_state < self.reference_weights.shape[1]:
            raise ValueError("photon_state must be a retained positive photon number")
        if not 1 <= count < len(self.eigenvalues):
            raise ValueError("count must be between one and the number of excited states")
        weights = self.reference_weights[1:, photon_state]
        return sorted((np.argsort(weights)[-count:] + 1).tolist())


class PQEDModel:
    """Dense parametrized QED from adiabatic energies and molecular dipoles.

    Supply energies in Hartree with the ground state first, and dipoles
    [axis, i, j] in a.u. including permanent moments, in one phase convention.
    omega is the mode energy in Hartree and lambda_vector the three Cartesian
    couplings in a.u. n_photon is the largest retained Fock occupation.

    By default displace the mode using the input ground-state dipole. Set
    center=False for the undisplaced number basis. The default DSE is half
    the matrix square of the retained, possibly centered coupled dipole D.
    To use a separately projected DSE, supply dse_matrix in Hartree including
    the factor 1/2 and coupling, in the same displacement convention.
    """

    def __init__(self, energies, state_dipoles, *, omega, lambda_vector,
                 n_photon=1, center=True, dse_matrix=None):
        energies = np.asarray(energies)
        if (energies.ndim != 1 or not energies.size or not np.isrealobj(energies)
                or not np.all(np.isfinite(energies)) or np.any(energies[1:] <= energies[0])):
            raise ValueError("energies must be finite with a unique ground state first")
        if not np.isscalar(omega) or not np.isrealobj(omega) or not np.isfinite(omega) or omega <= 0:
            raise ValueError("omega must be positive and finite")
        if not isinstance(n_photon, Integral) or n_photon < 0:
            raise ValueError("n_photon must be a nonnegative integer")
        coupling = np.asarray(lambda_vector)
        if coupling.shape != (3,) or not np.isrealobj(coupling) or not np.all(np.isfinite(coupling)):
            raise ValueError("lambda_vector must have three finite real components")
        size = energies.size
        self.energies = energies.astype(float)
        self.omega = float(omega)
        self.n_photon = int(n_photon)
        self.state_dipoles = _hermitian(state_dipoles, (3, size, size), "state_dipoles").copy()
        self.coupled_dipole = np.einsum("x,xij->ij", coupling.astype(float), self.state_dipoles)
        if center:
            self.coupled_dipole[np.diag_indices(size)] -= self.coupled_dipole[0, 0]
        if dse_matrix is None:
            self.dse_matrix = (self.coupled_dipole @ self.coupled_dipole) / 2
        else:
            self.dse_matrix = _hermitian(dse_matrix, (size, size), "dse_matrix").copy()

    def build_dense_hamiltonian(self):
        """Photon-major blocks, with the common photon zero-point energy omitted."""
        m = self.energies.size
        dim = m * (self.n_photon + 1)
        dtype = np.result_type(self.coupled_dipole, self.dse_matrix)
        h = np.zeros((dim, dim), dtype=dtype)
        for n in range(self.n_photon + 1):
            block = slice(n * m, (n + 1) * m)
            h[block, block] = self.dse_matrix + np.diag(self.energies + n * self.omega)
            if n:
                previous = slice((n - 1) * m, n * m)
                hop = -np.sqrt(n * self.omega / 2) * self.coupled_dipole
                h[previous, block] = hop
                h[block, previous] = hop.conj().T
        return h

    def kernel(self):
        """Diagonalize and transform the original probe dipoles at fixed photon number."""
        values, u = np.linalg.eigh(self.build_dense_hamiltonian())
        gaps = values - values[0]
        blocks = u.reshape(self.n_photon + 1, self.energies.size, len(values))
        probabilities = np.abs(blocks)**2
        dipoles = np.empty((3, len(values), len(values)), dtype=np.result_type(u, self.state_dipoles))
        for axis, mu in enumerate(self.state_dipoles):
            dipoles[axis] = u.conj().T @ (mu @ blocks).reshape(u.shape)
        return PQEDResults(
            eigenvalues=values, eigenvectors=u, excitation_energies=gaps,
            state_dipoles=dipoles, reference_weights=probabilities[:, 0, :].T,
            photon_numbers=np.arange(self.n_photon + 1) @ probabilities.sum(axis=1),
            oscillator_strengths=(2 / 3) * gaps * np.sum(np.abs(dipoles[:, 0])**2, axis=0),
        )
