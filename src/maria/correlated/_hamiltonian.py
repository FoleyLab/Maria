"""Fixed-orbital Pauli–Fierz integrals and an explicit small-space Hamiltonian."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Integrals:
    core_fock: np.ndarray
    eri: np.ndarray
    g: np.ndarray
    d: np.ndarray
    enuc: float
    dc: float
    omega: float
    shift: float
    core_energy: float

    @classmethod
    def transform(cls, ref, space):
        """Transform only inactive + active orbitals, preserving Maria's MO phases."""
        import psi4

        k, n = space.inactive, space.occupied
        c = ref.coefficients[:, :n]
        block = psi4.core.Matrix.from_array(c)
        mints = psi4.core.MintsHelper(ref.wfn.basisset())
        eri = np.asarray(mints.mo_eri(block, block, block, block)).reshape((n,)*4)
        d = np.ascontiguousarray(c.T @ ref.d_ao @ c)
        # Chemists' ERIs with the separable two-body DSE added exactly once.
        for i in range(n):
            eri[i] += d[i, :, None, None] * d
        h = c.T @ (ref.kinetic + ref.potential + ref.quadrupole_pf + ref.scaled_dipole) @ c
        f = h + 2 * np.einsum("iipq->pq", eri[:k, :k]) - np.einsum("piiq->pq", eri[:, :k, :k])
        core = np.trace(h[:k, :k] + f[:k, :k])
        # E_pq E_rs includes delta_qr E_ps. Subtract it in the active one-body term.
        g = f[k:, k:] - 0.5 * np.einsum("prrq->pq", eri[k:, k:, k:, k:])
        shift = ref.displacement - 2 * np.trace(d[:k, :k])
        return cls(np.ascontiguousarray(f), np.ascontiguousarray(eri), np.ascontiguousarray(g),
                   d, ref.nuclear_repulsion, ref.dipole_energy, ref.omega, shift, core)

    def dense(self, strings):
        """Build the zero/one photon blocks independently of the native sigma routine."""
        space = strings.space
        k, m, count = space.inactive, space.orbitals, space.strings
        # A[p,q,I,J] = <I|a†_p a_q|J> in one spin sector.
        a = np.zeros((m, m, count, count))
        target, sign, p, q = strings.table.transpose(2, 0, 1)
        a[p, q, target, np.arange(count)[:, None]] = sign
        # Sum (pq|rs) A_pq[I,J] A_rs[K,L]. Contracting J=K gives
        # the same-spin product, while (I,K),(J,L) gives opposite spins.
        v = self.eri[k:, k:, k:, k:].reshape(m*m, m*m)
        links = a.reshape(m*m, count*count)
        pair = (links.T @ v @ links).reshape((count,)*4)
        same = np.einsum("pq,pqij->ij", self.g, a) + 0.5 * np.einsum("ijjl->il", pair)
        identity = np.eye(count)
        electronic = np.kron(same, identity) + np.kron(identity, same)
        electronic += pair.transpose(0, 2, 1, 3).reshape(electronic.shape)
        diagonal = np.diag_indices(count**2)
        electronic[diagonal] += self.enuc + self.dc + self.core_energy
        dipole = np.einsum("pq,pqij->ij", self.d[k:, k:], a)
        interaction = np.kron(dipole, identity) + np.kron(identity, dipole)
        interaction[diagonal] -= self.shift
        interaction *= -np.sqrt(self.omega / 2)
        excited = electronic.copy()
        excited[diagonal] += self.omega
        return np.block([[electronic, interaction], [interaction, excited]])
