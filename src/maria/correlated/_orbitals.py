"""Real CASSCF orbital rotations for a fixed photon displacement."""
from dataclasses import dataclass

import numpy as np

from ._ci_backend import library


@dataclass(frozen=True)
class Operators:
    h: np.ndarray
    eri: np.ndarray
    d: np.ndarray

    @classmethod
    def build(cls, ref, c):
        import psi4

        n = c.shape[1]
        block = psi4.core.Matrix.from_array(c)
        mints = psi4.core.MintsHelper(ref.wfn.basisset())
        eri = np.asarray(mints.mo_eri(block, block, block, block)).reshape((n,)*4)
        d = c.T @ ref.d_ao @ c
        # Add the separable two-body DSE once in chemists' ordering.
        for i in range(n):
            eri[i] += d[i, :, None, None] * d
        h = c.T @ (ref.kinetic + ref.potential + ref.quadrupole_pf + ref.scaled_dipole) @ c
        return cls(h, eri, d)

    def rotate(self, u):
        v = self.eri
        for _ in range(4):
            v = np.tensordot(v, u, axes=(0, 0))
        return Operators(u.T @ self.h @ u, v, u.T @ self.d @ u)

    def expectation(self, densities, omega):
        """Orbital-dependent part of the energy at fixed CI vectors."""
        one, two, mixed = densities
        m = len(one)
        return (np.sum(self.h[:m, :m] * one)
                + 0.5 * np.einsum("ijkl,ijkl", self.eri[:m, :m, :m, :m], two)
                - np.sqrt(omega / 2) * np.sum(self.d[:m, :m] * mixed))


class Rotations:
    """Independent skew generators between inactive, active and external MOs."""

    def __init__(self, n, space, labels):
        self.n = n
        blocks = np.searchsorted([space.inactive, space.occupied], np.arange(n), side="right")
        mask = blocks[:, None] > blocks
        if labels is not None:
            labels = np.asarray(labels)
            if labels.shape != (n,):
                raise ValueError("orbital_symmetry requires one label per orbital")
            mask &= labels[:, None] == labels
        self.a, self.i = np.nonzero(mask)

    def matrix(self, step):
        from scipy.linalg import expm

        k = np.zeros((self.n, self.n))
        k[self.a, self.i] = step
        return expm(k - k.T)

    def derivatives(self, ops, densities, omega):
        """Exact first and second derivatives at fixed CI in C exp(K).

        Symmetrize the spin-free 2-RDM within integral pairs before
        differentiating. The exp(K) second derivative contributes the
        negative symmetric generalized Fock matrix on each row diagonal.
        """
        one, two, mixed = densities
        m = len(one)
        if not len(self.a):
            return np.empty(0), np.empty((0, 0))
        gamma = (two + two.swapaxes(0, 1)) * 0.5
        gamma = (gamma + gamma.swapaxes(2, 3)) * 0.5
        pe = -np.sqrt(omega / 2) * mixed
        v = ops.eri
        f = np.zeros_like(ops.h)
        f[:, :m] = 2 * (ops.h[:, :m] @ one + ops.d[:, :m] @ pe
                        + np.einsum("aklr,iklr->ai", v[:, :m, :m, :m], gamma, optimize=True))
        grad = (f - f.T)[self.a, self.i]
        # Cartesian coefficient Hessian indexed (a,i,b,j), with i,j occupied.
        h = np.einsum("ab,ij->aibj", ops.h, one) + np.einsum("ab,ij->aibj", ops.d, pe)
        h += np.einsum("abkl,ijkl->aibj", v[:, :, :m, :m], gamma, optimize=True)
        h += 2 * np.einsum("akbl,ikjl->aibj", v[:, :m, :, :m], gamma, optimize=True)
        h *= 2
        # Apply the upstream orbital sigma kernel to unit generators. The
        # operators are already in the current MO basis, so U is identity.
        size = len(grad)
        reduced = np.zeros((size, size))
        pairs = np.column_stack((self.a, self.i)).astype(np.int32)
        library().build_sigma_reduced(
            np.eye(self.n), np.ascontiguousarray(f), pairs, np.ascontiguousarray(h),
            np.eye(size), reduced, size, 0, self.n, size, m)
        return grad, (reduced + reduced.T) / 2

    def trial(self, ops, densities, omega, g, h, radius, max_microiterations):
        """Refine a rotation at fixed CI, limiting total path length."""
        u = np.eye(self.n)
        remaining = radius
        predicted = 0.
        target = 0.1 * np.linalg.norm(g)
        value = ops.expectation(densities, omega)
        for micro in range(max_microiterations):
            step = trust_step(g, h, remaining)
            rotation = self.matrix(step)
            trial = ops.rotate(rotation)
            new_value = trial.expectation(densities, omega)
            if micro and new_value >= value:
                break
            predicted -= step @ (g + 0.5 * h @ step)
            u = u @ rotation
            remaining -= np.linalg.norm(step)
            ops, value = trial, new_value
            if remaining < 0.05 * radius or micro + 1 == max_microiterations:
                break
            g, h = self.derivatives(ops, densities, omega)
            if np.linalg.norm(g) <= target:
                break
        return ops, u, predicted, radius - remaining


def trust_step(g, h, radius):
    """Augmented-Hessian step with a trust-region secular solve if needed."""
    from scipy.optimize import brentq

    aug = np.zeros((len(g)+1, len(g)+1))
    aug[1:, 1:] = h
    aug[1:, 0] = aug[0, 1:] = g
    _, vec = np.linalg.eigh(aug)
    if abs(vec[0, 0]) > 1e-12:
        step = vec[1:, 0] / vec[0, 0]
        if np.linalg.norm(step) <= radius:
            return step
    eig, q = np.linalg.eigh(h)
    rhs = -(q.T @ g)
    low = max(0., -eig[0]) + 1e-13

    def norm_error(shift):
        return np.linalg.norm(rhs / (eig + shift)) - radius

    if norm_error(low) <= 0:
        # Hard case: gradient orthogonal to the lowest negative mode.
        y = rhs / (eig + low)
        if eig[0] < 0:
            y[0] = np.copysign(np.sqrt(max(0., radius**2 - y[1:] @ y[1:])), rhs[0])
        return q @ y
    shift = brentq(norm_error, low, low + 2*np.linalg.norm(rhs)/radius)
    return q @ (rhs / (eig + shift))
