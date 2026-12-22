"""Adjoint of the stationary state-averaged orbital and CI equations."""
from dataclasses import replace
from inspect import signature

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from ._hamiltonian import Integrals
from ._orbitals import Operators, Rotations


class ResponseFailure(RuntimeError):
    """Failed response with the final unpreconditioned residual."""

    def __init__(self, stage, iterations, error, tol):
        self.record = dict(converged=False, stage=stage, iterations=iterations,
                           residual=float(error), tolerance=tol)
        super().__init__(f"{stage} response failed after {iterations} iterations, "
                         f"residual {error:.3e}, tolerance {tol:.3e}")


def _rotation_derivative(ops, m, a, i):
    """Differentiate each occupied index in C exp(K), K_ai = -K_ia."""
    def first(t):
        out = np.zeros((m,) * t.ndim)
        rest = (slice(m),) * (t.ndim - 1)
        out[i] = t[(a,) + rest]
        if a < m:
            out[a] = -t[(i,) + rest]
        return out

    h, d, v = map(first, (ops.h, ops.d, ops.eri))
    v += v.swapaxes(0, 1)
    v += v.transpose(2, 3, 0, 1)
    return Operators(h + h.T, v, d + d.T)


def _solve(product, rhs, diagonal, tol, limit, stage):
    """Preconditioned Krylov solve with an explicit unpreconditioned residual."""
    if np.linalg.norm(rhs) <= tol:
        return np.zeros_like(rhs), 0, float(np.linalg.norm(rhs))
    shape = (len(rhs),) * 2
    scale = np.maximum(abs(diagonal), 1e-5)
    history = []
    # SciPy 1.11 uses tol for the relative tolerance.
    relative = {"rtol" if "rtol" in signature(gmres).parameters else "tol": 0.}
    solution, info = gmres(
        LinearOperator(shape, matvec=product, dtype=float), rhs,
        M=LinearOperator(shape, matvec=lambda x: x / scale, dtype=float),
        atol=tol, restart=min(100, limit), maxiter=limit,
        callback=history.append, callback_type="legacy", **relative)
    error = np.linalg.norm(product(solution) - rhs)
    if info or not np.isfinite(error) or error > tol:
        raise ResponseFailure(stage, len(history), error, tol)
    return solution, len(history), float(error)


class Response:
    """Shared Hessian blocks for properties of one optimized wavefunction."""

    def __init__(self, job):
        import psi4

        ci = job.ci
        self.strings = ci._strings
        space = self.strings.space
        self.roots = roots = np.flatnonzero(job.state_weights)
        self.scale = np.sqrt(2 * job.state_weights[roots])
        self.vectors = ci.ci_vectors[roots]
        self.energies = ci.energies[roots]
        ref = ci.reference
        nao, n = ci.orbitals.shape
        if n != nao:
            raise NotImplementedError("Derivatives require a full-rank AO overlap")
        self.rot = rot = Rotations(n, space, None)
        size = len(rot.a)
        storage = (8*n**4 + 3*size**2 + (size+110)*self.vectors.size
                   + size*ci.nroots**2 + ci.nroots*ci.ci_vectors.size)
        if 8 * storage > psi4.get_memory():
            raise MemoryError("CASSCF response exceeds the Psi4 memory budget")
        ops = Operators.build(ref, ci.orbitals)
        self.ints = Integrals.from_mo(ref, space, ops)
        self.average = (job.average_one_rdm(), job.average_two_rdm(),
                        job.average_photon_electron_rdm())
        grad, self.hessian = rot.derivatives(ops, self.average, ref.omega)
        if np.linalg.norm(grad) > job.gradient_tol + 1e-10:
            raise RuntimeError("Derivatives require stationarity in all orbital rotations")

        # Equal-weight internal root rotations cancel in the ensemble. Unequal
        # weights require retaining their response, even for a zero-weight partner.
        self.projectors = []
        for k in roots:
            same = job.state_weights == job.state_weights[k]
            if np.any(~same & (abs(ci.energies - ci.energies[k]) < 1e-10)):
                raise ValueError("Degenerate ensemble roots require equal weights")
            self.projectors.append(ci.ci_vectors[same])

        self.cross = np.empty((size, len(roots), space.dimension))
        self.rhs = np.empty((size, ci.nroots, ci.nroots))
        photon = np.repeat(np.arange(space.n_photon+1), space.strings**2) * ref.omega
        for p, (a, i) in enumerate(zip(rot.a, rot.i)):
            delta = _rotation_derivative(ops, space.occupied, a, i)
            ints = Integrals.from_mo(ref, space, delta)
            # Only the electronic and interaction blocks vary. Keep omega in
            # the ladder prefactor and subtract the fixed photon diagonal.
            ints = replace(ints, enuc=0., dc=0., shift=ints.shift-ref.displacement)
            b = self.strings.sigma(ints, ci.ci_vectors) - photon * ci.ci_vectors
            self.rhs[p] = b @ ci.ci_vectors.T
            self.cross[p] = self.project(b[roots]) * self.scale[:, None]

    def project(self, rows):
        return np.array([v - (q @ v) @ q for v, q in zip(rows, self.projectors)])

    def product(self, x):
        size = len(self.rot.a)
        k = x[:size]
        z = x[size:].reshape(self.vectors.shape)
        y = self.project(z)
        sigma = self.strings.sigma(self.ints, y) - self.energies[:, None] * y
        top = self.hessian @ k + np.einsum("pri,ri->p", self.cross, y)
        bottom = self.project(sigma) + z - y + np.einsum("p,pri->ri", k, self.cross)
        return np.concatenate((top, bottom.ravel()))

    def solve(self, i, j, connection, tol, limit):
        rot = self.rot
        rhs = self.rhs[:, i, j] + (connection - connection.T)[rot.a, rot.i]
        diagonal = self.strings.diagonal - self.energies[:, None]
        x, iterations, error = _solve(
            self.product, np.r_[-rhs, np.zeros(self.vectors.size)],
            np.r_[self.hessian.diagonal(), diagonal.ravel()], tol, limit, "CASSCF")
        k = np.zeros_like(connection)
        k[rot.a, rot.i] = x[:len(rhs)]
        z = self.project(x[len(rhs):].reshape(self.vectors.shape))
        return k - k.T, z * self.scale[:, None], iterations, error
