"""Analytic Pauli–Fierz CASSCF derivatives in a symmetric overlap gauge."""
import numpy as np

from ._ci_backend import Space
from ._orbitals import Operators, Rotations
from ._response import _solve


def _transform(t, c, dc=None):
    """AO transform, or its product rule with one differentiated coefficient."""
    if dc is None:
        for _ in range(t.ndim):
            t = np.tensordot(t, c, axes=(0, 1))
        return t
    result = 0.
    for axis in range(t.ndim):
        term = t
        for index in range(t.ndim):
            term = np.tensordot(term, dc if index == axis else c, axes=(0, 1))
        result = result + term
    return result


def _ladder(bra, ket, sectors, sign=1):
    a, b = bra.reshape(sectors, -1), ket.reshape(sectors, -1)
    return np.sqrt(np.arange(1, sectors)) @ (
        np.sum(a[1:] * b[:-1], axis=1) + sign * np.sum(a[:-1] * b[1:], axis=1))


def _effective(job, i, j, k, z):
    """Transition density plus orbital and CI adjoints of the weighted energy."""
    ctx = job._response
    m = ctx.strings.space.occupied
    c = job.orbitals[:, :m]
    dc = job.orbitals @ k[:, :m]
    vectors = job.ci_vectors
    ladder = _ladder(vectors[i], vectors[j], job.n_photon+1)
    for root, row in zip(ctx.roots, z):
        ladder += _ladder(vectors[root], row, job.n_photon+1)
    values = []
    for kind, avg in zip(("one", "two", "mixed"), ctx.average):
        t = ctx.strings.rdm(vectors, i, j, kind)
        for root, row in zip(ctx.roots, z):
            t += ctx.strings.rdm(np.stack((vectors[root], row)), 0, 1, kind)
        values.append(_transform(t, c) + _transform(avg, c, dc))
    return (*values, ladder)


def _hf_response(ref, scale, tol, limit):
    """Adjoint for x = 2 Tr(P d). Eliminate x from the RHF Hessian."""
    c, m = ref.coefficients, ref.ndocc
    rot = Rotations(c.shape[1], Space(0, 0, m, 0), None)
    one = 2 * np.eye(m)
    two = np.einsum("ij,kl->ijkl", one, one) - .5*np.einsum("il,kj->ijkl", one, one)
    ops = Operators.build(ref, c)
    _, h = rot.derivatives(ops, (one, two, np.zeros_like(one)), ref.omega)
    dx = 4 * ops.d[rot.a, rot.i]
    h -= np.outer(dx, dx)
    step, iterations, error = _solve(h.__matmul__, -scale*dx, h.diagonal(), tol, limit, "RHF")
    k = np.zeros((len(ops.h), m))
    k[rot.a, rot.i] = step
    dc = c @ k
    return (_transform(one, c[:, :m], dc), _transform(two, c[:, :m], dc),
            scale - dx @ step, iterations, error)


def evaluate(job, i, j, full, photon_frame, tol, limit, *,
             omit_hf_response=False, omit_photon_nuclei=False):
    """Return the gradient or undivided coupling numerator and diagnostics.

    The two omissions are private negative controls for the gradient paper.
    Both deliberately break derivative identities. Public calls retain all terms.
    """
    import psi4

    ref, c = job.reference, job.orbitals
    gap = job.energies[j] - job.energies[i]
    connection = np.zeros((c.shape[1],)*2)
    if full:
        transition = job.one_rdm(i, j)
        m = len(transition)
        connection[:m, :m] = gap * transition
    k, z, iterations, error = job._response.solve(i, j, connection, tol, limit)
    one, two, mixed, ladder = _effective(job, i, j, k, z)
    omega, x, d = ref.omega, ref.displacement, ref.d_ao
    # Derivative of -x d + x²/2 + sqrt(omega/2) x (b+b†).
    scale = x * (i == j) - np.sum(one*d) + np.sqrt(omega/2)*ladder
    hf_iterations, hf_error = 0, 0.
    extra = np.zeros_like(d)
    if ref.photon_basis == "coherent":
        # The moving photon basis follows the total HF dipole, including nuclei.
        nuclear = 0.
        if photon_frame and i != j and omega > 0:
            nuclear = gap * _ladder(job.ci_vectors[i], job.ci_vectors[j],
                                    job.n_photon+1, -1) / np.sqrt(2*omega)
        if any(ref.lambda_vector):
            p, q, factor, hf_iterations, hf_error = _hf_response(
                ref, scale+nuclear, tol, limit)
            if omit_hf_response:
                factor = scale + nuclear
            else:
                one += p
                two += q
            extra = factor * 2 * ref.density
        if omit_photon_nuclei:
            nuclear = 0.
    else:
        nuclear = -scale  # x = -lambda . mu_nuc

    one = (one + one.T) / 2
    two = (two + two.swapaxes(0, 1)) / 2
    two = (two + two.swapaxes(2, 3)) / 2
    two = (two + two.transpose(2, 3, 0, 1)) / 2
    dip = extra - x*one - np.sqrt(omega/2)*(mixed + mixed.T)/2
    dip += np.einsum("ijkl,kl->ij", two, d)
    basis = ref.wfn.basisset()
    mol = ref.wfn.molecule()
    mints = psi4.core.MintsHelper(basis)
    eri = np.asarray(mints.ao_eri()).reshape(two.shape)
    # Symmetric metric transport dC = -C C^T S' C / 2 for every AO index.
    f = (ref.kinetic + ref.potential + ref.quadrupole_pf) @ one + d @ dip
    f += np.einsum("aklr,iklr->ai", eri, two, optimize=True)
    pulay = -c @ c.T @ f
    del eri
    lam = np.asarray(ref.lambda_vector)
    result = np.array(mol.nuclear_repulsion_energy_deriv1()) * (i == j)
    if any(lam):
        multipoles = np.asarray(mints.multipole_grad(
            psi4.core.Matrix.from_array(one), 2, [0., 0., 0.]))
        a, b, e = lam
        quad = np.array([a*a/2, a*b, a*e, b*b/2, b*e, e*e/2])
        result -= (multipoles[:, 3:9] @ quad).reshape(-1, 3)
        result += (np.asarray(mints.multipole_grad(
            psi4.core.Matrix.from_array(dip), 1, [0., 0., 0.]))[:, :3] @ lam).reshape(-1, 3)
    if full:
        # The antisymmetric connection discards the symmetric S'/2 part.
        tau = c @ ((connection - connection.T)/2) @ c.T
        nabla = np.asarray(mints.ao_nabla())
        centers = np.array([basis.function_to_center(p) for p in range(len(c))])
    for atom in range(mol.natom()):
        result[atom] += nuclear * mol.Z(atom) * lam
        if full:
            result[atom] -= np.einsum("xij,ij->x", nabla[:, :, centers == atom],
                                      tau[:, centers == atom])
        for name, density in (("KINETIC", one), ("POTENTIAL", one), ("OVERLAP", pulay)):
            result[atom] += np.einsum("xij,ij->x", np.asarray(mints.ao_oei_deriv1(name, atom)),
                                      density)
        for axis, deriv in enumerate(mints.ao_tei_deriv1(atom)):
            result[atom, axis] += .5 * np.dot(np.asarray(deriv).ravel(), two.ravel())
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite CASSCF derivative")
    return result, dict(converged=True, iterations=iterations, residual=error,
                        hf_iterations=hf_iterations, hf_residual=hf_error, tolerance=tol)
