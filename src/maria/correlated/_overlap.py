"""Cross-geometry overlaps of real electron-photon CI states."""

import numpy as np
from scipy.special import eval_genlaguerre, gammaln


def _photon_overlap(a, b, count, photon_frame):
    """Project the infinite oscillator displacement onto the retained levels."""
    if not photon_frame or a.photon_basis == "number" or not any(a.lambda_vector):
        return None  # identity
    delta = b.displacement - a.displacement + np.dot(
        a.lambda_vector, b.nuclear_dipole - a.nuclear_dipole)
    if delta == 0:
        return None
    if a.omega == 0:
        raise ValueError("Use photon_frame=False for a zero-frequency DSE-only model")
    shift = delta / np.sqrt(2 * a.omega)
    # <m|exp[shift (b† - b)]|n>. Truncating the ladder operators before
    # exponentiation would incorrectly preserve norm at the upper cutoff.
    m, n = np.ogrid[:count, :count]
    low, high = np.minimum(m, n), np.maximum(m, n)
    order = high - low
    scale = np.exp((gammaln(low+1) - gammaln(high+1) - shift**2)/2
                   + order * np.log(abs(shift)))
    sign = np.where(m >= n, np.sign(shift), -np.sign(shift)) ** order
    return sign * scale * eval_genlaguerre(low, order, shift**2)


def state_overlaps(left, right, photon_frame):
    import psi4

    if not isinstance(photon_frame, bool):
        raise ValueError("photon_frame must be boolean")
    a, b = left.reference, right.reference
    if left._strings.space != right._strings.space:
        raise ValueError("Overlaps require matching active spaces, cores and photon cutoffs")
    if (a.photon_basis, a.omega, a.lambda_vector) != (b.photon_basis, b.omega, b.lambda_vector):
        raise ValueError("Overlaps require the same cavity settings and photon basis")
    ma, mb = a.wfn.molecule(), b.wfn.molecule()
    if ma.natom() != mb.natom() or any(ma.Z(i) != mb.Z(i) for i in range(ma.natom())):
        raise ValueError("Overlaps require the same atoms in the same order")

    # Both spin sectors share the same string table. Compute one row of
    # determinant minors at a time, never the full CI-by-CI overlap matrix.
    count = left.n_photon + 1
    size = left.ci_blocks.shape[-1]
    if 8 * (6*count**2 + 3*count*size**2 + size*a.ndocc**2) > psi4.get_memory():
        raise MemoryError("State overlaps exceed the Psi4 memory budget")
    photon = _photon_overlap(a, b, count, photon_frame)
    basis_a, basis_b = a.wfn.basisset(), b.wfn.basisset()
    cross = np.asarray(psi4.core.MintsHelper(basis_a).ao_overlap(basis_a, basis_b))
    end = left.inactive_orbitals + left.active_orbitals
    mo = left.orbitals[:, :end].T @ cross @ right.orbitals[:, :end]
    core = np.broadcast_to(np.arange(left.inactive_orbitals), (size, left.inactive_orbitals))
    occupied = np.column_stack((core, left.string_occupations))
    det = np.empty((size, size))
    for i, row in enumerate(occupied):
        det[i] = np.linalg.det(mo[row[:, None], occupied[:, None, :]])

    result = np.empty((left.nroots, right.nroots))
    for j, blocks in enumerate(right.ci_blocks):
        transformed = (det @ blocks @ det.T).reshape(count, -1)
        if photon is not None:
            transformed = photon @ transformed
        result[:, j] = left.ci_vectors @ transformed.ravel()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite CI overlap")
    return result
