"""Finite electronic and photon basis controls for the pQED model."""

import numpy as np
import pytest

from maria.models import PQEDModel
from maria.spectroscopy import compute_tpa_sos


ENERGIES = np.array([-3., -2.65, -2.48])
MU = np.array([
    [[1., 2., 0.], [2., -1., 0.6], [0., 0.6, -0.5]],
    [[0., 0., 1j], [0., 0., -0.4], [-1j, -0.4, 0.]],
    np.eye(3),
])
OPTIONS = dict(omega=0.34, lambda_vector=(0.02, -0.01, 0.03), n_photon=2)


@pytest.mark.parametrize("center", [False, True])
def test_kronecker_operator_and_probe(center):
    model = PQEDModel(ENERGIES, MU, center=center, **OPTIONS)
    eye = np.eye(3)
    b = np.diag(np.sqrt([1., 2.]), 1)
    d = sum(w * m for w, m in zip(OPTIONS["lambda_vector"], MU))
    if center:
        d = d - d[0, 0] * eye
    h = (np.kron(eye, np.diag(ENERGIES) + d @ d / 2)
         + np.kron(0.34 * b.T @ b, eye)
         - np.sqrt(0.17) * np.kron(b + b.T, d))
    np.testing.assert_allclose(model.build_dense_hamiltonian(), h, atol=1e-14)
    result = model.kernel()
    u = result.eigenvectors
    np.testing.assert_allclose(h @ u, u * result.eigenvalues, atol=1e-13)
    for axis, mu in enumerate(MU):
        np.testing.assert_allclose(result.state_dipoles[axis], u.conj().T @ np.kron(eye, mu) @ u,
                                   atol=1e-13)
    np.testing.assert_allclose(result.reference_weights, abs(u[::3].T)**2)
    np.testing.assert_allclose(result.photon_numbers, np.repeat([0, 1, 2], 3) @ abs(u)**2)
    assert result.excitation_energies[0] == 0


def test_projected_dse_retains_omitted_intermediate():
    full = PQEDModel(ENERGIES, MU, **OPTIONS)
    args = (ENERGIES[:2], MU[:, :2, :2])
    truncated = PQEDModel(*args, **OPTIONS)
    projected = PQEDModel(*args, dse_matrix=full.dse_matrix[:2, :2], **OPTIONS)
    omitted = full.coupled_dipole[:2, 2:]
    np.testing.assert_allclose(projected.dse_matrix - truncated.dse_matrix,
                               omitted @ omitted.conj().T / 2, atol=1e-15)
    keep = [0, 1, 3, 4, 6, 7]
    np.testing.assert_allclose(projected.build_dense_hamiltonian(),
                               full.build_dense_hamiltonian()[np.ix_(keep, keep)])


def test_zero_coupling_resonant_pair():
    states = PQEDModel(ENERGIES, MU, omega=0.35, lambda_vector=(0, 0, 0)).kernel()
    pair = np.flatnonzero(np.isclose(states.excitation_energies, 0.35))
    assert len(pair) == 2
    bare = compute_tpa_sos(ENERGIES, MU, final_states=[1])
    dressed = compute_tpa_sos(states.excitation_energies, states.state_dipoles, final_states=pair)
    assert dressed.sigma_linear_gm.sum() == pytest.approx(bare.sigma_linear_gm[0])


def test_centered_shift_and_electronic_phase_invariance():
    phase = np.exp(1j * np.array([0.1, 0.3, -0.6]))
    moved = phase.conj()[:, None] * MU * phase + np.arange(3)[:, None, None] * np.eye(3)
    a, b = [PQEDModel(ENERGIES, m, **OPTIONS).kernel() for m in (MU, moved)]
    np.testing.assert_allclose(a.eigenvalues, b.eigenvalues)
    np.testing.assert_allclose(a.oscillator_strengths, b.oscillator_strengths, atol=1e-13)
    assert a.polariton_indices() == b.polariton_indices()
    def peaks(r):
        return compute_tpa_sos(r.excitation_energies, r.state_dipoles,
                               final_states=r.polariton_indices()).sigma_linear_gm
    np.testing.assert_allclose(peaks(a), peaks(b))


@pytest.mark.parametrize("bad", [dict(omega=0), dict(n_photon=1.2), dict(n_photon=-1),
                                 dict(lambda_vector=[0, 1]), dict(dse_matrix=np.eye(2))])
def test_invalid_model(bad):
    with pytest.raises(ValueError):
        PQEDModel(ENERGIES, MU, **{**OPTIONS, **bad})
