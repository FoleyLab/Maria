"""Analytical and resolvent controls for single-beam degenerate TPA."""

import numpy as np
import pytest

from maria.spectroscopy import compute_tpa_sos


def test_two_state_peak_and_width():
    mu = np.zeros((3, 2, 2))
    mu[0] = [[1, 2], [2, 4]]
    for shape, peak in [("lorentzian", 2 / np.pi), ("gaussian", 2 * np.sqrt(np.log(2) / np.pi))]:
        r = compute_tpa_sos([0, 0.5], mu, fwhm_au=0.02, lineshape=shape)
        s = 2 * 2 * 3 / 0.25
        np.testing.assert_allclose(r.transition_tensors[0], np.diag([s, 0, 0]))
        assert r.delta_linear[0] == pytest.approx(s**2 / 5)
        assert r.polarization_ratio[0] == pytest.approx(2 / 3)
        gm = 0.01252737 * 0.25**2 * peak / 0.02 * s**2 / 5
        np.testing.assert_allclose(r.spectrum([0.245, 0.25, 0.255]), [gm/2, gm, gm/2])
        assert r.spectrum(0.25, "circular") == pytest.approx(gm * 2 / 3)
        assert r.spectrum(0.25, [1, 0, 0]) == pytest.approx(5 * gm)
        assert r.spectrum(0.25, [0, 1, 0]) == 0


@pytest.mark.parametrize("diagonal, ratio", [([1, 1, 1], 0), ([1, -1, 0], 1.5)])
def test_polarization_limits(diagonal, ratio):
    mu = np.zeros((3, 5, 5))
    for axis, value in enumerate(diagonal):
        k = axis + 1
        mu[axis, 0, k] = mu[axis, k, 0] = 1
        mu[axis, k, 4] = mu[axis, 4, k] = value
    r = compute_tpa_sos([0, 1, 1, 1, 4], mu, final_states=[4])
    assert r.polarization_ratio[0] == pytest.approx(ratio)


def test_complex_resolvent_and_invariances():
    rng = np.random.default_rng(9)
    h = rng.normal(size=(6, 6))
    energies, u = np.linalg.eigh(h + h.T)
    m = rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6))
    m += m.conj().transpose(0, 2, 1)
    mu = u.T @ m @ u
    r = compute_tpa_sos(energies, mu, damping_au=0.01, return_contributions=True)
    np.testing.assert_allclose(r.contributions.sum(axis=1), r.transition_tensors)
    eye = np.eye(6)
    centered = m - mu[:, 0, 0, None, None] * eye
    for f, tensor in zip(r.final_states, r.transition_tensors):
        shift = (energies[f] + energies[0]) / 2 + 0.01j
        x = np.linalg.solve(h + h.T - shift * eye, (centered @ u[:, f]).T)
        term = (u[:, 0] @ centered) @ x
        np.testing.assert_allclose(tensor, term + term.T, atol=1e-11)
    phases = np.exp(1j * rng.normal(size=6))
    moved = phases.conj()[:, None] * mu * phases + np.arange(3)[:, None, None] * eye
    other = compute_tpa_sos(energies - 20, moved, damping_au=0.01)
    np.testing.assert_allclose(other.sigma_linear_gm, r.sigma_linear_gm)
    np.testing.assert_allclose(other.sigma_circular_gm, r.sigma_circular_gm)


def test_resonance_and_dark_state():
    mu = np.zeros((3, 3, 3))
    with pytest.raises(ValueError, match="resonant"):
        compute_tpa_sos([0, 1, 2], mu)
    r = compute_tpa_sos([0, 1, 2], mu, damping_au=0.02)
    assert np.isnan(r.polarization_ratio).all()
    assert not r.sigma_linear_gm.any()
    assert r.contributions is None


def test_isolated_peaks_exclude_neighboring_lines():
    mu = np.zeros((3, 3, 3))
    mu[0] = [[0, 1, 1], [1, 1, 0], [1, 0, 1]]
    r = compute_tpa_sos([0, 1, 1.01], mu, fwhm_au=0.01)
    peaks = r.peak_cross_sections([1, 0, 0])
    np.testing.assert_allclose(peaks, 5 * r.sigma_linear_gm)
    # The other Lorentzian contributes 1/5 of its maximum at one FWHM.
    np.testing.assert_allclose(r.spectrum(r.photon_energies, [1, 0, 0]), peaks + peaks[::-1] / 5)
    with pytest.raises(ValueError, match="unit vector"):
        r.peak_cross_sections([2, 0, 0])


@pytest.mark.parametrize("kwargs", [
    {"fwhm_au": 0}, {"damping_au": -1}, {"lineshape": "unknown"},
    {"final_states": [0]}, {"final_states": [2]}, {"final_states": [1, 1]},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        compute_tpa_sos([0, 1], np.zeros((3, 2, 2)), **kwargs)
