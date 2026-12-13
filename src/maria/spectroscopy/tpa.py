"""Degenerate single-beam two-photon absorption. See docs/theory/tpa_sos.md."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.constants import alpha, c, physical_constants

_BOHR_CM = physical_constants["Bohr radius"][0] * 100
_GM = 1e50 * 4 * np.pi**3 * alpha * _BOHR_CM**5 / (100 * c)


def _profile(detuning, width, lineshape):
    """Unit area in total excitation energy, with width equal to FWHM."""
    x = 2 * detuning / width
    if lineshape == "lorentzian":
        return 2 / (np.pi * width * (1 + x**2))
    if lineshape == "gaussian":
        return 2 * np.sqrt(np.log(2) / np.pi) / width * np.exp(-np.log(2) * x**2)
    raise ValueError("lineshape must be 'lorentzian' or 'gaussian'")


@dataclass
class TPAResults:
    """Per-final-state tensors, isotropic strengths and isolated peak GM values.

    Energies are Hartree. Optional contributions have axes (final, k, x, y)
    with k the original intermediate-state index and x, y Cartesian indices.
    """

    final_states: np.ndarray
    excitation_energies: np.ndarray
    photon_energies: np.ndarray
    transition_tensors: np.ndarray
    delta_linear: np.ndarray
    delta_circular: np.ndarray
    polarization_ratio: np.ndarray
    sigma_linear_gm: np.ndarray
    sigma_circular_gm: np.ndarray
    fwhm_au: float
    lineshape: str
    contributions: Optional[np.ndarray] = None

    def peak_cross_sections(self, polarization="linear"):
        """Isolated peak cross sections in GM, one per selected final state.

        Use 'linear' or 'circular' for isotropic averages, or a real unit
        Cartesian vector for a fixed linear probe.
        """
        if isinstance(polarization, str):
            if polarization not in ("linear", "circular"):
                raise ValueError("unknown polarization")
            return self.sigma_linear_gm if polarization == "linear" else self.sigma_circular_gm
        e = np.asarray(polarization)
        if e.shape != (3,) or not np.isrealobj(e) or not np.isclose(e @ e, 1):
            raise ValueError("polarization must be a real unit vector")
        strength = np.abs(e @ self.transition_tensors @ e)**2
        return _GM * self.photon_energies**2 * strength * _profile(0, self.fwhm_au, self.lineshape)

    def spectrum(self, photon_energies, polarization="linear"):
        """Broaden resonant peaks on a probe-energy grid (Hartree), returning GM.

        Each line retains its on-resonance tensor and photon-energy prefactor.
        Polarization follows peak_cross_sections.
        """
        grid = np.asarray(photon_energies, dtype=float)
        if not np.all(np.isfinite(grid)) or np.any(grid < 0):
            raise ValueError("photon energies must be finite and nonnegative")
        detuning = 2 * grid[..., None] - self.excitation_energies
        profile = _profile(detuning, self.fwhm_au, self.lineshape)
        return (profile / _profile(0, self.fwhm_au, self.lineshape)) @ self.peak_cross_sections(polarization)


def compute_tpa_sos(
    energies, transition_dipoles, fwhm_au=0.003675, damping_au=0.0, *,
    final_states=None, lineshape="lorentzian", return_contributions=False,
):
    """Compute resonant two-photon tensors using every supplied intermediate.

    Supply real energies in Hartree (ground first) and Hermitian dipoles
    mu[axis, i, j] = <i|mu_axis|j> in atomic units, including diagonals.
    All states must share a phase convention. final_states selects excited
    indices, defaulting to all. damping_au is the intermediate imaginary
    half-width, independent of the final line FWHM in total energy.
    """
    energies = np.asarray(energies)
    if (energies.ndim != 1 or energies.size < 2 or not np.isrealobj(energies)
            or not np.all(np.isfinite(energies)) or np.any(energies[1:] <= energies[0])):
        raise ValueError("provide finite energies with a unique ground state first")
    n = energies.size
    mu = np.asarray(transition_dipoles)
    if (mu.shape != (3, n, n) or not np.all(np.isfinite(mu))
            or not np.allclose(mu, mu.conj().transpose(0, 2, 1), atol=1e-10, rtol=1e-9)):
        raise ValueError("dipoles must be finite Hermitian matrices of shape (3, N, N)")
    if not np.isfinite(fwhm_au) or fwhm_au <= 0:
        raise ValueError("fwhm_au must be positive and finite")
    if not np.isfinite(damping_au) or damping_au < 0:
        raise ValueError("damping_au must be nonnegative and finite")
    peak = _profile(0.0, fwhm_au, lineshape)
    finals = np.arange(1, n) if final_states is None else np.atleast_1d(final_states)
    if (finals.ndim != 1 or not finals.size or finals.dtype.kind not in "iu"
            or np.any(finals < 1) or np.any(finals >= n) or np.unique(finals).size != finals.size):
        raise ValueError("final_states must contain distinct excited-state indices")

    gaps = energies.astype(float) - float(energies[0])
    photons = gaps[finals] / 2
    tensors = np.empty((len(finals), 3, 3), dtype=complex)
    parts = np.zeros((len(finals), n, 3, 3), complex) if return_contributions else None
    for i, (f, omega) in enumerate(zip(finals, photons)):
        detuning = gaps[1:] - omega
        if damping_au == 0 and np.any(np.abs(detuning) < 1e-12):
            raise ValueError(f"resonant intermediate for final state {f}, specify damping_au")
        # Center on the ground state. k=0 vanishes and k=f uses Delta mu.
        right = mu[:, 1:, f].astype(complex)
        right[:, f - 1] -= mu[:, 0, 0]
        terms = np.einsum("ak,bk->kab", mu[:, 0, 1:], right / (detuning - 1j * damping_au))
        terms += terms.swapaxes(1, 2).copy()
        tensors[i] = terms.sum(axis=0)
        if return_contributions:
            parts[i, 1:] = terms

    trace2 = np.abs(np.trace(tensors, axis1=1, axis2=2))**2
    norm2 = np.sum(np.abs(tensors)**2, axis=(1, 2))
    linear = (trace2 + 2 * norm2) / 15
    circular = np.maximum(0, 3 * norm2 - trace2) / 15
    ratio = np.divide(circular, linear, out=np.full_like(linear, np.nan), where=linear > 0)
    scale = _GM * photons**2 * peak
    return TPAResults(
        final_states=finals, excitation_energies=gaps[finals], photon_energies=photons,
        transition_tensors=tensors, delta_linear=linear, delta_circular=circular,
        polarization_ratio=ratio, sigma_linear_gm=scale * linear,
        sigma_circular_gm=scale * circular, fwhm_au=fwhm_au, lineshape=lineshape,
        contributions=parts,
    )
