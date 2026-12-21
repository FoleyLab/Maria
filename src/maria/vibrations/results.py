"""Harmonic and one-dimensional sinc DVR vibrational results."""

from dataclasses import dataclass
from typing import Dict

import numpy as np
from numpy.typing import NDArray

from .hessian import HessianData


@dataclass
class Datum:
    data: np.ndarray
    units: str


@dataclass
class FrequencyResults:
    reference: HessianData
    frequency_analysis: Dict[str, Datum]
    project_trans: bool
    project_rot: bool
    _weighted: np.ndarray
    _projected: np.ndarray

    def energy(self):
        return self.reference.energy

    def gradient(self):
        return self.reference.gradient

    def hessian(self):
        return self.reference.matrix

    def mass_matrix(self):
        return np.diag(np.repeat(self.reference.masses, 3))

    def mass_weighted_hessian(self, *, projected=False):
        return self._projected if projected else self._weighted

    def frequencies(self):
        return self.frequency_analysis["omega"].data

    def frequencies_cm1(self):
        return self.frequency_analysis["nu_bar"].data

    @property
    def vibrational_indices(self):
        """Indices retained by the chosen projection, including any free rotations."""
        return np.flatnonzero(self.frequency_analysis["TRV"].data == "V")

    def mode_displacement(self, k):
        """Return dR/dQ for mode k, with unit mass norm."""
        return self.frequency_analysis["w"].data[:, k].reshape(-1, 3).copy()

    def displaced_geometry(self, k, Q):
        """Cartesian positions in Bohr at scalar mass-weighted displacement Q."""
        return self.reference.coords + Q * self.mode_displacement(k)


@dataclass
class SincDVRResults:
    """One-mode spectrum on a unit-mass normal coordinate.

    Both Q grids use sqrt(m_e) * Bohr. Sample energies are absolute.
    The diagonal potential matrix and sorted eigenvalues use the sampled
    energy at Q=0 as their zero. The extrapolation mask follows the DVR grid.
    omega_h is the Hessian frequency. omega_spec and dimensionless chi_e
    are estimates from the lowest three DVR levels.
    """

    mode_index: int
    sample_q: NDArray[np.float64]
    sample_energies_eh: NDArray[np.float64]
    sample_h: float
    relative_sample_energies_eh: NDArray[np.float64]
    reference_energy_eh: float
    dvr_q: NDArray[np.float64]
    dvr_h: float
    relative_dvr_energies_eh: NDArray[np.float64]
    extrapolation_mask: NDArray[np.bool_]
    kinetic_eh: NDArray[np.float64]
    potential_eh: NDArray[np.float64]
    eigenvalues_eh: NDArray[np.float64]
    fundamental_eh: float
    fundamental_cm1: float
    omega_h_au: float
    omega_h_cm1: float
    omega_spec_au: float
    omega_spec_cm1: float
    chi_e: float
