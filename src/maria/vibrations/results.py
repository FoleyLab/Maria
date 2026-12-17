"""Psi4-style access to Maria harmonic results in atomic units."""

from dataclasses import dataclass
from typing import Dict

import numpy as np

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
