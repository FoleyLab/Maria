"""Spin-resolved AO densities of a converged CQED determinant."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _snapshot(matrix):
    array = np.array(matrix, copy=True)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("An AO density must be a square matrix")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class AODensity:
    """Read-only spin blocks. Total and spin densities are formed on demand."""

    alpha: np.ndarray
    beta: np.ndarray

    @property
    def total(self):
        """Spin-summed electron density, normalized to the electron count in S."""
        total = self.alpha + self.beta
        total.setflags(write=False)
        return total

    @property
    def spin(self):
        """Alpha-minus-beta density, normalized to N_alpha - N_beta in S."""
        spin = self.alpha - self.beta
        spin.setflags(write=False)
        return spin

    def expectation(self, operator):
        """Trace of the total density times a spin-independent AO operator.

        Leading dimensions index operator components, e.g. Cartesian dipoles.
        """
        operator = np.asarray(operator)
        if operator.shape[-2:] != self.alpha.shape:
            raise ValueError("The operator must have the same AO dimensions as the density")
        return np.einsum("ij,...ji->...", self.total, operator)


def ao_density(scf_results: Mapping) -> AODensity:
    """Snapshot the converged CQED AO density from an SCF result dictionary.

    RHF/RKS share a single stored one-spin matrix. UHF/UKS use the two
    returned CQED spin blocks, independently of the Psi4 guess wavefunction.
    """
    reference = scf_results["reference"]
    if reference in ("rhf", "rks"):
        alpha = _snapshot(scf_results["density"])
        return AODensity(alpha, alpha)
    if reference in ("uhf", "uks"):
        alpha = _snapshot(scf_results["Da"])
        beta = _snapshot(scf_results["Db"])
        if alpha.shape != beta.shape:
            raise ValueError("Alpha and beta AO densities must have matching shapes")
        return AODensity(alpha, beta)
    raise ValueError(f"Unsupported AO density reference: {reference!r}")
