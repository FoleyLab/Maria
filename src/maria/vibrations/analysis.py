"""Diagonalize in the retained subspace so exact zero modes stay distinct."""

import numpy as np
import psi4

from maria.dynamics.drivers import build_reference_translation_rotation_projectors
from .results import Datum, FrequencyResults


def analyze(fd, project_trans, project_rot):
    rigid = build_reference_translation_rotation_projectors(
        fd.coords, fd.masses, project_trans=project_trans, project_rot=project_rot
    )
    inv = np.repeat(fd.masses ** -0.5, 3)
    weighted = inv[:, None] * fd.matrix * inv[None, :]
    p = rigid["mass_weighted_projector"]
    basis = rigid["rigid_basis_mass_weighted"]
    rank = basis.shape[1]
    free = np.linalg.qr(basis, mode="complete")[0][:, rank:]
    values, vectors = np.linalg.eigh(free.T @ weighted @ free)
    values = np.r_[np.zeros(rank), values]
    order = np.argsort(values, kind="stable")
    q = np.column_stack((basis, free @ vectors))[:, order]
    # Psi4 uses the first entry within 0.01 of the largest absolute value.
    peaks = np.argmax(np.max(abs(q), axis=0) - abs(q) < 0.01, axis=0)
    q[:, q[peaks, np.arange(q.shape[1])] < 0] *= -1
    omega = np.lib.scimath.sqrt(values[order])
    w = inv[:, None] * q
    mu = 1 / np.sum(w**2, axis=0)
    analysis = {
        "omega": Datum(omega, "Eh/hbar"),
        "nu_bar": Datum(omega * psi4.constants.hartree2wavenumbers, "cm^-1"),
        "q": Datum(q, "1"),
        "w": Datum(w, "me^-1/2"),
        "mu": Datum(mu, "me"),
        "x": Datum(w * np.sqrt(mu), "1"),
        "TRV": Datum(np.where(order < rank, "TR", "V"), ""),
    }
    return FrequencyResults(fd, analysis, project_trans, project_rot, weighted, p @ weighted @ p)
