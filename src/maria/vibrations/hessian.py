"""Cartesian finite differences in a fixed laboratory frame."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import psi4

from maria.utils import AMU_TO_AU
from maria.utils.geometry import validate_geometry_against_config


@dataclass
class HessianData:
    matrix: np.ndarray
    asymmetry: float
    coords: np.ndarray
    masses: np.ndarray
    energy: Optional[float] = None
    gradient: Optional[np.ndarray] = None


def gradient_hessian(calc, geometry, step, stencil, canonical, *, reference=False):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be positive and finite (Bohr)")
    if stencil not in (3, 5):
        raise ValueError("stencil must be 3 or 5")
    charge, mult = validate_geometry_against_config(geometry, calc.config)
    mol = (psi4.core.Molecule.from_string(geometry) if isinstance(geometry, str)
           else geometry.clone())
    mol.update_geometry()
    coords = mol.geometry().np.copy()
    masses = np.array([mol.mass(i) for i in range(mol.natom())]) * AMU_TO_AU
    if np.any(masses <= 0) or any(mol.Z(i) == 0 for i in range(mol.natom())):
        raise ValueError("Vibrations require massive, non-ghost atoms")
    labels = [mol.label(i) for i in range(mol.natom())]

    def evaluate(xyz):
        rows = [f"{charge} {mult}"]
        rows.extend(f"{atom} {x:.16f} {y:.16f} {z:.16f}"
                    for atom, (x, y, z) in zip(labels, xyz))
        rows.extend(["units bohr", "symmetry c1", "no_com", "no_reorient"])
        energy, grad, _ = calc.energy_and_gradient("\n".join(rows), canonical=canonical)
        return energy, np.array(grad).reshape(coords.shape)

    previous = calc.geometry
    active = psi4.core.get_active_molecule()
    try:
        h = np.empty((coords.size, coords.size))
        for j in range(coords.size):
            delta = np.zeros_like(coords)
            delta.flat[j] = step
            diff = evaluate(coords + delta)[1] - evaluate(coords - delta)[1]
            if stencil == 5:
                outer = evaluate(coords + 2 * delta)[1] - evaluate(coords - 2 * delta)[1]
                diff = (8 * diff - outer) / 6
            h[:, j] = diff.ravel() / (2 * step)
        asymmetry = np.max(np.abs(h - h.T))
        data = HessianData((h + h.T) / 2, asymmetry, coords, masses)
        if reference:
            data.energy, data.gradient = evaluate(coords)
        return data
    finally:
        calc.geometry = previous
        if active is not None:
            psi4.core.set_active_molecule(active)
