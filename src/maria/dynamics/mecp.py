"""Minimum-energy crossing points using a Newton gap step and seam BFGS.

Algorithm reference: mapol-chem/qed-ci 864dc59, src/mecp_optimizer.py.
Coordinates are Cartesian Bohr, energies Hartree and masses atomic mass units.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from .drivers import build_reference_translation_rotation_projectors

if TYPE_CHECKING:
    import maria.correlated.casscf


@dataclass(frozen=True)
class MECPStep:
    """Diagnostics at the evaluated geometry, before any displacement."""

    coords_bohr: np.ndarray
    energies: tuple[float, float]
    seam_norm: float
    seam_norm_mw: float
    trust: float
    converged: bool
    continued: bool

    @property
    def gap(self):
        return self.energies[1] - self.energies[0]


def _bfgs(matrix, step, change):
    """Powell damping preserves positive curvature for a poor secant pair."""
    product = matrix @ step
    curvature = step @ product
    if curvature <= 1e-14:
        return matrix
    slope = step @ change
    if slope < 0.2 * curvature:
        fraction = 0.8 * curvature / (curvature - slope)
        change = fraction * change + (1 - fraction) * product
    return (matrix - np.outer(product, product) / curvature
            + np.outer(change, change) / (step @ change))


class MECPOptimizer:
    """Evaluate both states at coords_bohr, then call step until converged.

    Pass masses in u. The trust radius bounds the norm of the displacement
    in mass-weighted coordinates (Bohr with numerical masses in u). rot_axes
    lists rotations to discard, defaulting to all three. For a polarized
    cavity supply only the polarization axis. cone_step also constrains the
    gap correction to be perpendicular to the ETF coupling.
    """

    def __init__(self, coords_bohr, masses, *, rot_axes=None, cone_step=True,
                 trust=0.10, min_trust=1e-3, max_trust=1.0,
                 gap_tol=1e-6, seam_tol=5e-4):
        controls = (trust, min_trust, max_trust, gap_tol, seam_tol)
        if not all(np.isfinite(x) and x > 0 for x in controls):
            raise ValueError("MECP radii and tolerances must be positive and finite")
        if not min_trust <= trust <= max_trust:
            raise ValueError("trust lies outside the requested bounds")
        self.trust, self.min_trust, self.max_trust = trust, min_trust, max_trust
        self.gap_tol, self.seam_tol = gap_tol, seam_tol
        self.cone_step = cone_step
        self._coords = np.array(coords_bohr, dtype=float)
        self._masses = np.array(masses, dtype=float)
        self._axes = None if rot_axes is None else tuple(rot_axes)
        self._projector()
        self._weights = np.repeat(np.sqrt(self._masses), 3)
        self._hessian = 0.5 * np.eye(self._coords.size)
        self._previous = None
        self._direction = None

    @property
    def coords_bohr(self):
        return self._coords.copy()

    def _projector(self):
        return build_reference_translation_rotation_projectors(
            self._coords, self._masses, rot_axes=self._axes
        )["mass_weighted_projector"]

    def step(self, energy_i, energy_j, gradient_i, gradient_j, coupling):
        """Advance from finite (natom, 3) derivatives in the current frame.

        Supply gradients in Eh/Bohr and the ETF numerator in Eh/Bohr.
        Only the coupling direction matters. A lost second direction can
        be continued from a previous plane, but cannot be guessed initially.
        """
        energies = np.asarray([energy_i, energy_j], dtype=float)
        vectors = np.asarray([gradient_i, gradient_j, coupling], dtype=float)
        if energies.shape != (2,) or vectors.shape != (3, *self._coords.shape):
            raise ValueError("Expected two scalar energies and three (natom, 3) arrays")
        if not np.isfinite(energies).all() or not np.isfinite(vectors).all():
            raise ValueError("Nonfinite MECP energies or derivatives")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return self._advance(tuple(energies), *vectors.reshape(3, -1))

    def _branching_direction(self, coupling, internal, unit, axis):
        # Keep the original coupling for the cone equations. Orthogonalizing
        # it against the gap gradient changes the second equation.
        for h in (coupling, self._direction):
            if h is None:
                break
            transverse = h - (unit @ h) * unit
            length = np.linalg.norm(transverse)
            if length <= max(1e-10, 1e-6 * np.linalg.norm(h)):
                continue
            weighted = h / self._weights
            projected = internal @ weighted
            second = projected - (axis @ projected) * axis
            norm = np.linalg.norm(second)
            if norm > 1e-10 * np.linalg.norm(weighted):
                return transverse / length, second / norm, (axis @ projected) / norm, h is self._direction
        raise ValueError("A second independent branching direction is required")

    def _advance(self, energies, left, right, coupling):
        gap = energies[1] - energies[0]
        mean = (left + right) / 2
        difference = right - left
        weights = self._weights
        internal = self._projector()
        g = internal @ (difference / weights)
        slope = np.linalg.norm(g)
        if slope < 1e-12:
            raise ValueError("No internal gradient difference for the crossing")
        axis = g / slope
        unit = difference / np.linalg.norm(difference)

        transverse, second, ratio, continued = self._branching_direction(
            coupling, internal, unit, axis)

        # The stopping test removes the Cartesian plane first. The optimizer
        # uses a different metric for both seam curvature and displacements.
        residual = mean - (mean @ unit) * unit - (mean @ transverse) * transverse
        seam_norm = np.linalg.norm(weights * (internal @ (residual / weights)))
        seam = internal - np.outer(axis, axis) - np.outer(second, second)
        gradient = seam @ (mean / weights)
        mw_norm = np.linalg.norm(gradient)
        done = abs(gap) < self.gap_tol and seam_norm < self.seam_tol
        merit = abs(gap) if self.cone_step and np.trace(seam) < 0.5 else mw_norm
        radius = self.trust
        matrix = self._hessian
        if self._previous is not None:
            old_merit, old_gradient, displacement = self._previous
            radius = np.clip(radius * (1.25 if merit < old_merit else 0.5),
                             self.min_trust, self.max_trust)
            matrix = _bfgs(matrix, displacement, gradient - old_gradient)
        record = MECPStep(self.coords_bohr, energies, float(seam_norm), float(mw_norm),
                          float(radius), bool(done), bool(continued))
        if done:
            return record

        # Solve g.dx = -gap and h.dx = 0 in the orthonormal plane.
        direction = axis - ratio * second if self.cone_step else axis
        correction = -gap / slope * direction
        system = seam @ matrix @ seam + np.eye(g.size) - seam
        tangent = -seam @ np.linalg.solve(system, gradient)
        step = correction + tangent
        size = np.linalg.norm(step)
        if size > radius:
            step *= radius / size
        trial = self._coords + (step / weights).reshape(self._coords.shape)
        if not np.isfinite(trial).all():
            raise FloatingPointError("Nonfinite MECP trial geometry")
        self._previous = merit, gradient, seam @ step
        self._direction = transverse
        self._hessian = matrix
        self.trust = float(radius)
        self._coords = trial
        return record


@dataclass(frozen=True)
class MECPResult:
    """The last evaluated job and its fixed-frame geometry, even at a cap."""

    geometry: str
    job: "maria.correlated.casscf.QEDCASSCFResults"
    history: tuple[MECPStep, ...]

    @property
    def converged(self):
        return self.history[-1].converged


def casscf_mecp(calculator, geometry, *, states, max_steps=30, photon_frame=False,
                trust=0.10, gap_tol=1e-6, seam_tol=5e-4, **casscf_options):
    """Find a crossing of two energy-ordered roots of calc.casscf().

    Supply a fixed C1 Psi4 geometry string with no_com and no_reorient.
    At finite coupling only rotations around lambda are projected out.
    The cone step uses scaled ETF with a fixed photon frame by default
    for QED-CI parity. The equal-weight average can include other roots.
    Check state character near crossings. No root reassignment is performed.

    max_steps counts evaluated geometries. To start a fresh search from a
    capped result use result.geometry and orbital_guess=result.job.orbitals.
    Electronic or response failure raises immediately.
    """
    import psi4

    if not isinstance(max_steps, Integral) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    i, j = states
    if (any(not isinstance(k, Integral) or isinstance(k, bool) for k in (i, j))
            or not 0 <= i < j < casscf_options.get("nroots", 1)):
        raise ValueError("Require states (i, j) with 0 <= i < j < nroots")
    mol = psi4.geometry(geometry)
    mol.update_geometry()
    if not (mol.com_fixed() and mol.orientation_fixed() and mol.symmetry_from_input() == "c1"):
        raise ValueError("MECP requires no_com, no_reorient and symmetry c1")
    coupling = calculator.config.lambda_vector
    optimizer = MECPOptimizer(
        mol.geometry().to_array(), [mol.mass(k) for k in range(mol.natom())],
        rot_axes=[coupling] if any(coupling) else None, trust=trust,
        gap_tol=gap_tol, seam_tol=seam_tol,
    )
    history = []
    for _ in range(max_steps):
        mol.set_geometry(psi4.core.Matrix.from_array(optimizer.coords_bohr))
        current = mol.create_psi4_string_from_molecule()
        job = calculator.casscf(current, **casscf_options)
        if not job.converged or not job.reference.diagnostics.get("converged"):
            raise RuntimeError(f"MECP electronic solve failed at step {len(history)}: {job.reason}")
        left, right = job.gradient(i), job.gradient(j)
        h = job.derivative_coupling(i, j, form="scaled_etf", photon_frame=photon_frame)
        if not all(record["converged"] for record in job.response_diagnostics.values()):
            raise RuntimeError(f"MECP response failed at step {len(history)}")
        record = optimizer.step(job.energies[i], job.energies[j], left, right, h)
        history.append(record)
        if record.converged:
            break
        casscf_options["orbital_guess"] = job.orbitals
    return MECPResult(current, job, tuple(history))
