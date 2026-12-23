"""Ground-state and state-averaged Pauli–Fierz CASSCF."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from numbers import Real
from os import PathLike

import numpy as np

from maria.utils import output

from ._hamiltonian import Integrals
from ._orbitals import Operators, Rotations
from .ci import QEDCIResults, _integer, _prepare, _solve_at
from .reference import _snapshot


@dataclass(frozen=True)
class Macroiteration:
    iteration: int
    energy: float
    energy_change: float
    gradient_norm: float
    ci_residual: float
    radius: float
    rejected_steps: int


@dataclass(frozen=True, eq=False)
class QEDCASSCFResults:
    """Energies in Eh. Diagnostics and restart orbitals survive a capped run."""

    _ci: QEDCIResults = field(repr=False)
    state_weights: np.ndarray
    initial_energies: np.ndarray
    orbital_gradient: np.ndarray = field(repr=False)
    history: tuple[Macroiteration, ...]
    gradient_tol: float
    energy_tol: float
    max_macroiterations: int
    max_microiterations: int
    max_iterations: int
    reason: str
    _quiet: bool = field(default=False, repr=False)
    method: str = field(default="casscf", init=False)
    response_diagnostics: dict = field(default_factory=dict, init=False, repr=False)

    @cached_property
    def _response(self):
        from ._response import Response

        if not self.ci.reference.diagnostics.get("converged"):
            raise RuntimeError("Derivatives require converged SCF")
        if "DF" in self.reference.diagnostics["jk_type"].upper() and any(self.reference.scf_lambda_vector):
            raise NotImplementedError("Coherent displacement response requires a PK reference")
        return Response(self)

    def _derivative(self, i, j, form, photon_frame, response_tol, response_max_iterations):
        from ._derivatives import evaluate
        from ._response import ResponseFailure

        for root in (i, j):
            if _integer("state", root, 0) >= self.ci.nroots:
                raise IndexError("State outside computed roots")
        if not isinstance(photon_frame, bool):
            raise ValueError("photon_frame must be boolean")
        if (not isinstance(response_tol, Real) or isinstance(response_tol, bool)
                or not np.isfinite(response_tol) or response_tol <= 0):
            raise ValueError("response_tol must be finite and positive")
        limit = _integer("response_max_iterations", response_max_iterations)
        divide = form in ("full", "etf")
        gap = self.energies[j] - self.energies[i]
        if divide and abs(gap) < 1e-10:
            raise ValueError("Vanishing gap, use a scaled coupling")
        key = (i, j, form, photon_frame)
        if not self._quiet:
            output.method_banner("casscf_gradient")
        try:
            value, record = evaluate(self, i, j, form in ("full", "scaled"), photon_frame,
                                     response_tol, limit)
        except ResponseFailure as failure:
            self.response_diagnostics[key] = failure.record
            raise
        self.response_diagnostics[key] = record
        return value / gap if divide else value

    def gradient(self, state=0, *, response_tol=1e-9, response_max_iterations=500):
        """Analytic state gradient in Eh/Bohr, shape (natom, 3)."""
        return self._derivative(state, state, "gradient", False, response_tol,
                                response_max_iterations)

    def derivative_coupling(self, i, j, *, form="full", photon_frame=True,
                            response_tol=1e-9, response_max_iterations=500):
        """Return <i|d j> in inverse Bohr or its numerator in Eh/Bohr.

        'scaled' and 'scaled_etf' omit division by E_j - E_i for the full
        and ETF forms respectively. photon_frame includes coherent basis motion.
        """
        if i == j or form not in ("full", "etf", "scaled", "scaled_etf"):
            raise ValueError("Use distinct roots and full, etf, scaled or scaled_etf")
        return self._derivative(i, j, form, photon_frame, response_tol, response_max_iterations)

    @property
    def converged(self):
        return self.reason == "converged" and self._ci.converged

    @property
    def ci(self):
        """Final state properties in optimized orbitals."""
        if not self.converged:
            raise RuntimeError(f"CASSCF did not converge ({self.reason}). Inspect history.")
        return self._ci

    @property
    def reference(self):
        return self._ci.reference

    @property
    def orbitals(self):
        return self._ci.orbitals

    @property
    def iterations(self):
        return len(self.history) - 1

    @property
    def gradient_norm(self):
        return self.history[-1].gradient_norm

    @property
    def residual_norms(self):
        return self._ci.residual_norms

    @property
    def energies(self):
        return self.ci.energies

    @property
    def energy(self):
        return self.ci.energy

    @property
    def state_average_energy(self):
        return float(self.state_weights @ self.energies)

    @property
    def ci_vectors(self):
        return self.ci.ci_vectors

    @property
    def solver(self):
        return self._ci.solver

    @property
    def spin(self):
        return self._ci.spin

    @property
    def tol(self):
        return self._ci.tol

    @property
    def nroots(self):
        return self._ci.nroots

    @property
    def n_photon(self):
        return self._ci.n_photon

    @property
    def active_electrons(self):
        return self._ci.active_electrons

    @property
    def active_orbitals(self):
        return self._ci.active_orbitals

    @property
    def excitation_energies(self):
        return self.ci.excitation_energies

    @property
    def photon_weights(self):
        return self.ci.photon_weights

    @property
    def photon_numbers(self):
        return self.ci.photon_numbers

    @property
    def spin_squared(self):
        return self.ci.spin_squared

    @property
    def dipoles(self):
        return self.ci.dipoles

    def one_rdm(self, state=0, ket=None, *, photon=None):
        """Optimized-MO density or the contribution of one photon sector."""
        return self.ci.one_rdm(state, ket, photon=photon)

    def two_rdm(self, state=0, ket=None):
        return self.ci.two_rdm(state, ket)

    def photon_electron_rdm(self, state=0, ket=None):
        return self.ci.photon_electron_rdm(state, ket)

    def average_one_rdm(self):
        return _average(self.ci.one_rdm, self.state_weights)

    def average_two_rdm(self):
        return _average(self.ci.two_rdm, self.state_weights)

    def average_photon_electron_rdm(self):
        return _average(self.ci.photon_electron_rdm, self.state_weights)

    def save_orbitals(self, path):
        """Write AO-by-MO coefficients in upstream plain-text format."""
        np.savetxt(path, self.orbitals)


def _average(builder, weights):
    return sum(w * builder(i) for i, w in enumerate(weights) if w)


def _weights(values, n):
    if values is None:
        values = np.ones(n)
    w = np.asarray(values)
    if (w.shape != (n,) or w.dtype.kind not in "iuf" or not np.isfinite(w).all()
            or np.any(w < 0) or not np.any(w > 0)):
        raise ValueError("state_weights needs one finite nonnegative weight per root and positive sum")
    w = w / w.max()
    return _snapshot(w / w.sum())


def _start(ref, guess):
    if guess is None:
        return ref.coefficients
    if isinstance(guess, (str, PathLike)):
        guess = np.loadtxt(guess, ndmin=2)
    c = np.asarray(guess)
    if (c.shape != ref.coefficients.shape or c.dtype.kind not in "iuf"
            or not np.isfinite(c).all()):
        raise ValueError("orbital_guess must be finite and match the reference coefficient shape")
    # Ordered metric QR preserves the inactive and inactive+active spans
    # when restarting at a neighboring geometry in the same AO ordering.
    try:
        l = np.linalg.cholesky(c.T @ np.asarray(ref.wfn.S()) @ c)
        result = np.linalg.solve(l, c.T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("Linearly dependent orbital_guess") from exc
    if not np.allclose(result.T @ np.asarray(ref.wfn.S()) @ result, np.eye(len(l)), atol=1e-9, rtol=0):
        raise ValueError("Ill-conditioned orbital_guess")
    return result


def run_casscf(calc, geometry, *, active, nroots, state_weights, n_photon, solver,
               tol, max_iterations, spin, photon_basis, reference_orbitals,
               gradient_tol, energy_tol, max_macroiterations, max_microiterations, orbital_guess,
               orbital_output_file, orbital_symmetry, ci_guess_seed=None):
    import psi4

    if solver != "davidson":
        raise ValueError("CASSCF requires solver='davidson'")
    if ci_guess_seed is not None:
        ci_guess_seed = _integer("ci_guess_seed", ci_guess_seed, 0)
    weights = _weights(state_weights, _integer("nroots", nroots))
    limit = _integer("max_macroiterations", max_macroiterations)
    micro_limit = _integer("max_microiterations", max_microiterations)
    for name, value in (("gradient_tol", gradient_tol), ("energy_tol", energy_tol)):
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    ref, space, target = _prepare(
        calc, geometry, active=active, nroots=nroots, n_photon=n_photon, solver=solver,
        tol=tol, max_iterations=max_iterations, spin=spin, photon_basis=photon_basis,
        reference_orbitals=reference_orbitals)
    c = _start(ref, orbital_guess)
    n = c.shape[1]
    m = space.occupied
    if 8 * (6*max(c.shape)**4 + 12*(n*m)**2) > psi4.get_memory():
        raise MemoryError("Dense orbital tensors exceed the Psi4 memory budget")
    rotations = Rotations(n, space, orbital_symmetry)
    if not calc.config.quiet:
        output.method_banner("casscf")

    def solve(ops):
        ints = Integrals.from_mo(ref, space, ops)
        return _solve_at(ref, space, target, ints, "casscf", solver, spin, nroots,
                         tol, max_iterations, True, ci_guess_seed)

    ops = Operators.build(ref, c)
    ci = solve(ops)
    initial = ci.energies
    energy = float(weights @ initial)
    radius = 0.5
    history = []
    change = 0.
    rejected = 0
    reason = "macroiteration limit"
    for iteration in range(limit + 1):
        densities = tuple(_average(fn, weights) for fn in
                          (ci.one_rdm, ci.two_rdm, ci.photon_electron_rdm))
        g, h = rotations.derivatives(ops, densities, ref.omega)
        norm = float(np.linalg.norm(g))
        history.append(Macroiteration(iteration, energy, change, norm,
                                      float(max(ci.residual_norms)), radius, rejected))
        if not calc.config.quiet:
            output.echo(f"  QED-CASSCF {iteration:4d}  <E> = {energy:.12f} Eh"
                        f"  dE = {change:.3e}  |g| = {norm:.3e}")
        if norm <= gradient_tol and abs(change) <= energy_tol:
            reason = "converged"
            break
        if iteration == limit:
            break
        for rejected in range(16):
            trial, u, predicted, length = rotations.trial(
                ops, densities, ref.omega, g, h, radius, micro_limit)
            candidate = solve(trial)
            value = float(weights @ candidate.energies)
            ratio = (energy - value) / max(predicted, 1e-16)
            if ratio > 0.05 or (predicted < 1e-12 and value <= energy + 1e-12):
                if ratio > 0.75 and length > 0.8*radius:
                    radius = min(0.75, 2*radius)
                elif ratio < 0.25 and predicted > 1e-12:
                    radius *= 0.5
                change, energy = value - energy, value
                ops, ci, c = trial, candidate, c @ u
                break
            radius = 0.25 * min(radius, length)
        else:
            reason = "trust region failed"
            break

    final = replace(ci, _orbitals=_snapshot(c))
    result = QEDCASSCFResults(
        _ci=final, state_weights=weights, initial_energies=initial, orbital_gradient=_snapshot(g),
        history=tuple(history), gradient_tol=gradient_tol, energy_tol=energy_tol,
        max_macroiterations=limit, max_microiterations=micro_limit,
        max_iterations=max_iterations, reason=reason, _quiet=calc.config.quiet)
    if orbital_output_file is not None and result.converged:
        result.save_orbitals(orbital_output_file)
    return result
