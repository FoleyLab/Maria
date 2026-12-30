"""Fixed-orbital, closed-shell-reference QED-FCI and QED-CASCI."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from itertools import combinations
from numbers import Integral, Real

import numpy as np

from ._ci_backend import Space, Strings, library
from ._hamiltonian import Integrals
from .reference import CorrelatedReference, _snapshot


def _integer(name, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True, eq=False)
class QEDCIResults:
    """Absolute energies (Eh) and real CI vectors with one row per root.

    Roots are zero-based. RDM indices span inactive and active spatial MOs
    in Maria order. The dipole matrix includes nuclei on its diagonal.
    """

    method: str
    solver: str
    spin: str
    tol: float
    reference: CorrelatedReference
    energies: np.ndarray
    ci_vectors: np.ndarray = field(repr=False)
    residual_norms: np.ndarray
    iterations: int
    spin_squared: np.ndarray
    photon_weights: np.ndarray
    _strings: Strings = field(repr=False)
    _orbitals: np.ndarray | None = field(default=None, repr=False)
    ci_guess_seed: int | None = None

    @property
    def converged(self):
        return bool(np.all(self.residual_norms <= self.tol))

    @property
    def nroots(self):
        return len(self.energies)

    @property
    def n_photon(self):
        return self._strings.space.n_photon

    @property
    def energy(self):
        """Lowest requested total energy in Hartree."""
        return float(self.energies[0])

    @property
    def excitation_energies(self):
        return self.energies - self.energy

    @property
    def active_electrons(self):
        return 2 * self._strings.space.pairs

    @property
    def active_orbitals(self):
        return self._strings.space.orbitals

    @property
    def inactive_orbitals(self):
        """Number of doubly occupied spatial MOs preceding the active space."""
        return self._strings.space.inactive

    @property
    def ci_blocks(self):
        """Read-only view indexed by root, photon number, alpha string, beta string."""
        count = self._strings.space.strings
        return self.ci_vectors.reshape(self.nroots, self.n_photon + 1, count, count)

    @cached_property
    def string_occupations(self):
        """Occupied active MO indices for each spin string, in CI order.

        Each row lists zero-based columns of orbitals, including the offset
        for inactive MOs. The same table applies to alpha and beta strings.
        """
        start = self.inactive_orbitals
        active = range(start, start + self.active_orbitals)
        rows = np.array(list(combinations(active, self.active_electrons // 2)), dtype=int)
        rows.setflags(write=False)
        return rows

    def state_overlaps(self, other, *, photon_frame=True):
        """Signed overlaps between this job's roots (rows) and another's (columns).

        Compare QEDCIResults with matching spaces and cavity settings in a
        common Cartesian frame. For CASSCF use the converged job.ci objects.
        Includes inactive determinants and coherent photon motion by default.
        """
        from ._overlap import state_overlaps

        if not isinstance(other, QEDCIResults):
            raise TypeError("Expected QEDCIResults. For CASSCF pass job.ci")
        return state_overlaps(self, other, photon_frame)

    @property
    def photon_numbers(self):
        """Occupation of the selected (possibly displaced) photon basis."""
        return self.photon_weights @ np.arange(self.photon_weights.shape[1])

    def one_rdm(self, state=0, ket=None, *, photon=None):
        """Spin-summed <state|E_pq|ket>. Omit ket for the state density.

        With photon=n return the unnormalized contribution of sector n.
        Summing these matrices recovers the full state or transition density.
        """
        return self._strings.rdm(self.ci_vectors, state, state if ket is None else ket,
                                 "one", photon=photon)

    def two_rdm(self, state=0, ket=None):
        """Spin-free <E_pq E_rs - delta_qr E_ps>, in chemists' index order."""
        return self._strings.rdm(self.ci_vectors, state, state if ket is None else ket, "two")

    def photon_electron_rdm(self, state=0, ket=None):
        """Mixed <(b + b†) E_pq> in the selected photon representation."""
        return self._strings.rdm(self.ci_vectors, state, state if ket is None else ket, "mixed")

    @cached_property
    def dipoles(self):
        """Permanent and transition dipoles (bra, ket, xyz) in e Bohr."""
        ref = self.reference
        c = self.orbitals[:, :self._strings.space.occupied]
        mu = c.T @ ref.dipoles @ c
        n = len(self.energies)
        result = np.empty((n, n, 3))
        for i in range(n):
            for j in range(i, n):
                value = np.einsum("xpq,pq->x", mu, self.one_rdm(i, j))
                if i == j:
                    value += ref.nuclear_dipole
                result[i, j] = result[j, i] = value
        result.setflags(write=False)
        return result

    @property
    def orbitals(self):
        return self.reference.coefficients if self._orbitals is None else self._orbitals

    @property
    def transition_dipoles(self):
        """Ground-to-root dipoles (root, xyz), including the ground permanent dipole."""
        return self.dipoles[0]

    @property
    def oscillator_strengths(self):
        """Length-gauge electronic oscillator strengths from root zero."""
        return (2 / 3) * self.excitation_energies * np.sum(self.transition_dipoles**2, axis=1)


def _spin_projector(strings, spin):
    """Spectral projector in the Ms=0 determinant basis."""
    space = strings.space
    maximum = min(space.pairs, space.orbitals - space.pairs)
    target = spin * (spin + 1)

    def project(rows):
        for s in range(maximum + 1):
            if s != spin:
                other = s * (s + 1)
                rows = (strings.spin_squared(rows) - other * rows) / (target - other)
        return rows

    return project


def _guesses(strings, nroots, project, ci_guess_seed):
    from maria.response.davidson import _orthonormalize

    diagonal = strings.diagonal
    order = np.argsort(diagonal, kind="stable")
    size = min(4*nroots, len(order))
    guesses = []
    for start in range(0, len(order), size):
        indices = order[start:start+size]
        block = np.zeros((len(indices), len(order)))
        block[np.arange(len(indices)), indices] = 1.
        if project is None:
            guesses = block
            break
        block = project(block)
        block = block[np.linalg.norm(block, axis=1) > 1e-10]
        guesses.extend(_orthonormalize(block, np.asarray(guesses), 1e-7))
        if len(guesses) >= size:
            break
    if len(guesses) < nroots:
        raise RuntimeError("Insufficient independent spin-projected CI guesses")
    guesses = np.asarray(guesses[:size])
    if ci_guess_seed is None or len(guesses) == len(order):
        return guesses
    # A low diagonal can miss an entire symmetry block. A converged
    # residual in the represented blocks alone does not certify root order.
    # Include reproducible full-support guesses without changing global RNG.
    probes = np.random.default_rng(ci_guess_seed).standard_normal((nroots, len(order)))
    if project is not None:
        probes = project(probes)
    return np.vstack((guesses, probes))


def _solve(integrals, strings, solver, spin, nroots, tol, max_iterations, ci_guess_seed=None):
    project = None if spin is None else _spin_projector(strings, spin)
    if solver == "dense":
        h = integrals.dense(strings)
        if project is not None:
            s2, basis = np.linalg.eigh(strings.spin_squared(np.eye(len(h))))
            basis = basis[:, np.abs(s2 - spin*(spin+1)) < 1e-8]
            h = basis.T @ h @ basis
        energies, columns = np.linalg.eigh(h)
        vectors = columns[:, :nroots]
        if project is not None:
            vectors = basis @ vectors
        return energies[:nroots], np.ascontiguousarray(vectors.T), 1

    from maria.response.davidson import davidson_solve

    result = davidson_solve(
        lambda rows: strings.sigma(integrals, rows), strings.diagonal,
        _guesses(strings, nroots, project, ci_guess_seed), nroots,
        tol=tol, max_iterations=max_iterations,
        project_corrections=project,
    )
    if not result.converged:
        raise RuntimeError(f"CI Davidson failed to converge after {result.n_iterations} iterations "
                           f"(largest residual {max(result.residual_norms):.3e} Eh)")
    return result.eigenvalues, np.ascontiguousarray(result.eigenvectors.T), result.n_iterations


def _prepare(calc, geometry, *, active=None, nroots=1, n_photon=1, solver="davidson",
           tol=1e-9, max_iterations=100, spin="no", photon_basis="coherent",
           reference_orbitals=None):
    """Validate the CI problem and prepare one immutable SCF reference."""
    import psi4

    nroots = _integer("nroots", nroots)
    n_photon = _integer("n_photon", n_photon, 0)
    max_iterations = _integer("max_iterations", max_iterations)
    if not isinstance(tol, Real) or isinstance(tol, bool) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if solver not in ("dense", "davidson"):
        raise ValueError("solver must be 'dense' or 'davidson'")
    if solver == "dense" and n_photon != 1:
        raise ValueError("Dense CI requires n_photon=1")
    targets = {"no": None, "singlet": 0, "triplet": 1, "quintet": 2}
    if spin not in targets:
        raise ValueError("spin must be no, singlet, triplet or quintet")
    target = targets[spin]
    if active is not None:
        electrons = _integer("active_electrons", active[0])
        m = _integer("active_orbitals", active[1])
        if electrons % 2 or electrons > 2*m:
            raise ValueError("active_electrons must be even and fit in active_orbitals")
        pairs = electrons // 2
    library()
    ref = calc._correlated_reference(geometry, photon_basis=photon_basis,
                                     reference_orbitals=reference_orbitals)
    if active is None:
        pairs, m = ref.ndocc, ref.wfn.nmo()
    space = Space(pairs, m, ref.ndocc - pairs, n_photon)
    if space.occupied > ref.wfn.nmo() or space.inactive < 0:
        raise ValueError("Active space exceeds the reference electrons or orbitals")
    space.validate(nroots, solver, target, psi4.get_memory())
    return ref, space, target


def run_ci(calc, geometry, *, active=None, nroots=1, n_photon=1, solver="davidson",
           tol=1e-9, max_iterations=100, spin="no", photon_basis="coherent",
           reference_orbitals=None, ci_guess_seed=None):
    if ci_guess_seed is not None:
        if solver != "davidson":
            raise ValueError("ci_guess_seed requires Davidson")
        ci_guess_seed = _integer("ci_guess_seed", ci_guess_seed, 0)
    ref, space, target = _prepare(
        calc, geometry, active=active, nroots=nroots, n_photon=n_photon, solver=solver,
        tol=tol, max_iterations=max_iterations, spin=spin, photon_basis=photon_basis,
        reference_orbitals=reference_orbitals)
    integrals = Integrals.transform(ref, space)
    return _solve_at(ref, space, target, integrals, "fci" if active is None else "casci",
                     solver, spin, nroots, tol, max_iterations, calc.config.quiet, ci_guess_seed)


def _solve_at(ref, space, target, integrals, method, solver, spin, nroots, tol,
              max_iterations, quiet, ci_guess_seed=None):
    n_photon = space.n_photon
    strings = Strings(space, integrals, target)
    energies, vectors, iterations = _solve(integrals, strings, solver, target, nroots,
                                           tol, max_iterations, ci_guess_seed)
    residuals = np.linalg.norm(strings.sigma(integrals, vectors) - energies[:, None]*vectors, axis=1)
    if not np.isfinite(residuals).all() or np.max(residuals) > tol:
        raise RuntimeError(f"CI residual check failed: {residuals} Eh")
    s2 = strings.spin_squared(vectors)
    if target is not None and np.max(np.linalg.norm(s2 - target*(target+1)*vectors, axis=1)) > 1e-7:
        raise RuntimeError("Computed roots are outside the requested spin sector")
    weights = (vectors.reshape(nroots, n_photon+1, -1)**2).sum(axis=2)
    result = QEDCIResults(
        method=method, solver=solver, spin=spin, tol=tol, ci_guess_seed=ci_guess_seed,
        reference=ref,
        energies=_snapshot(energies), ci_vectors=_snapshot(vectors), iterations=iterations,
        residual_norms=_snapshot(residuals), spin_squared=_snapshot(np.sum(s2*vectors, axis=1)),
        photon_weights=_snapshot(weights), _strings=strings,
    )
    if not quiet:
        from maria.utils import output

        if result.method == "casci":
            output.method_banner("casci")
        label = "QED-" + result.method.upper()
        output.banner(f"{label} ({solver}, {space.dimension} configurations)")
        output.echo("  Root       Energy (Eh)       <S²>       <n>    Residual (Eh)")
        for i, energy in enumerate(energies):
            output.echo(f"  {i:4d}  {energy:17.10f}  {result.spin_squared[i]:9.5f}"
                        f"  {result.photon_numbers[i]:8.5f}  {residuals[i]:12.3e}")
        output.property_(f"{label} lowest requested energy", result.energy)
    return result
