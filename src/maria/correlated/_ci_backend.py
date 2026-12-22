"""Fixed-orbital interface to native/kernels/ci_solver.h (QED-CI 864dc59).

CI vectors are rows, flattened in photon, alpha-string, beta-string order.
All native element counts and offsets must fit the kernel's LP64 integers.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from math import comb
from threading import RLock

import numpy as np

from ._native import load_backend


_lock = RLock()  # Native verbosity and optional RDM scratch are process-global.


@lru_cache(maxsize=1)
def library():
    lib = load_backend()
    f = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    n, d = ct.c_int, ct.c_double
    signatures = {
        "get_string": [f]*3 + [i]*4 + [n]*6 + [d]*5,
        "build_S_diag": [f] + [n]*5 + [d],
        "build_sigma": [f]*5 + [i]*3 + [n]*6 + [d]*5 + [ct.c_bool],
        "build_sigma_s_square": [f]*3 + [i]*2 + [n]*5 + [d],
        "build_one_rdm": [f]*3 + [i] + [n]*6 + [ct.c_bool],
        "build_two_rdm": [f]*3 + [i] + [n]*6 + [ct.c_bool],
        "build_photon_electron_one_rdm": [f]*3 + [i] + [n]*6,
        "build_sigma_reduced": [f, f, i, f, f, f] + [n]*5,
        "set_ci_print_level": [n],
    }
    for name, types in signatures.items():
        function = getattr(lib, name)
        function.argtypes = types
        function.restype = None
    lib.get_ci_print_level.argtypes = []
    lib.get_ci_print_level.restype = n
    return lib


@dataclass(frozen=True)
class Space:
    pairs: int
    orbitals: int
    inactive: int
    n_photon: int

    @property
    def occupied(self):
        return self.inactive + self.orbitals

    @property
    def strings(self):
        return comb(self.orbitals, self.pairs)

    @property
    def links(self):
        return self.pairs * (self.orbitals - self.pairs + 1)

    @property
    def dimension(self):
        return self.strings**2 * (self.n_photon + 1)

    def validate(self, nroots, solver, spin, memory):
        m, p = self.orbitals, self.pairs
        if not 1 <= p <= m or self.inactive < 0:
            raise ValueError("Invalid active electron or orbital count")
        if m > 64:
            raise ValueError("Native CI determinant strings hold at most 64 orbitals")
        dim = self.dimension
        if nroots > dim or (solver == "davidson" and nroots == dim):
            raise ValueError(f"nroots={nroots} incompatible with {solver} CI dimension {dim}")
        if spin is not None:
            # Number of spin-S multiplets = dim(Ms=S) - dim(Ms=S+1).
            def count(s):
                return comb(m, p+s) * comb(m, p-s) if s <= min(p, m-p) else 0
            if nroots > (self.n_photon + 1) * (count(spin) - count(spin + 1)):
                raise ValueError("Too few states of the requested spin for nroots")
        scratch = self.strings * m * comb(m, p-1)
        if max(dim * nroots, scratch, self.occupied**4, 2*self.strings*m*m,
               4*self.strings*self.links, comb(m, min(p, m//2))) > np.iinfo(np.int32).max:
            raise ValueError("CI problem exceeds native 32-bit index limits")
        # Avoid entering unchecked C allocations or forming impossible dense arrays.
        vectors = 4*dim if solver == "dense" else 2*min(dim, max(20*nroots, nroots+30))
        if 8 * (dim*vectors + 2*scratch + self.occupied**4) > memory:
            raise MemoryError(f"{solver} CI dimension {dim} exceeds the Psi4 memory budget")


class Strings:
    """Native excitation lists, determinant diagonals and spin operator."""

    def __init__(self, space, integrals, spin):
        self.space = space
        s = space
        m, p, count = s.orbitals, s.pairs, s.strings
        self.table = np.zeros((count, s.links, 4), dtype=np.int32)
        self.creation = np.zeros((comb(m, p-1), m-p+1, 3), dtype=np.int32)
        self.annihilation = np.zeros((count, p, 3), dtype=np.int32)
        self.exchange = np.zeros((count, m, m, 2), dtype=np.int32)
        self.diagonal = np.zeros(s.dimension)
        self.spin_diagonal = np.zeros(count**2)
        lib = library()
        with _lock:
            level = lib.get_ci_print_level()
            try:
                lib.set_ci_print_level(0)
                lib.get_string(
                    integrals.core_fock, integrals.eri, self.diagonal, self.exchange,
                    self.table, self.creation, self.annihilation, s.n_photon, count,
                    s.occupied, p, m, s.inactive, integrals.core_energy, integrals.omega,
                    integrals.enuc, integrals.dc, -1 if spin is None else spin,
                )
                lib.build_S_diag(self.spin_diagonal, count, s.occupied, p, m, s.inactive, 0.)
            finally:
                lib.set_ci_print_level(level)

    def _rows(self, vectors):
        rows = np.ascontiguousarray(vectors, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.space.dimension:
            raise ValueError("Expected a batch of CI row vectors")
        return rows

    def sigma(self, integrals, vectors):
        s = self.space
        rows = self._rows(vectors)
        out = np.zeros_like(rows)
        library().build_sigma(
            integrals.g, integrals.eri, integrals.d, rows, out, self.table,
            self.creation, self.annihilation, s.pairs, s.orbitals, s.inactive,
            s.occupied, len(rows), s.n_photon, integrals.enuc, integrals.dc,
            integrals.omega, integrals.shift, integrals.core_energy, False,
        )
        return out

    def spin_squared(self, vectors):
        s = self.space
        rows = self._rows(vectors)
        out = np.zeros_like(rows)
        library().build_sigma_s_square(rows, out, self.spin_diagonal, self.exchange, self.table,
                                       s.links, s.orbitals, s.strings, len(rows), s.n_photon, 1.)
        return out

    def rdm(self, vectors, bra, ket, kind, *, photon=None):
        s = self.space
        rows = self._rows(vectors)
        for index in (bra, ket):
            if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
                    or not 0 <= index < len(rows)):
                raise IndexError("CI state index outside computed roots")
        if kind == "two":
            import psi4
            scratch = 2*s.dimension*s.orbitals**2
            if 8 * (scratch + s.occupied**4 + s.orbitals**4) > psi4.get_memory():
                raise MemoryError("Two-electron RDM exceeds the Psi4 memory budget")
        out = np.zeros((s.occupied,) * (4 if kind == "two" else 2))
        sectors = s.n_photon + 1
        if photon is not None:
            if (kind != "one" or isinstance(photon, bool)
                    or not isinstance(photon, (int, np.integer)) or not 0 <= photon < sectors):
                raise ValueError("Expected a photon number between 0 and n_photon")
            # Each contiguous determinant block is a one-sector CI vector.
            rows = rows.reshape(-1, s.strings**2)
            bra, ket = int(bra)*sectors + int(photon), int(ket)*sectors + int(photon)
            sectors = 1
        args = (rows, rows, out, self.table, s.pairs, s.orbitals, s.inactive,
                sectors, bra, ket)
        with _lock:
            if kind == "mixed":
                library().build_photon_electron_one_rdm(*args)
            elif kind == "two":
                library().build_two_rdm(*args, False)
            else:
                library().build_one_rdm(*args, False)
                if photon is not None and s.inactive:
                    # The native core assumes orthonormal complete roots.
                    # Projected sectors instead carry their own bra-ket overlap.
                    np.fill_diagonal(out[:s.inactive, :s.inactive], 2 * (rows[bra] @ rows[ket]))
        return out
