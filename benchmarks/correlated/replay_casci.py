"""Exercise the native CI ABI on the frozen LiH CAS(2,2) problem.

Run in a fresh process. The extra diagonal and string tables below are the
inputs to helper_PFCI.c_get_roots in upstream 864dc59's qed_casci_energy.py.
No upstream Python code or new SCF calculation is needed.
"""
import ctypes
import json
from pathlib import Path

import numpy as np

from maria.correlated._native import load_backend


def main():
    case = json.loads(Path(__file__).with_name("reference.json").read_text())["cases"]["lih_casci"]
    data = case["arrays"]
    d = np.ascontiguousarray(np.array(data["d_cmo"])[:3, :3])
    h = np.array(data["gkl2"])
    eri = np.array(data["occupied_J"]).reshape(9, 9)
    diagonal = np.array([-7.856679201849153, -7.67455354060345, -7.67455354060345,
                         -7.072565795519341, -7.736679201849153, -7.554553540603451,
                         -7.55455354060345, -6.952565795519341])
    spin = np.array([0., 1., 1., 0., 0., 0., 0., 0.])
    table = np.int32([0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1])
    creation = np.int32([0, -1, 0, 1, -1, 1])
    annihilation = np.int32([0, -1, 0, 0, -1, 1])
    b = np.int32([0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1])
    order = np.int32([0, 4, 1, 2, 5, 6, 3, 7])
    # Active alpha electrons, active/inactive/total orbitals, photon cutoff,
    # initial/max subspace dimensions, roots and iteration cap.
    sizes = np.int32([1, 2, 1, 6, 1, 8, 8, 2, 100])
    constants = np.array([1.1339511657214287, data["d_c"], case["effective"]["omega"],
                          data["d_exp"] - 2 * d[0, 0], 1e-9, data["E_core"]])
    energies, vectors = np.zeros(2), np.zeros((2, 8))
    floating = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    roots = load_backend().get_roots
    roots.argtypes = [floating] * 8 + [integer] * 5 + [
        floating, integer, ctypes.c_bool, ctypes.c_double]
    roots.restype = None
    roots(h, eri, d, diagonal, spin, spin.copy(), energies, vectors, table,
          creation, annihilation, b, sizes, constants, order, False, -1.0)
    # The solver overwrites the iteration cap and threshold with status and residual.
    if sizes[8] != 0 or not 0 <= constants[4] <= 1e-9:
        raise RuntimeError(f"LiH CASCI failed with status {sizes[8]}, residual {constants[4]}")
    np.testing.assert_allclose(energies, case["energies"]["final"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(vectors @ vectors.T, np.eye(2), rtol=0, atol=1e-10)


if __name__ == "__main__":
    main()
