"""Compare one Maria job to the archived tight ethylene analytic and FD data."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import psi4

from maria import CQEDCalculator, CQEDConfig


def calculate(raw):
    target = ("data_repo_2026-11/eth_pipeline_main/results/indep48_np2/mecp/"
              "full_0.10_010/mecp_full_010_converged.xyz")
    with (raw / "geometries.csv").open() as stream:
        atoms = [r for r in csv.DictReader(stream) if r["file"] == target]
    atoms.sort(key=lambda r: int(r["atom_index"]))
    if [r["symbol"] for r in atoms] != list("HHHHCC"):
        raise ValueError("Unexpected ethylene atom order")
    xyz = np.array([[float(r[k+"_A"]) for k in "xyz"] for r in atoms])
    xyz[0] += [.03, .02, .05]
    lines = [f"{r['symbol']} {x:.10f} {y:.10f} {z:.10f}" for r, (x, y, z) in zip(atoms, xyz)]
    geometry = "0 1\n" + "\n".join(lines) + "\nunits angstrom\nsymmetry c1\nno_com\nno_reorient"
    with gzip.open(raw / "orbitals/indep48_np2/mecp_full_0.10_010.orb.gz") as stream:
        guess = np.loadtxt(stream)
    config = CQEDConfig(
        reference="rhf", charge=0, multiplicity=1, dispersion_policy="none",
        lambda_vector=(.1, 0., 0.), omega=.1212727168509417, quiet=True,
        psi4_options=dict(basis="aug-cc-pvdz", scf_type="pk", df_scf_guess=False,
                          e_convergence=1e-12, d_convergence=1e-12))
    job = CQEDCalculator(config=config).casscf(
        geometry, active_electrons=4, active_orbitals=8, spin="singlet", nroots=6,
        state_weights=(1, 1, 0, 0, 0, 0), n_photon=2, orbital_guess=guess,
        tol=1e-12, max_iterations=200, gradient_tol=1e-10)
    gap = (job.energies[1] - job.energies[0]) * psi4.constants.hartree2ev
    np.testing.assert_allclose(gap, .1521, atol=5e-5, rtol=0)
    print(f"Gap {gap:.8f} eV, orbital residual {job.gradient_norm:.3e}")
    values = {"grad0": job.gradient(0), "grad1": job.gradient(1),
              "nac01": job.derivative_coupling(0, 1)}
    print(job.response_diagnostics)
    return values


def compare(raw, values):
    table = raw / "structured/ethylene/runs/2026-12-18_fd_tight/RESULT.csv"
    with table.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["seed"] == "12345"]
    # The four components were separate jobs. This seed admits one common
    # phase for all four, fixed here by H0 x.
    keys = [("H0", "x"), ("H0", "y"), ("C4", "x"), ("C4", "z")]
    for name, array in values.items():
        records = [r for r in rows if r["quantity"] == name]
        if sorted((r["atom"], r["direction"]) for r in records) != sorted(keys):
            raise ValueError(f"Incomplete or duplicate {name} records")
        records.sort(key=lambda r: keys.index((r["atom"], r["direction"])))
        actual = array.ravel()[[0, 1, 12, 14]]
        if name == "nac01":
            actual *= np.sign(actual[0]*float(records[0]["analytic_au"]))
        for column in ("analytic_au", "finite_difference_au"):
            expected = np.array([float(r[column]) for r in records])
            print(name, column, "max absolute error", abs(actual-expected).max())
            np.testing.assert_allclose(actual, expected, rtol=0, equal_nan=False,
                                       atol=5e-6 if name == "nac01" else 1e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_repository", type=Path)
    raw = parser.parse_args().results_repository / "Result_3_Ethylene/results/raw"
    psi4.set_memory("6 GB")
    psi4.set_num_threads(2)
    psi4.core.be_quiet()
    compare(raw, calculate(raw))
