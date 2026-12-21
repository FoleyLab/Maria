"""Record small upstream QED-CI fixtures in fresh, single-threaded processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


REVISION = "864dc59bd1856c0e40be2f78ef8ccb3df2e6962a"
LIH = """0 1
Li 0 0 0
H 0 0 1.4
units angstrom
symmetry c1
no_reorient
no_com
"""
WATER = """0 1
O
H 1 1.1
H 1 1.1 2 104
units angstrom
symmetry c1
"""
CONTROLS = dict(QED_RANDOM_SEED="12345", QED_SCF_GUESS_DF="0", OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="0")
ZERO = dict(lambda_vector=(0., 0., 0.), omega=0., max_photons=0)
CAS = dict(active_electrons=2, active_orbitals=2)
CASES = {
    "water_fci_zero": dict(method="fci", n_roots=4, **ZERO),
    "lih_fci_zero": dict(method="fci", **ZERO),
    "lih_fci": dict(method="fci"),
    "lih_fci_number": dict(method="fci", reference_orbitals="canonical", photon_basis="number"),
    "lih_casci": dict(method="casci", **CAS),
    "lih_casci_full": dict(method="casci", active_electrons=4, active_orbitals=6),
    "lih_casci_dse": dict(method="casci", omega=0., max_photons=0, **CAS),
    "lih_casscf": dict(method="casscf", state_weights=(1., 0.), **CAS),
    "lih_sa": dict(method="casscf", state_weights=(0.5, 0.5), **CAS),
    "lih_unequal": dict(method="casscf", state_weights=(0.75, 0.25), **CAS),
}


def record(name):
    import numpy as np
    import psi4
    import qed_ci
    from qed_ci.output import calculation_output

    psi4.set_num_threads(1)
    geometry = WATER if name.startswith("water") else LIH
    options = dict(reference="rhf", charge=0, multiplicity=1, n_roots=2,
                   lambda_vector=(0., 0., 0.05), omega=0.12, max_photons=1,
                   psi4_options=dict(basis="sto-3g", scf_type="pk",
                                     e_convergence=1e-10, d_convergence=1e-10),
                   ci_solver=qed_ci.CISolverOptions(threshold=1e-9), quiet=True)
    config = qed_ci.CQEDConfig(**(options | CASES[name]))
    if name == "lih_sa":
        with calculation_output(config):
            from nuclear_grad import nuclear_grad
            job = nuclear_grad(geometry, config=config)
            job.compute_grad(0, 0)
            job.compute_grad(1, 1)
            job.compute_grad(0, 1, deriv_type="full")
    else:
        job = qed_ci.calculate(geometry, config)
    data = job.result.summary()
    if data["effective"]["method"] != config.method:
        raise RuntimeError(f"{name}: unexpected method")
    for stage, status in data["convergence"].items():
        if not status.get("applicable", True) or status["converged"] is True:
            continue
        # The canonical Psi4-only route publishes no SCF iteration diagnostics.
        if (stage == "scf" and name == "lih_fci_number" and status["converged"] is None
                and status["reason"] == "psi4_diagnostics_unavailable"):
            continue
        raise RuntimeError(f"{name}: {data['convergence']}")
    src = Path(os.environ["PYTHONPATH"])
    for module in ("qed_ci", "helper_PFCI", "helper_cqed_rhf", "nuclear_grad"):
        if module in sys.modules:
            Path(sys.modules[module].__file__).resolve().relative_to(src)
    provenance = data["provenance"]
    provenance["backend"] = str(Path(provenance["backend"]).relative_to(src.parent))
    result = {key: data[key] for key in ("energies", "effective", "convergence",
                                         "properties", "warnings")}
    result["input_geometry"] = geometry
    if name in ("lih_casci", "lih_fci_number", "lih_sa"):
        fields = {
            "lih_casci": "D C d_ao q_PF_ao d_cmo d_c d_exp H_spatial2 gkl2 occupied_J E_core",
            "lih_fci_number": "d_c d_exp d_cmo",
            "lih_sa": "opt_C D_tu_avg D_tuvw_avg Dpe_tu_avg",
        }
        result["arrays"] = {k: np.asarray(getattr(job, k)).tolist()
                            for k in fields[name].split()}
    Path("result.json").write_text(json.dumps([provenance, result], allow_nan=False))


def capture(root, output):
    from importlib.metadata import version

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--", "src", "tools"):
        raise ValueError(f"Use a clean upstream checkout at {REVISION}")
    build = json.loads((root / "build/backend/manifest.json").read_text())
    binary = root / "src/cfunctions.so"
    if hashlib.sha256(binary.read_bytes()).hexdigest() != build["library_sha256"]:
        raise ValueError("Rebuild the upstream library and manifest together")
    env = {k: v for k, v in os.environ.items() if not k.startswith("QED_")}
    env.update(CONTROLS, PYTHONPATH=str(root / "src"))
    bundle = dict(revision=REVISION, controls=CONTROLS, platform=build["platform"],
                  compiler=build["compiler"].splitlines()[0], blas=build["backend"],
                  packages={p: version(p) for p in ("scipy", "numba", "llvmlite", "psutil")},
                  cases={})
    for name in CASES:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", name],
                           check=True, cwd=tmp, env=dict(env, PSI_SCRATCH=tmp))
            provenance, result = json.loads((Path(tmp) / "result.json").read_text())
        if (provenance["backend_sha256"] != build["library_sha256"]
                or provenance != bundle.setdefault("engine", provenance)):
            raise ValueError("Unexpected build loaded")
        bundle["cases"][name] = result
        print(name, result["energies"]["final"], flush=True)
    with output.open("x") as stream:
        stream.write(json.dumps(bundle, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.case:
        record(args.case)
    elif args.upstream and args.output:
        capture(args.upstream.resolve(), args.output)
    else:
        parser.error("supply --upstream and --output")
