"""Internal checks on frozen QED-CI data, independent of the native library."""
import json
from pathlib import Path

import numpy as np


REFERENCE = Path(__file__).resolve().parents[1] / "benchmarks/correlated/reference.json"
CASES = json.loads(REFERENCE.read_text())["cases"]


def close(actual, expected, tol=1e-9):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0, equal_nan=False)


def test_root_and_reference_consistency():
    for name, case in CASES.items():
        energies = case["energies"]
        final = np.asarray(energies["final"])
        assert final.shape == (case["effective"]["n_roots"],)
        assert np.isfinite(final).all() and np.all(np.diff(final) >= 0)
        close(energies["excitation"], final - final[0])
        assert case["convergence"]["ci_final"]["converged"]
        if name.startswith("lih_"):
            close(energies["rhf_reference"], CASES["lih_fci_zero"]["energies"]["reference"])
        if case["effective"]["method"] == "casscf":
            assert case["convergence"]["casscf"]["converged"]
            close(energies["initial_ci"], CASES["lih_casci"]["energies"]["final"])
            close(energies["state_average"], np.dot(case["effective"]["state_weights"], final))
    close(CASES["lih_casci_full"]["energies"]["final"], CASES["lih_fci"]["energies"]["final"])
    # Upstream test_h2o_qed_fci_no_cavity includes duplicate zero-frequency
    # photon replicas. Here max_photons=0 leaves only the electronic states.
    close(CASES["water_fci_zero"]["energies"]["final"][:2], [-75.0129801827, -74.7364625844])


def test_dipole_and_dse_conventions():
    arrays = CASES["lih_casci"]["arrays"]
    density, d, c = (np.asarray(arrays[k]) for k in ("D", "d_ao", "C"))
    close(density, c[:, :2] @ c[:, :2].T)
    close(arrays["d_cmo"], c.T @ d @ c)
    close(arrays["d_exp"], 2 * np.trace(density @ d))
    for name in ("lih_casci", "lih_fci_number"):
        a = CASES[name]["arrays"]
        close(a["d_c"], 0.5 * a["d_exp"] ** 2)
    close(CASES["lih_casci_dse"]["energies"]["reference"],
          CASES["lih_casci"]["energies"]["reference"])


def test_state_derivatives():
    sa = CASES["lih_sa"]
    props = sa["properties"]
    for state in range(2):
        gradient = np.asarray(props[f"gradient_state_{state}"]["value"])
        assert gradient.shape == (2, 3)
        close(gradient.sum(axis=0), 0)
    gap = sa["energies"]["excitation"][1]
    nac = np.asarray(props["nac_0_1_full"]["value"])
    assert nac.shape == (2, 3) and np.linalg.norm(nac) > 0
    close(props["h0_0_1_full"]["value"], gap * nac)


def test_maria_lih_reference(tmp_path, monkeypatch):
    """The future CI adapter needs the electronic projection and one-spin D."""
    import pytest
    pytest.importorskip("psi4")
    from maria import CQEDCalculator, CQEDConfig

    monkeypatch.chdir(tmp_path)
    case = CASES["lih_casci"]
    options = case["effective"]
    calc = CQEDCalculator(config=CQEDConfig(
        lambda_vector=tuple(options["lambda_vector"]), omega=options["omega"],
        psi4_options=options["psi4_options"].copy(), reference="rhf",
        charge=0, multiplicity=1, dispersion_policy="none", quiet=True,
    ))
    energy, scf = calc._run_scf(case["input_geometry"])
    close(energy, case["energies"]["reference"])
    close(scf["density"], case["arrays"]["D"], tol=1e-7)
    close(scf["d_ao"], case["arrays"]["d_ao"])
    close(scf["d_exp_el"], case["arrays"]["d_exp"], tol=1e-8)
