"""Fixed-orbital QED-CI numerical regressions against upstream 864dc59."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.correlated import QEDCIResults


CASES = json.loads((Path(__file__).resolve().parents[1] /
                    "benchmarks/correlated/reference.json").read_text())["cases"]
LIH = CASES["lih_casci"]["input_geometry"]
SPACE = dict(active_electrons=2, active_orbitals=2)
native = pytest.mark.skipif(
    importlib.util.find_spec("maria_qed_native") is None and os.getenv("MARIA_REQUIRE_NATIVE") != "1",
    reason="optional native kernels absent",
)


def calculator(name="lih_casci"):
    options = CASES[name]["effective"]
    return CQEDCalculator(config=CQEDConfig(
        lambda_vector=options["lambda_vector"], omega=options["omega"],
        psi4_options=options["psi4_options"], reference="rhf",
        charge=0, multiplicity=1, dispersion_policy="none", quiet=True,
    ))


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean()
    psi4.core.clean_options()


@native
@pytest.mark.parametrize("name", [name for name, case in CASES.items()
                                  if case["effective"]["method"] in ("fci", "casci")])
def test_upstream(name, monkeypatch):
    case = CASES[name]
    options = case["effective"]
    calc = calculator(name)
    method = options["method"]
    args = dict(nroots=options["n_roots"], n_photon=options["max_photons"],
                photon_basis=options["photon_basis"])
    if method == "casci":
        args.update(active_electrons=options["active_electrons"],
                    active_orbitals=options["active_orbitals"])
    calls = []
    energy = psi4.energy

    def count(*args, **kwargs):
        calls.append(1)
        return energy(*args, **kwargs)

    monkeypatch.setattr(psi4, "energy", count)
    result = getattr(calc, method)(case["input_geometry"], **args)
    assert isinstance(result, QEDCIResults)
    assert result.method == method and result.converged
    assert result.nroots == args["nroots"]
    assert result.n_photon == args["n_photon"]
    assert result.ci_vectors.shape == (result.nroots, options["engine"]["H_dim"])
    np.testing.assert_allclose(result.energies, case["energies"]["final"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.excitation_energies, case["energies"]["excitation"],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.ci_vectors @ result.ci_vectors.T,
                               np.eye(result.nroots), atol=1e-10)
    np.testing.assert_allclose(result.photon_weights.sum(axis=1), 1., atol=1e-12)
    # Upstream stores only the upper triangle. Transition signs are arbitrary.
    expected = np.array(case["properties"]["dipole"]["value"])
    upper = np.triu_indices(result.nroots)
    np.testing.assert_allclose(abs(result.dipoles[upper]), abs(expected[upper]), atol=1e-7)
    for i in range(result.nroots):
        np.testing.assert_allclose(result.dipoles[i, i], expected[i, i], atol=1e-7)
    assert result.oscillator_strengths[0] == 0.
    assert np.all(result.oscillator_strengths >= 0)
    assert calls == [1]


@native
@pytest.mark.parametrize("spin", ["no", "singlet", "triplet", "quintet"])
def test_spin_and_dense(spin):
    calc = calculator()
    iterative = calc.fci(LIH, nroots=2, spin=spin)
    dense = calc.fci(LIH, nroots=2, spin=spin, solver="dense")
    np.testing.assert_allclose(iterative.energies, dense.energies, rtol=0, atol=1e-9)
    if spin != "no":
        np.testing.assert_allclose(iterative.spin_squared,
                                   {"singlet": 0, "triplet": 2, "quintet": 6}[spin], atol=1e-9)
    else:
        np.testing.assert_allclose(iterative.photon_weights, dense.photon_weights, atol=1e-8)
        np.testing.assert_allclose(iterative.oscillator_strengths, dense.oscillator_strengths,
                                   atol=1e-8)


@native
def test_full_space_and_frozen_core():
    calc = calculator()
    fci = calc.fci(LIH, nroots=2)
    full = calc.casci(LIH, active_electrons=4, active_orbitals=6, nroots=2)
    small = calc.casci(LIH, **SPACE, solver="dense", nroots=2)
    np.testing.assert_allclose(full.energies, fci.energies, rtol=0, atol=1e-10)
    assert fci.energy < small.energy < small.reference.energy
    assert small.active_electrons == small.active_orbitals == 2
    assert small.one_rdm()[0, 0] == pytest.approx(2.)
    with pytest.raises(IndexError):
        small.one_rdm(-1)
    with pytest.raises(IndexError):
        small.two_rdm(0, 2)
    with pytest.raises(IndexError):
        small.photon_electron_rdm(0.5)


@native
@pytest.mark.parametrize("basis", ["coherent", "number"])
def test_rdms_reconstruct_energy(basis):
    result = calculator().casci(LIH, **SPACE, nroots=2, n_photon=2, photon_basis=basis)
    ref = result.reference
    n = 3
    c = ref.coefficients[:, :n]
    block = psi4.core.Matrix.from_array(c)
    mints = psi4.core.MintsHelper(ref.wfn.basisset())
    eri = np.array(mints.mo_eri(block, block, block, block)).reshape((n,)*4)
    d = ref.d_mo[:n, :n]
    eri += np.einsum("pq,rs->pqrs", d, d)
    h = c.T @ (ref.kinetic + ref.potential + ref.quadrupole_pf + ref.scaled_dipole) @ c
    for i in range(2):
        for j in range(2):
            one = result.one_rdm(i, j)
            two = result.two_rdm(i, j)
            mixed = result.photon_electron_rdm(i, j)
            assert np.trace(one) == pytest.approx(4 * (i == j), abs=1e-10)
            np.testing.assert_allclose(np.einsum("pqrr->pq", two), 3 * one, atol=1e-10)
            np.testing.assert_allclose(one, result.one_rdm(j, i).T, atol=1e-10)
            np.testing.assert_allclose(two, result.two_rdm(j, i).transpose(1, 0, 3, 2), atol=1e-10)
            np.testing.assert_allclose(mixed, result.photon_electron_rdm(j, i).T, atol=1e-10)
            photon = result.ci_vectors.reshape(2, 3, -1)
            number = np.einsum("pi,p,pi->", photon[i], np.arange(3), photon[j])
            value = ((ref.nuclear_repulsion + ref.dipole_energy) * (i == j)
                     + np.sum(h * one) + 0.5 * np.sum(eri * two) + ref.omega * number
                     - np.sqrt(ref.omega/2) * (np.sum(d * mixed) - ref.displacement*np.trace(mixed)/4))
            assert value == pytest.approx(result.energies[i] * (i == j), abs=1e-9)
            if i == j:
                assert number == pytest.approx(result.photon_numbers[i])


@native
def test_photon_replicas():
    result = calculator("lih_fci_zero").fci(LIH, nroots=4, n_photon=1, solver="dense")
    np.testing.assert_allclose(result.energies, np.repeat(CASES["lih_fci_zero"]["energies"]["final"], 2),
                               rtol=0, atol=1e-9)


@native
def test_decoupled_photon_ladder():
    ground, excited = CASES["lih_fci_zero"]["energies"]["final"]
    omega = (excited - ground) / 3
    config = calculator("lih_fci_zero").config.copy_with(omega=omega)
    result = CQEDCalculator(config=config).fci(LIH, nroots=3, n_photon=2)
    np.testing.assert_allclose(result.energies, ground + omega * np.arange(3),
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.photon_weights, np.eye(3), rtol=0, atol=1e-9)


@native
@pytest.mark.parametrize("basis", ["coherent", "number"])
def test_water_three_inactive_orbitals(basis):
    case = CASES["water_fci_zero"]
    config = calculator("water_fci_zero").config.copy_with(
        lambda_vector=(0.016, 0.025, 0.039), omega=0.12,
    )
    calc = CQEDCalculator(config=config)
    args = dict(active_electrons=4, active_orbitals=4, nroots=2, photon_basis=basis)
    a = calc.casci(case["input_geometry"], **args)
    b = calc.casci(case["input_geometry"], solver="dense", **args)
    np.testing.assert_allclose(a.energies, b.energies, rtol=0, atol=1e-9)
    np.testing.assert_allclose(a.photon_weights, b.photon_weights, atol=1e-8)
    np.testing.assert_allclose(a.one_rdm()[:3, :3], 2 * np.eye(3), atol=1e-12)
    assert np.trace(a.one_rdm()) == pytest.approx(10)


@native
def test_output_and_lazy_properties(capsys):
    config = calculator().config
    calc = CQEDCalculator(config=config.copy_with(quiet=False))
    result = calc.casci(LIH, **SPACE)
    assert "QED-CASCI lowest requested energy" in capsys.readouterr().out
    assert calc.geometry == LIH and "dipoles" not in vars(result)
    calculator().fci(LIH)
    assert not capsys.readouterr().out


@native
def test_solver_guards():
    calc = calculator()
    with pytest.raises(ValueError, match="Active space"):
        calc.casci(LIH, active_electrons=6, active_orbitals=4)
    with pytest.raises(ValueError, match="spin"):
        calc.casci(LIH, **SPACE, spin="quintet")
    with pytest.raises(ValueError, match="dimension"):
        calc.casci(LIH, **SPACE, nroots=8)
    with pytest.raises(RuntimeError, match="converge"):
        calc.fci(LIH, max_iterations=1)


@pytest.mark.parametrize("kwargs", [
    {"nroots": 0}, {"n_photon": -1}, {"solver": "dense", "n_photon": 0},
    {"solver": "other"}, {"tol": np.nan}, {"active_electrons": 3},
    {"active_orbitals": 0}, {"spin": "doublet"}, {"max_iterations": 1.2},
])
def test_invalid_before_scf(kwargs, monkeypatch):
    monkeypatch.setattr(psi4, "energy", lambda *a, **kw: pytest.fail("unexpected SCF"))
    with pytest.raises(ValueError):
        calculator().casci(LIH, **(SPACE | kwargs))
