"""Check the orbital handoff independently of any correlated solver."""
import json
from pathlib import Path

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.scf.restricted import CQEDSCF


CASES = json.loads((Path(__file__).resolve().parents[1] /
                    "benchmarks/correlated/reference.json").read_text())["cases"]
GEOMETRY = CASES["lih_casci"]["input_geometry"]
CONFIG = CQEDConfig(lambda_vector=(0., 0., 0.05), omega=0.12, reference="rhf",
                    psi4_options=CASES["lih_casci"]["effective"]["psi4_options"],
                    dispersion_policy="none", quiet=True)


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean()
    psi4.core.clean_options()


@pytest.mark.parametrize("basis, case", [("number", "lih_fci_number"), ("coherent", "lih_casci")])
def test_exact_maria_orbitals(monkeypatch, basis, case):
    """A deliberate MO sign convention exposes any fallback to the Psi4 guess."""
    original = CQEDSCF._canonicalize
    final = []
    starts = []
    energy = psi4.energy

    def warm_start(*args, **kwargs):
        e, wfn = energy(*args, **kwargs)
        starts.append(np.array(wfn.Ca()))
        return e, wfn

    def signed_orbitals(self, fock, orthogonalizer):
        eps, c, occ, density = original(self, fock, orthogonalizer)
        # Flip a virtual column relative to the initial determinant.
        i = self.ndocc
        if c[:, i] @ starts[-1][:, i] > 0:
            c[:, i] *= -1
        final.append(c.copy())
        return eps, c, occ, density

    monkeypatch.setattr(psi4, "energy", warm_start)
    monkeypatch.setattr(CQEDSCF, "_canonicalize", signed_orbitals)
    calc = CQEDCalculator(config=CONFIG)
    ref = calc._correlated_reference(GEOMETRY, photon_basis=basis)
    assert len(starts) == 1
    assert ref.diagnostics["iterations"] == len(final) > 0
    assert ref.diagnostics["converged"]
    assert ref.scf_lambda_vector == ((0., 0., 0.) if basis == "number" else CONFIG.lambda_vector)
    assert ref.lambda_vector == calc.config.lambda_vector == (0., 0., 0.05)
    assert ref.coefficients[:, ref.ndocc] @ starts[0][:, ref.ndocc] < 0
    inputs = ref._pf_inputs()
    key = "RHF C" if basis == "number" else "CQED-RHF C"
    for c in (ref.coefficients, ref.wfn.Ca().np, ref.wfn.Cb().np,
              inputs[key], inputs["PSI4 WFN"].Ca().np):
        np.testing.assert_array_equal(c, final[-1])
    np.testing.assert_array_equal(inputs["1-E DIPOLE MATRIX MO"], final[-1].T @ ref.d_ao @ final[-1])
    np.testing.assert_array_equal(ref.wfn.Fa().np, ref.fock)
    assert ref.wfn.energy() == ref.energy
    assert ref.energy == pytest.approx(CASES[case]["energies"]["reference"], abs=1e-9)
    arrays = CASES[case]["arrays"]
    assert ref.displacement == pytest.approx(arrays["d_exp"], abs=1e-9)
    assert ref.dipole_energy == pytest.approx(arrays["d_c"], abs=1e-9)
    np.testing.assert_allclose(ref.d_ao, CASES["lih_casci"]["arrays"]["d_ao"], atol=1e-12)
    np.testing.assert_allclose(ref.quadrupole_pf, CASES["lih_casci"]["arrays"]["q_PF_ao"], atol=1e-12)
    np.testing.assert_allclose(ref.coefficients.T @ ref.fock @ ref.coefficients,
                               np.diag(ref.orbital_energies), atol=1e-10)
    overlap = np.asarray(ref.wfn.S())
    np.testing.assert_allclose(ref.coefficients.T @ overlap @ ref.coefficients,
                               np.eye(ref.wfn.nmo()), atol=1e-10)
    assert np.trace(ref.density @ overlap) == pytest.approx(ref.ndocc)
    inputs[key][:] = 0
    inputs["PSI4 WFN"].Ca().np[:] = 0
    assert not ref.coefficients.flags.writeable
    np.testing.assert_array_equal(ref.wfn.Ca().np, final[-1])
    np.testing.assert_array_equal(ref.coefficients, final[-1])


def test_number_projection_at_physical_coupling():
    coupling = (0.02, -0.03, 0.04)
    calc = CQEDCalculator(config=CONFIG.copy_with(lambda_vector=coupling))
    number = calc._correlated_reference(GEOMETRY, photon_basis="number")
    coherent = calc._correlated_reference(GEOMETRY)
    np.testing.assert_allclose(number.d_ao, coherent.d_ao, atol=1e-12)
    np.testing.assert_allclose(number.quadrupole_pf, coherent.quadrupole_pf, atol=1e-12)
    nuclear = np.dot(coupling, number.nuclear_dipole)
    np.testing.assert_allclose(number.scaled_dipole, nuclear * number.d_ao)
    electronic = 2 * np.trace(coherent.density @ coherent.d_ao)
    np.testing.assert_allclose(coherent.scaled_dipole, -electronic * coherent.d_ao)
    assert not np.allclose(number.density, coherent.density)


@pytest.mark.parametrize("basis", ["coherent", "number"])
def test_zero_coupling(basis):
    calc = CQEDCalculator(config=CONFIG.copy_with(lambda_vector=(0., 0., 0.), omega=0.))
    ref = calc._correlated_reference(GEOMETRY, photon_basis=basis)
    assert ref.energy == pytest.approx(CASES["lih_fci_zero"]["energies"]["reference"], abs=1e-9)
    assert ref.dipole_energy == 0.
    assert not ref.d_mo.any() and not ref.quadrupole_pf.any()


@pytest.mark.parametrize("settings, kwargs, error", [
    ({"reference": "uhf"}, {}, "singlet RHF"),
    ({"reference": "rks", "functional": "PBE0"}, {}, "singlet RHF"),
    ({}, {"reference_orbitals": "canonical"}, "canonical"),
    ({}, {"photon_basis": "number", "reference_orbitals": "qed_rhf"}, "canonical"),
    ({"charge": 1}, {"photon_basis": "number"}, "disagree"),
    ({"omega": -0.1}, {}, "omega"),
])
def test_invalid_requests_fail_before_scf(settings, kwargs, error, monkeypatch):
    monkeypatch.setattr(psi4, "energy", lambda *args, **kw: pytest.fail("unexpected SCF"))
    calc = CQEDCalculator(config=CONFIG.copy_with(**settings))
    with pytest.raises(ValueError, match=error):
        calc._correlated_reference(GEOMETRY, **kwargs)
