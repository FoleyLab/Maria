"""Mulliken populations from the converged CQED spin densities."""

from unittest.mock import patch

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig


WATER = """0 1
O 0 0 0
H 0 -0.757 0.586
H 0  0.757 0.586
no_com
no_reorient
symmetry c1
"""
OH = """0 2
O 0 0 0
H 0 0 0.9693
no_com
no_reorient
symmetry c1
"""
H2_PLUS = """1 2
H 0 0 -0.5
H 0 0  0.5
no_com
no_reorient
symmetry c1
"""


def calculator(reference, coupling=0.0, charge=0):
    psi4.core.clean()
    psi4.core.clean_options()
    return CQEDCalculator(config=CQEDConfig(
        lambda_vector=(0.0, 0.0, coupling), omega=0.1,
        psi4_options={"basis": "cc-pvdz", "scf_type": "pk",
                      "e_convergence": 1e-10, "d_convergence": 1e-9},
        reference=reference, functional="PBE0" if reference.endswith("ks") else None,
        charge=charge, multiplicity=2 if reference.startswith("u") else 1,
        dispersion_policy="none", quiet=True,
    ))


@pytest.mark.parametrize("reference", ["rhf", "rks", "uhf", "uks"])
def test_zero_coupling_matches_psi4(reference):
    calc = calculator(reference)
    cfg = calc.config
    geometry = WATER if cfg.multiplicity == 1 else OH
    psi4.set_options({**cfg.psi4_options, "reference": reference})
    _, wfn = psi4.energy(cfg.functional or "scf", molecule=psi4.geometry(geometry), return_wfn=True)
    psi4.oeprop(wfn, "MULLIKEN_CHARGES")
    expected = np.array(wfn.variable("MULLIKEN CHARGES"), copy=True)
    analysis = calc.analyze(geometry)
    np.testing.assert_allclose(analysis.charges("mulliken"), expected, rtol=0, atol=1e-7)
    assert analysis.populations().sum() == pytest.approx(10 if geometry == WATER else 9)
    assert analysis.charges().sum() == pytest.approx(0, abs=1e-9)
    assert analysis.spin_populations().sum() == pytest.approx(cfg.multiplicity - 1, abs=1e-9)


@pytest.mark.parametrize("reference, geometry", [("rhf", WATER), ("uhf", OH)])
def test_population_from_cavity_orbitals(reference, geometry):
    calc = calculator(reference, coupling=0.05)
    run = calc._run_scf
    results = {}

    def capture(geom):
        energy, scf_results = run(geom)
        results.update(scf_results)
        return energy, scf_results

    with patch.object(calc, "_run_scf", side_effect=capture) as scf:
        analysis = calc.analyze(geometry)
        populations = analysis.populations()
        spins = analysis.spin_populations()
        charges = analysis.charges()
        scf.assert_called_once_with(geometry)

    # Reconstruct each spin population independently from occupied orbitals.
    basis = results["wfn"].basisset()
    overlap = results["mints"].ao_overlap().np
    centers = np.array([basis.function_to_center(i) for i in range(basis.nbf())])

    def from_orbitals(c):
        gross = np.diag(c @ c.T @ overlap)
        return np.array([gross[centers == a].sum() for a in range(results["natom"])])

    alpha = from_orbitals(results["Co" if reference == "rhf" else "Coa"])
    beta = from_orbitals(results["Co" if reference == "rhf" else "Cob"])
    np.testing.assert_allclose(populations, alpha + beta, atol=1e-9, rtol=0)
    np.testing.assert_allclose(spins, alpha - beta, atol=1e-9, rtol=0)
    free = calculator(reference).analyze(geometry)
    assert np.max(abs(charges - free.charges())) > 1e-6
    np.testing.assert_array_equal(analysis.charges(), charges)
    assert analysis.lambda_vector == (0, 0, 0.05)


def test_charged_doublet_and_exercises():
    analysis = calculator("uhf", charge=1).analyze(H2_PLUS)
    assert analysis.symbols == ("H", "H")
    np.testing.assert_allclose(analysis.charges(), [0.5, 0.5], atol=1e-8)
    np.testing.assert_allclose(analysis.spin_populations(), [0.5, 0.5], atol=1e-8)
    with pytest.raises(NotImplementedError, match="Löwdin"):
        analysis.charges("lowdin")
    with pytest.raises(NotImplementedError, match="Mayer"):
        analysis.bond_orders("mayer")
    with pytest.raises(ValueError, match="Unknown"):
        analysis.charges("typo")
