import numpy as np
import psi4
import pytest

import maria
from maria import CQEDCalculator, CQEDConfig

# test spin counts on rhf model
def test_water_spin_counts():
    # Keep the water bisector along z in all three calculations.
    water = """
    0 1
    O  0.0   0.000  0.000
    H  0.0  -0.757  0.586
    H  0.0   0.757  0.586
    units angstrom
    symmetry c1
    no_com
    no_reorient
    """

    psi4_options = {
        "basis": "cc-pVDZ",
        "scf_type": "pk",
        "e_convergence": 1e-10,
        "d_convergence": 1e-9,
    }

    # Maria should recover the same charges when the coupling is zero.
    config = CQEDConfig(
        lambda_vector=(0.0, 0.0, 0.0),
        omega=0.1,
        psi4_options=psi4_options,
        reference="rhf",
        functional=None,
        charge=0,
        multiplicity=1,
        dispersion_policy="none",
        quiet=True,
    )

    calc = CQEDCalculator(config=config)
    water_analysis = calc.analyze(water)

    Na_water, Nb_water, M_water = water_analysis.count_spins()

    assert np.isclose(Na_water, Nb_water)
    assert np.isclose(Na_water, 5)
    assert np.isclose(M_water, 0)

# test spin counts on uhf model
def test_OH_spin_counts():
    OH = """
    0 2
    O
    H 1 0.9693
    units angstrom
    symmetry c1
    """

    psi4_options = {
        "basis": "6-311++G**",
        "scf_type": "pk",
        "e_convergence": 1e-10,
        "d_convergence": 1e-8,
    }


    # ---------------------------------------------------------
    # Build CQED configuration
    # ---------------------------------------------------------

    config = CQEDConfig(
        lambda_vector=np.array([0.05, 0.0, 0.0]),
        omega=0.0,
        psi4_options=psi4_options,
        reference="uhf",
        functional=None,
        density_fitting=False,
        charge=0,
        multiplicity=2,
        dispersion_policy="none",
        debug=False,
        quiet=True,  # SILENT: suppress all stdout (CQED-SCF + Psi4 engine output)
    )

    calc = CQEDCalculator(config=config)
    OH_analysis = calc.analyze(OH)

    Na_OH, Nb_OH, M_OH = OH_analysis.count_spins()

    assert np.isclose(Na_OH, 5)
    assert np.isclose(Nb_OH, 4)
    assert np.isclose(M_OH, 1)


