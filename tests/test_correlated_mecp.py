"""LiH crossing from QED-CI 864dc59, examples/canonical/lih_polaritonic_mecp.py."""

import importlib.util
import os

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.dynamics.mecp import casscf_mecp
from maria.utils import HARTREE_TO_EV


ANGLE = np.deg2rad(85)
LIH = f"""0 1
Li 0 0 0
H {1.88*np.sin(ANGLE)} 0 {1.88*np.cos(ANGLE)}
units angstrom
symmetry c1
no_reorient
no_com
"""


@pytest.mark.parametrize("options", [
    dict(states=(1, 1)), dict(states=(1, 3)), dict(states=(0, 1), max_steps=0),
])
def test_invalid_search(options):
    with pytest.raises(ValueError):
        casscf_mecp(None, LIH, nroots=3, **options)


def test_frame_required():
    with pytest.raises(ValueError, match="no_com"):
        casscf_mecp(None, LIH.replace("no_com", ""), states=(0, 1), nroots=2)


@pytest.mark.skipif(importlib.util.find_spec("maria_qed_native") is None
                    and os.getenv("MARIA_REQUIRE_NATIVE") != "1",
                    reason="optional native kernels absent")
def test_lih_crossing_and_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean()
    psi4.core.clean_options()
    config = CQEDConfig(
        reference="rhf", lambda_vector=(0., 0., .05), omega=3.086/HARTREE_TO_EV,
        psi4_options=dict(basis="6-311g", scf_type="pk", df_scf_guess=False,
                          e_convergence=1e-10, d_convergence=1e-10),
        dispersion_policy="none", density_fitting=False, quiet=True,
    )
    calc = CQEDCalculator(config=config)
    calls = []
    solve = calc.casscf

    def checked_solve(geometry, **options):
        if calls:
            np.testing.assert_array_equal(options["orbital_guess"], calls[-1])
        job = solve(geometry, **options)
        calls.append(job.orbitals)
        return job

    monkeypatch.setattr(calc, "casscf", checked_solve)
    options = dict(states=(1, 2), active_electrons=4, active_orbitals=9, nroots=3,
                   spin="singlet", state_weights=(1, 1, 1), n_photon=1, energy_tol=1e-11)
    capped = casscf_mecp(calc, LIH, max_steps=2, **options)
    assert not capped.converged and len(capped.history) == len(calls) == 2
    last = capped.history[-1]
    np.testing.assert_allclose(last.coords_bohr, capped.job.reference.wfn.molecule().geometry().np,
                               atol=1e-10, rtol=0)
    result = casscf_mecp(calc, capped.geometry, orbital_guess=capped.job.orbitals, **options)
    assert len(calls) == 2 + len(result.history)
    np.testing.assert_allclose(result.history[0].coords_bohr, last.coords_bohr, atol=1e-10)
    assert result.converged
    point = result.history[-1]
    assert abs(point.gap) < 1e-6 and point.seam_norm < 5e-4
    assert set(result.job.response_diagnostics) == {
        (1, 1, "gradient", False), (2, 2, "gradient", False), (1, 2, "scaled_etf", False),
    }
    bond = point.coords_bohr[1] - point.coords_bohr[0]
    length = np.linalg.norm(bond)
    assert length * psi4.constants.bohr2angstroms == pytest.approx(1.857, abs=0.001)
    assert np.degrees(np.arccos(bond[2]/length)) == pytest.approx(90, abs=0.01)
