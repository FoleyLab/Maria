"""Compare restricted frequencies with Psi4 and independent energy curvatures."""

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.utils import AMU_TO_AU

OPTIONS = {"basis": "cc-pVDZ", "scf_type": "pk", "e_convergence": 1e-10,
           "d_convergence": 1e-9}
FRAME = "\nunits bohr\nno_com\nno_reorient\nsymmetry c1"
LIH = "0 1\nLi 0 0 -0.5\nH 0 0 0.5" + FRAME.replace("bohr", "angstrom")


def calculator(reference="rhf", coupling=0., basis="sto-3g"):
    config = CQEDConfig(
        lambda_vector=(0., 0., coupling), omega=0.1, reference=reference,
        functional="PBE0" if reference == "rks" else None,
        psi4_options=dict(OPTIONS, basis=basis), dispersion_policy="none", quiet=True,
    )
    return CQEDCalculator(config=config)


def test_lih_notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean_options()
    psi4.set_options(OPTIONS)
    mol = psi4.geometry(LIH)
    _, opt = psi4.optimize("scf", molecule=mol, return_wfn=True)
    energy, ref = psi4.frequency("scf", molecule=mol, ref_gradient=opt.gradient(),
                                 return_wfn=True)
    xyz = mol.geometry().np.copy()
    calc = calculator(basis="cc-pVDZ")
    e, result = calc.frequency(mol, return_wfn=True)
    assert e == pytest.approx(energy, abs=1e-8)
    assert calc.geometry is None
    np.testing.assert_array_equal(mol.geometry().np, xyz)
    np.testing.assert_allclose(result.hessian(), np.asarray(ref.hessian()), atol=3e-6)
    masses = np.repeat([mol.mass(i) for i in range(2)], 3) * AMU_TO_AU
    np.testing.assert_allclose(result.mass_matrix(), np.diag(masses))
    hmw = np.asarray(ref.hessian()) / np.sqrt(np.outer(masses, masses))
    np.testing.assert_allclose(result.mass_weighted_hessian(), hmw, atol=2e-9)
    assert result.vibrational_indices.tolist() == [5]
    a, b = result.frequency_analysis, ref.frequency_analysis
    np.testing.assert_allclose(result.frequencies_cm1(), b["omega"].data, atol=0.05)
    _, five = calc.frequency(mol, return_wfn=True, stencil=5)
    np.testing.assert_allclose(five.frequencies_cm1(), b["omega"].data, atol=0.002)
    assert a["mu"].data[5] == pytest.approx(b["mu"].data[5] * AMU_TO_AU, rel=1e-7)
    for key in ("q", "x"):
        mode = a[key].data[:, 5]
        np.testing.assert_allclose(mode, b[key].data[:, 5], atol=1e-7)
        direction = mode / np.sqrt(masses)
        np.testing.assert_allclose(direction, b[key].data[:, 5] / np.sqrt(masses), atol=1e-9)
        nu = np.sqrt(mode @ result.mass_weighted_hessian() @ mode) * psi4.constants.hartree2wavenumbers
        expected = b[key].data[:, 5]
        assert nu == pytest.approx(np.sqrt(expected @ hmw @ expected) * psi4.constants.hartree2wavenumbers, abs=.05)
        if key == "q":
            assert nu == pytest.approx(result.frequencies_cm1()[5], abs=.001)
        else:
            assert abs(nu - result.frequencies_cm1()[5]) > 25
    np.testing.assert_allclose(result.mode_displacement(5).ravel(),
                               b["w"].data[:, 5] / np.sqrt(AMU_TO_AU), atol=1e-9)


def hydrogen(z):
    return f"0 1\nH 0 0 0\nH 0 0 {z}" + FRAME


def test_pbe0(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean_options()
    psi4.set_options(dict(OPTIONS, basis="sto-3g"))
    geom = hydrogen(1.4)
    _, ref = psi4.frequency("pbe0", molecule=psi4.geometry(geom), return_wfn=True,
                             project_rot=True, dertype=1)
    _, result = calculator("rks").frequency(geom, return_wfn=True, project_rot=True)
    np.testing.assert_allclose(result.frequencies_cm1(), ref.frequency_analysis["omega"].data,
                               atol=0.5)


@pytest.mark.parametrize("reference", ["rhf", "rks"])
def test_cavity_curvature(reference):
    calc = calculator(reference, .05)
    z, h = 1.4, .005
    energy, result = calc.frequency(hydrogen(z), return_wfn=True)
    assert not result.project_rot and result.project_trans
    assert len(result.vibrational_indices) == 3
    assert result.reference.asymmetry < 2e-5
    H = result.hessian()
    np.testing.assert_allclose(H[:, :3] + H[:, 3:], 0, atol=2e-5)
    curvature = (calc.energy(hydrogen(z+h)) + calc.energy(hydrogen(z-h)) - 2*energy) / h**2
    assert H[5, 5] == pytest.approx(curvature, abs=5e-5)
    fine = calc.hessian(hydrogen(z), step=h/2)
    np.testing.assert_allclose(fine, H, atol=3e-5)
    _, constrained = calc.frequency(hydrogen(z), return_wfn=True, project_rot=True)
    assert len(constrained.vibrational_indices) == 1
    np.testing.assert_allclose(constrained.hessian(), H, atol=1e-8)


def test_water():
    geom = "0 1\nO 0 0 0\nH 0 1.43 1.1\nH 0 -1.43 1.1" + FRAME
    _, result = calculator().frequency(geom, return_wfn=True, project_rot=True)
    assert len(result.vibrational_indices) == 3
    for k in result.vibrational_indices:
        w = result.mode_displacement(k).ravel()
        assert w @ result.mass_matrix() @ w == pytest.approx(1)
        assert w @ result.hessian() @ w == pytest.approx(result.frequencies()[k]**2)
        np.testing.assert_allclose(result.displaced_geometry(k, 2),
                                   result.reference.coords + 2*w.reshape(-1, 3))
