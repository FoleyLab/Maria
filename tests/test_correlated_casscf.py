"""Orbital optimization regressions against QED-CI 864dc59 and Molpro."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import psi4
import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.correlated import QEDCASSCFResults
from maria.correlated._ci_backend import Space
from maria.correlated._orbitals import Operators, Rotations, trust_step

CASES = json.loads((Path(__file__).resolve().parents[1] /
                    "benchmarks/correlated/reference.json").read_text())["cases"]
LIH = CASES["lih_sa"]["input_geometry"]
CAS = dict(active_electrons=2, active_orbitals=2)
native = pytest.mark.skipif(
    importlib.util.find_spec("maria_qed_native") is None and os.getenv("MARIA_REQUIRE_NATIVE") != "1",
    reason="optional native kernels absent",
)


def calculator(**kw):
    config = CQEDConfig(lambda_vector=(0., 0., .05), omega=.12, reference="rhf",
                        psi4_options=CASES["lih_sa"]["effective"]["psi4_options"],
                        dispersion_policy="none", quiet=True)
    return CQEDCalculator(config=config.copy_with(**kw))


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    psi4.core.clean()
    psi4.core.clean_options()


@native
@pytest.mark.parametrize("name", ["lih_casscf", "lih_sa", "lih_unequal"])
def test_upstream(name, monkeypatch):
    case = CASES[name]
    weights = case["effective"]["state_weights"]
    calls = []
    energy = psi4.energy

    def count(*args, **kwargs):
        calls.append(1)
        return energy(*args, **kwargs)

    monkeypatch.setattr(psi4, "energy", count)
    r = calculator().casscf(LIH, **CAS, nroots=2,
                            state_weights=None if name == "lih_sa" else np.multiply(weights, 4))
    assert len(calls) == 1
    assert isinstance(r, QEDCASSCFResults) and r.converged
    np.testing.assert_allclose(r.state_weights, weights)
    expected = case["energies"]
    np.testing.assert_allclose(r.initial_energies, expected["initial_ci"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(r.energies, expected["final"], atol=1e-8, rtol=0)
    assert r.state_average_energy == pytest.approx(expected["state_average"], abs=1e-9)
    assert r.gradient_norm <= r.gradient_tol and max(r.residual_norms) <= 1e-9
    assert abs(r.history[-1].energy_change) <= r.energy_tol
    assert not r.orbitals.flags.writeable
    np.testing.assert_allclose(r.reference.coefficients, r.reference.wfn.Ca(), atol=1e-10)
    c = r.orbitals[:, :3]
    mu = np.einsum("xpq,pq->x", c.T @ r.reference.dipoles @ c, r.one_rdm())
    np.testing.assert_allclose(r.dipoles[0, 0], mu + r.reference.nuclear_dipole, atol=1e-10)
    np.testing.assert_allclose(r.photon_weights.sum(axis=1), 1., atol=1e-12)
    if name == "lih_sa":
        # Align active subspaces, allowing internal rotations and sign changes.
        stored = case["arrays"]
        s = np.asarray(r.reference.wfn.S())
        overlap = r.orbitals.T @ s @ np.array(stored["opt_C"])
        u = overlap[1:3, 1:3]
        np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-8)
        assert abs(overlap[0, 0]) == pytest.approx(1., abs=1e-9)
        for key, density in (("D_tu_avg", r.average_one_rdm()),
                             ("Dpe_tu_avg", r.average_photon_electron_rdm())):
            aligned = u.T @ density[1:, 1:] @ u
            np.testing.assert_allclose(aligned.ravel(), stored[key], atol=2e-6, rtol=0)
        two = r.average_two_rdm()[1:, 1:, 1:, 1:]
        # helper_PFCI.py at 864dc59 symmetrizes t,u for orbital contractions.
        two = (two + two.swapaxes(0, 1)) / 2
        aligned = np.einsum("ijkl,ia,jb,kc,ld->abcd", two, u, u, u, u)
        np.testing.assert_allclose(aligned.ravel(), stored["D_tuvw_avg"], atol=2e-6, rtol=0)


@native
def test_restart_and_cap(tmp_path):
    calc = calculator()
    path = tmp_path / "start.out"
    capped = calc.casscf(LIH, **CAS, max_macroiterations=1, orbital_output_file=path)
    assert not capped.converged and capped.iterations == 1 and not path.exists()
    with pytest.raises(RuntimeError, match="did not converge"):
        _ = capped.energy
    capped.save_orbitals(path)
    r = calc.casscf(LIH, **CAS, orbital_guess=path, orbital_output_file=path)
    assert r.energy == pytest.approx(CASES["lih_casscf"]["energies"]["final"][0], abs=1e-9)
    again = calc.casscf(LIH, **CAS, orbital_guess=path)
    assert again.iterations == 0
    assert again.energy == pytest.approx(r.energy, abs=1e-10)
    geom = LIH.replace("1.4", "1.45")
    moved = calc.casscf(geom, **CAS, orbital_guess=r.orbitals)
    assert moved.energy == pytest.approx(calc.casscf(geom, **CAS).energy, abs=1e-9)
    np.testing.assert_allclose(moved.orbitals.T @ np.asarray(moved.reference.wfn.S()) @ moved.orbitals,
                               np.eye(6), atol=1e-10)
    with pytest.raises(ValueError, match="orbital_guess"):
        calc.casscf(LIH, **CAS, orbital_guess=np.zeros((6, 6)))


@native
def test_limits_and_symmetry():
    calc = calculator(omega=0.)
    dse = calc.casscf(LIH, **CAS, n_photon=0)
    assert dse.energy < calc.casci(LIH, **CAS, n_photon=0).energy
    zero = calculator(omega=0., lambda_vector=(0., 0., 0.))
    electronic = zero.casscf(LIH, **CAS, n_photon=0)
    assert abs(dse.energy - electronic.energy) > 1e-5
    full = zero.casscf(LIH, active_electrons=4, active_orbitals=6, n_photon=0)
    assert full.iterations == 0
    assert full.energy == pytest.approx(zero.fci(LIH, n_photon=0).energy, abs=1e-9)
    number = calculator().casscf(LIH, **CAS, photon_basis="number", spin="singlet")
    assert number.converged and abs(number.spin_squared[0]) < 1e-9
    constrained = calculator().casscf(LIH, **CAS, orbital_symmetry=[0, 1, 1, 1, 1, 1])
    assert constrained.converged
    np.testing.assert_array_equal(constrained.orbitals[:, 0], constrained.reference.coefficients[:, 0])


@pytest.mark.parametrize("options", [
    dict(state_weights=w) for w in [(1,), (-1, 2), (0, 0), (np.nan, 1), (np.inf, 1)]
] + [dict(solver="dense"), dict(gradient_tol=0), dict(max_macroiterations=-1)])
def test_invalid(options):
    with pytest.raises(ValueError):
        calculator().casscf(LIH, **CAS, nroots=2, **options)


def test_trust_hard_case():
    step = trust_step(np.array([0., 1.]), np.diag([-2., 1.]), .5)
    assert np.linalg.norm(step) == pytest.approx(.5)
    assert step[1] == pytest.approx(-1/3)


@native
def test_orbital_derivatives():
    r = calculator().casci(LIH, **CAS, nroots=2)
    ops = Operators.build(r.reference, r.orbitals)
    rot = Rotations(6, Space(1, 2, 1, 1), None)
    densities = tuple(.75*fn(0) + .25*fn(1) for fn in
                      (r.one_rdm, r.two_rdm, r.photon_electron_rdm))
    g, h = rot.derivatives(ops, densities, r.reference.omega)
    one, two, mixed = densities

    def energy(x):
        o = ops.rotate(rot.matrix(x))
        return (np.sum(o.h[:3, :3]*one) + .5*np.sum(o.eri[:3, :3, :3, :3]*two)
                - np.sqrt(r.reference.omega/2)*np.sum(o.d[:3, :3]*mixed))

    rng = np.random.default_rng(45)
    for t in rng.normal(size=(4, len(g))):
        t /= np.linalg.norm(t)
        dx = 2e-4
        plus, minus = energy(dx*t), energy(-dx*t)
        assert (plus-minus)/(2*dx) == pytest.approx(g @ t, abs=1e-7)
        assert (plus+minus-2*energy(0*t))/dx**2 == pytest.approx(t @ h @ t, abs=1e-6)


@native
@pytest.mark.parametrize("weights,gradients", [
    ((1, 1, 1), (.022767820, -.059330994, -.029950544)),
    ((5, 2, 1), (.025374288, -.063053678, -.030352415)),
])
def test_molpro_water(weights, gradients):
    # H2 z component, upstream tests/molpro_unequal_weight_reference.py h2o_c1.
    # Compare each root and the optimized average in Eh/Bohr.
    calc = calculator(omega=0., lambda_vector=(0., 0., 0.),
                      psi4_options={"basis": "6-31g", "scf_type": "pk",
                                    "e_convergence": 1e-10, "d_convergence": 1e-10})

    def energy(dz):
        geom = f"""0 1
O 0 0 -0.068516219320
H 0 -0.790689573744 0.543701060715
H 0.134217 0.831145 {0.601233 + dz * psi4.constants.bohr2angstroms}
units angstrom
symmetry c1
no_reorient
no_com
"""
        r = calc.casscf(geom, active_electrons=6, active_orbitals=5, spin="singlet",
                        nroots=3, n_photon=0, state_weights=weights)
        return r

    job = energy(0.)
    np.testing.assert_allclose([job.gradient(i)[2, 2] for i in range(3)],
                               gradients, atol=1e-6, rtol=0)
    # Molpro SA-MC NACME for h2o_c1, roots 1 and 2. One phase per pair.
    expected = np.array([
        [-.172831297, -1.983690921, -.155187130],
        [.012743422, 1.011258439, -.658307736],
        [.169506250, 1.088813223, .815540450],
    ] if weights[0] == 1 else [
        [-.192342067, -2.095452437, -.259561664],
        [.015166779, 1.002265688, -.627632671],
        [.183151357, 1.168160949, .887617920],
    ])
    nac = job.derivative_coupling(1, 2)
    np.testing.assert_allclose(nac * np.sign(np.sum(nac*expected)), expected, atol=2e-6, rtol=0)

    for step in (2e-4, 1e-4):
        fd = (energy(step).energies - energy(-step).energies) / (2*step)
        np.testing.assert_allclose(fd, gradients, atol=1e-6, rtol=0)
        assert np.average(fd, weights=weights) == pytest.approx(
            np.average(gradients, weights=weights), abs=1e-6)


@native
@pytest.mark.parametrize("weights,g0,g1,full,etf", [
    # QED-CI 864dc59, capture.py LiH settings, QED_PHOTON_FRAME=1.
    ((1, 1), .03363889544, .03376018038, (-.00236442334, .00034415330), -.00115357113),
    ((3, 1), .03363895357, .03376008918, (-.00235318788, .00033440002), -.00114334991),
    ((1, 0), .03363898048, .03375997087, (.00234212450, -.00032481290), .00113329700),
])
def test_lih_derivatives(weights, g0, g1, full, etf, monkeypatch):
    job = calculator().casscf(LIH, **CAS, nroots=2, state_weights=weights)
    monkeypatch.setattr(psi4, "energy", lambda *a, **kw: pytest.fail("repeated SCF"))
    for i, value in enumerate((g0, g1)):
        np.testing.assert_allclose(job.gradient(i), [[0, 0, value], [0, 0, -value]], atol=1e-7)
    nac = job.derivative_coupling(0, 1)
    phase = np.sign(nac[0, 2]*full[0])
    np.testing.assert_allclose(phase*nac[:, 2], full, atol=1e-7)
    np.testing.assert_allclose(job.derivative_coupling(1, 0), -nac, atol=1e-9)
    gap = np.diff(job.energies)[0]
    np.testing.assert_allclose(job.derivative_coupling(0, 1, form="scaled"), gap*nac, atol=1e-12)
    d = job.derivative_coupling(0, 1, form="etf")
    np.testing.assert_allclose(phase*d[:, 2], [etf, -etf], atol=1e-7)
    np.testing.assert_allclose(d.sum(axis=0), 0., atol=1e-9)
    if weights == (1, 1):
        frozen = CASES["lih_sa"]["properties"]
        fixed = job.derivative_coupling(0, 1, photon_frame=False)
        np.testing.assert_allclose(phase*fixed, frozen["nac_0_1_full"]["value"], atol=1e-7)
    for record in job.response_diagnostics.values():
        assert max(record["residual"], record["hf_residual"]) <= record["tolerance"]


def _overlap(left, right):
    """Independent determinant overlaps in native alpha/beta string order."""
    from itertools import combinations

    a, b = left.reference, right.reference
    mints = psi4.core.MintsHelper(a.wfn.basisset())
    s = np.asarray(mints.ao_overlap(a.wfn.basisset(), b.wfn.basisset()))
    mo = left.orbitals.T @ s @ right.orbitals
    pairs = left.active_electrons // 2
    core = list(range(a.ndocc-pairs))
    active = range(len(core), len(core)+left.active_orbitals)
    strings = [core + list(occ) for occ in combinations(active, pairs)]
    det = np.array([[np.linalg.det(mo[np.ix_(i, j)]) for j in strings] for i in strings])
    photon = np.eye(left.n_photon+1)
    if a.photon_basis == "coherent" and left.n_photon:
        from scipy.linalg import expm

        delta = b.displacement - a.displacement + np.dot(
            a.lambda_vector, b.nuclear_dipole - a.nuclear_dipole)
        up = np.diag(np.sqrt(np.arange(1, 8)), -1)
        photon = expm((up-up.T)*delta/np.sqrt(2*a.omega))[:len(photon), :len(photon)]
    overlap = left.ci_vectors @ np.kron(photon, np.kron(det, det)) @ right.ci_vectors.T
    np.testing.assert_allclose(left.ci.state_overlaps(right.ci), overlap, atol=1e-12, rtol=0)
    np.testing.assert_allclose(right.ci.state_overlaps(left.ci), overlap.T, atol=1e-12, rtol=0)
    fixed = left.ci_vectors @ np.kron(np.eye(len(photon)), np.kron(det, det)) @ right.ci_vectors.T
    np.testing.assert_allclose(left.ci.state_overlaps(right.ci, photon_frame=False),
                               fixed, atol=1e-12, rtol=0)
    assert np.min(abs(overlap.diagonal())) > .999
    return overlap * np.sign(overlap.diagonal())


@native
@pytest.mark.parametrize("basis,cutoff", [("coherent", 1), ("number", 1), ("coherent", 2)])
def test_cartesian_derivatives(basis, cutoff):
    calc = calculator(lambda_vector=(.018, .013, .05))

    def point(dz):
        geom = LIH.replace("1.4", str(1.4 + dz * psi4.constants.bohr2angstroms))
        return calc.casscf(geom, **CAS, nroots=2, photon_basis=basis, n_photon=cutoff,
                           gradient_tol=1e-9, tol=1e-11)

    job = point(0)
    grad = [job.gradient(k)[1, 2] for k in range(2)]
    nac = job.derivative_coupling(0, 1)[1, 2]
    for step in (.001, .0005):
        plus, minus = point(step), point(-step)
        fd = (plus.energies-minus.energies)/(2*step)
        np.testing.assert_allclose(grad, fd, atol=1e-7, rtol=0)
        overlap = (_overlap(job, plus)-_overlap(job, minus))/(2*step)
        assert nac == pytest.approx(overlap[0, 1], abs=1e-6)


@native
def test_paper_derivative_controls():
    from maria.correlated._derivatives import evaluate

    job = calculator().casscf(LIH, **CAS, nroots=2, ci_guess_seed=12345)
    assert job.ci.ci_guess_seed == 12345
    full = job.derivative_coupling(0, 1, form="scaled", photon_frame=True)
    for control in ("omit_hf_response", "omit_photon_nuclei"):
        partial, record = evaluate(job, 0, 1, True, True, 1e-9, 500, **{control:True})
        assert record["converged"] and np.linalg.norm(full - partial) > 1e-7
    np.testing.assert_allclose(job.derivative_coupling(0, 1, form="scaled"), full, atol=1e-12)


@native
def test_derivative_limits():
    calc = calculator(omega=0., lambda_vector=(.018, .013, .05))
    a = calc.casscf(LIH, **CAS, n_photon=0)
    b = calc.casscf(LIH.replace("1.4", "1.401"), **CAS, n_photon=0)
    with pytest.raises(ValueError, match="zero-frequency"):
        a.ci.state_overlaps(b.ci)
    assert abs(a.ci.state_overlaps(b.ci, photon_frame=False)[0, 0]) > .999
    np.testing.assert_allclose(a.one_rdm(photon=0), a.one_rdm(), atol=1e-12)
    energy, grad = calc.casscf_energy_and_gradient(LIH, **CAS, n_photon=0)
    assert np.isfinite(energy)
    assert grad[1, 2] == pytest.approx(-.03333613, abs=1e-7)
    job = calculator().casscf(LIH, **CAS, nroots=2)
    with pytest.raises(RuntimeError, match="response failed"):
        job.gradient(response_max_iterations=1)
    assert not job.response_diagnostics[0, 0, "gradient", False]["converged"]
    with pytest.raises(ValueError, match="distinct"):
        job.derivative_coupling(0, 0)
    with pytest.raises(IndexError):
        job.gradient(2)
    with pytest.raises(RuntimeError, match="did not converge"):
        calculator().casscf(LIH, **CAS, max_macroiterations=1).gradient()
    with pytest.raises(NotImplementedError, match="PK"):
        calculator(density_fitting=True).casscf(LIH, **CAS).gradient()
    # Identical uncoupled photon replicas at omega=0. The numerator is regular.
    replica = calculator(omega=0., lambda_vector=(0., 0., 0.)).casscf(LIH, **CAS, nroots=2)
    with pytest.raises(ValueError, match="Vanishing"):
        replica.derivative_coupling(0, 1)
    for form in ("scaled", "scaled_etf"):
        np.testing.assert_allclose(replica.derivative_coupling(0, 1, form=form), 0., atol=1e-8)


@native
def test_translated_coherent_derivatives():
    shifted = LIH.replace("Li 0 0 0", "Li 0 0 1").replace("H 0 0 1.4", "H 0 0 2.4")
    calc = calculator()
    a, b = [calc.casscf(geom, **CAS, nroots=2) for geom in (LIH, shifted)]
    assert abs(a.reference.displacement - b.reference.displacement) > .3
    for state in range(2):
        np.testing.assert_allclose(a.gradient(state), b.gradient(state), atol=1e-7)
    d, shifted_d = [job.derivative_coupling(0, 1) for job in (a, b)]
    np.testing.assert_allclose(d, shifted_d * np.sign(np.sum(d*shifted_d)), atol=1e-7)


@native
def test_near_resonance():
    # A photon replica meets the first singlet excitation. Check the curvature
    # of the squared splitting without assigning either displaced polariton.
    space = dict(active_electrons=4, active_orbitals=6, spin="singlet", tol=1e-11)
    bare = calculator(omega=0., lambda_vector=(0., 0., 0.)).casscf(
        LIH, n_photon=0, nroots=2, **space)
    calc = calculator(omega=np.diff(bare.energies)[0], lambda_vector=(0., 0., 1e-5))

    def point(delta):
        geom = LIH.replace("1.4", str(1.4 + delta*psi4.constants.bohr2angstroms))
        return calc.casscf(geom, nroots=3, **space)

    def splitting(job):
        return job.energies[2] - job.energies[1]

    job = point(0.)
    assert 0 < splitting(job) < 1e-5
    g = (job.gradient(1)-job.gradient(2))[1, 2]
    h = job.derivative_coupling(1, 2, form="scaled_etf")[1, 2]
    for dx in (1e-4, 5e-5):
        second = (splitting(point(dx))**2 + splitting(point(-dx))**2 - 2*splitting(job)**2)
        assert second/(2*dx**2) == pytest.approx(g*g + 4*h*h, abs=1e-8)


@native
def test_water_cavity_response():
    # QED-CI numerical_gradient_check.py h2o_cav, unequal weights.
    calc = calculator(omega=.1212727168509417, lambda_vector=(.05, 0., 0.),
                      psi4_options=dict(basis="6-31g", scf_type="pk",
                                        e_convergence=1e-11, d_convergence=1e-11))

    def point(dx):
        geom = f"""0 1
O {dx} 0 -0.068516219320
H 0 -0.790689573744 0.543701060715
H 0.134217 0.831145 0.601233
units angstrom
symmetry c1
no_reorient
no_com
"""
        return calc.casscf(geom, active_electrons=6, active_orbitals=5, spin="singlet",
                           nroots=3, state_weights=(5, 2, 1), gradient_tol=1e-9, tol=1e-11)

    job = point(0.)
    gradients = np.array([job.gradient(i) for i in range(3)])
    np.testing.assert_allclose(gradients.sum(axis=1), 0., atol=1e-8)
    dx = 1e-4
    plus, minus = point(dx), point(-dx)
    factor = psi4.constants.bohr2angstroms/(2*dx)
    np.testing.assert_allclose(gradients[:, 0, 0], (plus.energies-minus.energies)*factor,
                               atol=5e-6, rtol=0)
    fd = (_overlap(job, plus)-_overlap(job, minus))*factor
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert job.derivative_coupling(i, j)[0, 0] == pytest.approx(fd[i, j], abs=5e-6)
