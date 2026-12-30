"""Analytic conical intersection with a displaced minimum along its seam."""

import numpy as np
import pytest

from maria.dynamics.mecp import MECPOptimizer


def pair(vector):
    return np.array([-np.asarray(vector), vector])


def model(coords):
    # E± = 0.06 (z - 2)^2 ± sqrt(4x² + y²)/2 in relative coordinates.
    x, y, z = coords[1] - coords[0]
    gap = np.hypot(2*x, y)
    mean = 0.06 * (z - 2)**2
    slope = pair([0, 0, 0.12 * (z - 2)])
    if gap < 1e-12:
        diff, h = pair([2, 0, 0]), np.zeros((2, 3))
    else:
        diff = pair([4*x, y, 0]) / gap
        h = pair([-y, x, 0]) / gap
    return mean-gap/2, mean+gap/2, slope-diff/2, slope+diff/2, h


@pytest.mark.parametrize("phase", [1, -1])
def test_cone_and_seam(phase):
    start = np.array([[0., 0., 0.], [0.1, 0.2, 2.4]])
    opt = MECPOptimizer(start, [7, 1], rot_axes=[], trust=0.5, seam_tol=1e-9)
    for iteration in range(10):
        coords = opt.coords_bohr
        a, b, left, right, h = model(coords)
        record = opt.step(a, b, left, right, phase*h)
        np.testing.assert_array_equal(record.coords_bohr, coords)
        np.testing.assert_allclose([7, 1] @ coords, [7, 1] @ start, atol=1e-12)
        if iteration == 1:
            assert abs(record.gap) < 1e-12 and record.continued
            assert not record.converged  # gap alone is insufficient
        if record.converged:
            break
    assert record.converged
    np.testing.assert_array_equal(opt.coords_bohr, coords)
    np.testing.assert_allclose(coords[1]-coords[0], [0, 0, 2], atol=1e-8)


def test_rotation_axis_trust_and_restart():
    start = np.array([[0., 0., 0.], [2., 0., 0.2]])
    opt = MECPOptimizer(start, [7, 1], rot_axes=[[0, 0, 1]])
    x, z = pair([1, 0, 0]), pair([0, 0, 1])
    for _ in range(2):
        old = opt.coords_bohr
        result = opt.step(0, 1, -x/2, x/2, z)
        assert result.seam_norm == pytest.approx(0)
        assert not result.converged
        step = opt.coords_bohr - old
        assert np.linalg.norm(np.sqrt([[7], [1]]) * step) == pytest.approx(result.trust)
    assert result.trust == pytest.approx(0.05)
    restarted = MECPOptimizer(opt.coords_bohr, [7, 1], rot_axes=[[0, 0, 1]])
    assert restarted.step(0, 0, -x/2, x/2, z).converged


def test_bad_inputs_do_not_move():
    start = pair([1., 0., 0.])
    opt = MECPOptimizer(start, [7, 1], rot_axes=[])
    for args in [(0, np.nan, -start, start, start),
                 (0, 0, start, start, start),
                 (0, 0, -start, start, start)]:
        with pytest.raises(ValueError):
            opt.step(*args)
        np.testing.assert_array_equal(opt.coords_bohr, start)


def test_removed_rotation_cannot_define_branching_plane():
    x, y = pair([1., 0., 0.]), pair([0., 1., 0.])
    opt = MECPOptimizer(x, [7, 1], rot_axes=[[0, 0, 1]])
    with pytest.raises(ValueError, match="second independent"):
        opt.step(0, 0, -x, x, y)
