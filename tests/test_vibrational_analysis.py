from dataclasses import is_dataclass
from inspect import signature

import numpy as np
import pytest

from maria.vibrations import SincDVRResults, sinc_dvr
from maria.vibrations.analysis import analyze
from maria.vibrations.hessian import HessianData


def test_sinc_dvr_api():
    assert is_dataclass(SincDVRResults)
    api = signature(sinc_dvr)
    args = api.bind(None, 0, lambda xyz: 0.0)
    args.apply_defaults()
    assert args.kwargs == {
        "sample_points": 11,
        "sample_half_width_sigma": 4.0,
        "fit_degree": None,
        "dvr_points": None,
        "dvr_half_width_sigma": None,
        "allow_extrapolation": False,
    }
    with pytest.raises(TypeError):
        api.bind(*args.args, 17)


@pytest.mark.parametrize("trans,rot,rank", [
    (False, False, 0), (True, False, 3), (False, True, 2), (True, True, 5)
])
def test_projected_degeneracies(trans, rot, rank):
    xyz = np.array([[0., 0., 0.], [1., 0., 0.]])
    masses = np.array([2., 3.])
    h = np.diag(masses.repeat(3))
    result = analyze(HessianData(h, 0., xyz, masses), trans, rot)
    a = result.frequency_analysis
    q = a["q"].data
    np.testing.assert_allclose(q.T @ q, np.eye(6), atol=1e-14)
    assert len(result.vibrational_indices) == 6 - rank
    np.testing.assert_allclose(q[:, rank:] @ q[:, rank:].T,
                               result.mass_weighted_hessian(projected=True), atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(a["x"].data, axis=0), 1.)


def test_imaginary_mode():
    data = HessianData(np.diag([-4., 0., 9.]), 0., np.zeros((1, 3)), np.ones(1))
    result = analyze(data, False, False)
    np.testing.assert_allclose(result.frequencies(), [2j, 0., 3.])
    assert result.frequencies_cm1()[0].imag > 0
