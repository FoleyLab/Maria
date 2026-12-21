import numpy as np
import psi4
import pytest

from maria import CQEDCalculator

GEOM = "0 1\nHe 1 0 0\nunits bohr\nno_com\nno_reorient"


def test_stencils_and_state(monkeypatch):
    calc = CQEDCalculator(lambda_vector=(0, 0, 0), quiet=True)
    calc.geometry = "previous"
    calls = []

    def quartic(geometry, canonical):
        calc.geometry = geometry
        calls.append(canonical)
        x = psi4.geometry(geometry).geometry().np.copy()
        return np.sum(x**4), 4*x**3, 0

    monkeypatch.setattr(calc, "energy_and_gradient", quartic)
    h = .01
    three = calc.hessian(GEOM, step=h)
    np.testing.assert_allclose(three, np.diag([12, 0, 0]) + 4*h*h*np.eye(3), atol=1e-12)
    five = calc.hessian(GEOM, step=h, stencil=5, canonical="exact")
    np.testing.assert_allclose(five, np.diag([12, 0, 0]), atol=1e-12)
    assert calls == ["psi4"] * 6 + ["exact"] * 12
    assert calc.frequency(GEOM) == pytest.approx(1)
    assert calc.geometry == "previous"


def test_guards():
    calc = CQEDCalculator(lambda_vector=(0, 0, 0))
    for kw in (dict(step=0), dict(step=np.nan), dict(stencil=4)):
        with pytest.raises(ValueError):
            calc.hessian(GEOM, **kw)
    uhf = CQEDCalculator(lambda_vector=(0, 0, 0), reference="uhf")
    for method in (uhf.hessian, uhf.frequency):
        with pytest.raises(NotImplementedError, match="unrestricted"):
            method(GEOM)
