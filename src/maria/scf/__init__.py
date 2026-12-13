"""Cavity QED self-consistent-field methods.

* :mod:`maria.scf.restricted` -- QED-RHF and QED-RKS (:class:`CQEDSCF`)
* :mod:`maria.scf.unrestricted` -- QED-UHF and QED-UKS (:class:`CQEDUSCF`)

Both modules import Psi4; they are loaded on first attribute access.
"""

_LAZY = {
    "ao_density": "density",
    "CQEDSCF": "restricted",
    "CQEDRHFSCF": "restricted",
    "CQEDUSCF": "unrestricted",
    "CQEDUHFSCF": "unrestricted",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY)
