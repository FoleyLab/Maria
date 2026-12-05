"""Analytic nuclear gradients for cavity QED mean-field references.

* :mod:`maria.gradients.restricted` -- QED-RHF/RKS gradients (:class:`CQEDGradient`)
* :mod:`maria.gradients.unrestricted` -- placeholder for QED-UHF/UKS gradients
"""

_LAZY = {
    "CQEDGradient": "restricted",
    "CQEDRHFGradient": "restricted",
    "CQEDUGradient": "unrestricted",
    "CQEDUHFGradient": "unrestricted",
}


def __getattr__(name):
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY)
