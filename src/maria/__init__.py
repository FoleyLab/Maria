"""Maria: ab initio cavity quantum electrodynamics.

Maria collects mean-field, response, perturbative (QED-SAPT0), and, in future
releases, correlated (QED-FCI/CASCI/CASSCF) methods for molecules coupled to
cavity photons through the Pauli-Fierz Hamiltonian.

The recommended entry point is :class:`CQEDConfig` together with
:class:`CQEDCalculator`::

    from maria import CQEDCalculator, CQEDConfig

Psi4-dependent engines are imported lazily on first access.
"""

from .version import __version__
from .config import CQEDConfig
from .calculator import CQEDCalculator, CQEDRHFCalculator
from .sapt import QEDSAPT0Driver, QEDSAPT0Results
from .utils.output import startup_banner as print_banner

_LAZY = {
    "CQEDSCF": ("maria.scf.restricted", "CQEDSCF"),
    "CQEDRHFSCF": ("maria.scf.restricted", "CQEDRHFSCF"),
    "CQEDUSCF": ("maria.scf.unrestricted", "CQEDUSCF"),
    "CQEDUHFSCF": ("maria.scf.unrestricted", "CQEDUHFSCF"),
    "CQEDGradient": ("maria.gradients.restricted", "CQEDGradient"),
    "CQEDRHFGradient": ("maria.gradients.restricted", "CQEDRHFGradient"),
    "CQEDUGradient": ("maria.gradients.unrestricted", "CQEDUGradient"),
    "CQEDUHFGradient": ("maria.gradients.unrestricted", "CQEDUHFGradient"),
    "QEDCIS": ("maria.response.qed_cis", "QEDCIS"),
    "QEDCISResults": ("maria.response.qed_cis", "QEDCISResults"),
    "print_qed_cis_results": ("maria.response.qed_cis", "print_qed_cis_results"),
    "davidson_solve": ("maria.response.davidson", "davidson_solve"),
}


def __getattr__(name):
    """Lazily import Psi4-dependent engines only when requested."""
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module 'maria' has no attribute {name!r}") from None
    import importlib

    return getattr(importlib.import_module(module_name), attr)


__all__ = ["__version__", "CQEDConfig", "CQEDCalculator", "CQEDRHFCalculator",
           "QEDSAPT0Driver", "QEDSAPT0Results", "print_banner", *_LAZY]
