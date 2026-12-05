"""Future unrestricted CQED nuclear gradients."""
# Ported from cqed-scf (https://github.com/FoleyLab/cqed-scf), src/cqed_scf/ugradients.py.
# Copyright (c) the Maria contributors. Distributed under GPL-3.0; see LICENSE.

from __future__ import annotations

from typing import Any, Mapping

from maria.config import CQEDConfig


class CQEDUGradient:
    """Placeholder unrestricted gradient driver.

    The future implementation will consume spin-resolved SCF result
    dictionaries from :class:`maria.scf.unrestricted.CQEDUSCF`, build alpha/beta
    one-particle density responses as needed, and return gradient components in
    the same style as :class:`maria.gradients.restricted.CQEDGradient`.
    """

    def __init__(self, config: CQEDConfig, canonical: str = "psi4", debug: bool = False):
        self.config = config
        self.canonical = canonical
        self.debug = debug

    def compute(self, scf_results: Mapping[str, Any]):
        """Compute future unrestricted CQED gradients."""

        raise NotImplementedError(
            "CQEDUGradient is an architecture placeholder. "
            "Unrestricted CQED gradient physics has not been implemented yet."
        )


CQEDUHFGradient = CQEDUGradient
