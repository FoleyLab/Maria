"""Restricted reference shared by the molecular CI and orbital drivers.

The coherent displacement is the projected electronic dipole. In the number
basis the displacement is minus the projected nuclear dipole. In either case
the one-body correction is -x d and the scalar is x²/2. The two-electron DSE
belongs to the subsequent integral transformation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import psi4
    from maria.calculator import CQEDCalculator


def _snapshot(value):
    array = np.array(value, dtype=float, order="C", copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class CorrelatedReference:
    """Owned orbital and AO snapshots. Density is one spin, energies are Eh."""

    photon_basis: Literal["coherent", "number"]
    lambda_vector: tuple[float, float, float]
    scf_lambda_vector: tuple[float, float, float]
    omega: float
    wfn: psi4.core.Wavefunction
    energy: float
    rhf_energy: float
    nuclear_repulsion: float
    nuclear_dipole: np.ndarray
    coefficients: np.ndarray
    density: np.ndarray
    fock: np.ndarray
    orbital_energies: np.ndarray
    kinetic: np.ndarray
    potential: np.ndarray
    dipoles: np.ndarray
    quadrupole_pf: np.ndarray
    d_ao: np.ndarray
    displacement: float
    diagnostics: dict

    @property
    def ndocc(self):
        return self.wfn.nalpha()

    @property
    def d_mo(self):
        return self.coefficients.T @ self.d_ao @ self.coefficients

    @property
    def scaled_dipole(self):
        return -self.displacement * self.d_ao

    @property
    def dipole_energy(self):
        return 0.5 * self.displacement**2

    @property
    def one_electron_energy(self):
        """Bare one-body energy, excluding the PF quadrupole and displacement."""
        return float(2 * np.einsum("pq,pq", self.kinetic + self.potential, self.density))

    def _pf_inputs(self):
        """Materialize writable inputs for the pinned QED-CI parseArrays contract."""
        import psi4

        inputs = {
            "PSI4 WFN": psi4.core.Wavefunction.from_file(self.wfn.to_file()),
            "SCF DIAGNOSTICS": deepcopy(self.diagnostics),
            "RHF ENERGY": self.rhf_energy,
            "NUCLEAR REPULSION ENERGY": self.nuclear_repulsion,
            "NUCLEAR DIPOLE MOMENT": self.nuclear_dipole.copy(),
            "1-E KINETIC MATRIX AO": self.kinetic.copy(),
            "1-E POTENTIAL MATRIX AO": self.potential.copy(),
            "1-E QUADRUPOLE MATRIX AO": self.quadrupole_pf.copy(),
            "1-E DIPOLE MATRIX AO": self.d_ao.copy(),
            "1-E DIPOLE MATRIX MO": self.d_mo,
        }
        for axis, matrix in zip("XYZ", self.dipoles):
            inputs[f"DIPOLE AO {axis}"] = matrix.copy()
        if self.photon_basis == "number":
            inputs.update({
                "RHF C": self.coefficients.copy(),
                "RHF DENSITY MATRIX": self.density.copy(),
                "NUMBER STATE NUCLEAR DIPOLE TERM": -self.displacement,
                "NUMBER STATE NUCLEAR DIPOLE ENERGY": self.dipole_energy,
                "NUMBER STATE 1-E SCALED DIPOLE MATRIX AO": self.scaled_dipole,
            })
        else:
            inputs.update({
                "CQED-RHF C": self.coefficients.copy(),
                "CQED-RHF DENSITY MATRIX": self.density.copy(),
                "CQED-RHF FOCK MATRIX": self.fock.copy(),
                "CQED-RHF ENERGY": self.energy,
                "CQED-RHF ONE-ENERGY": self.one_electron_energy,
                "COHERENT STATE EXPECTATION VALUE OF d": self.displacement,
                "COHERENT STATE DIPOLE ENERGY": self.dipole_energy,
                "COHERENT STATE 1-E SCALED DIPOLE MATRIX AO": self.scaled_dipole,
            })
        return inputs


def build_reference(calc: CQEDCalculator, geometry, *, photon_basis="coherent",
                    reference_orbitals=None) -> CorrelatedReference:
    """Choose one supported orbital/photon pair before paying for an SCF."""
    config = calc.config
    if config.reference != "rhf" or config.functional is not None or config.multiplicity != 1:
        raise ValueError("Correlated methods require a singlet RHF reference without a functional")
    pairs = {"coherent": "qed_rhf", "number": "canonical"}
    if photon_basis not in pairs or reference_orbitals not in (None, pairs[photon_basis]):
        raise ValueError("Use coherent with qed_rhf orbitals or number with canonical orbitals")
    if not np.isfinite(config.lambda_vector).all() or not np.isfinite(config.omega) or config.omega < 0:
        raise ValueError("Require finite lambda_vector and finite nonnegative omega")
    if hasattr(geometry, "create_psi4_string_from_molecule"):
        geometry = geometry.create_psi4_string_from_molecule()

    # The Psi4 determinant is a warm start for both routes. Keep Maria's final
    # canonicalization (including signs and degenerate orbital ordering).
    if photon_basis == "number":
        from maria.calculator import CQEDCalculator
        calc = CQEDCalculator(config=config.copy_with(lambda_vector=(0., 0., 0.)))
    energy, scf = calc._run_scf(geometry, correlated_lambda=config.lambda_vector)
    displacement = (scf["d_exp_el"] if photon_basis == "coherent"
                    else -np.dot(config.lambda_vector, scf["dipole_nuc"]))
    return CorrelatedReference(
        photon_basis=photon_basis, lambda_vector=tuple(config.lambda_vector), omega=config.omega,
        scf_lambda_vector=tuple(scf["lambda_vector"]), wfn=scf["wfn"], energy=float(energy),
        rhf_energy=float(energy if photon_basis == "number" else scf["energy_psi4"]),
        nuclear_repulsion=scf["nuc_rep"], nuclear_dipole=_snapshot(scf["dipole_nuc"]),
        coefficients=_snapshot(scf["coefficients"]), density=_snapshot(scf["density"]),
        fock=_snapshot(scf["F"]), orbital_energies=_snapshot(scf["orbital_energies"]),
        kinetic=_snapshot(scf["kinetic"]), potential=_snapshot(scf["potential"]),
        dipoles=_snapshot(scf["dipoles"]), quadrupole_pf=_snapshot(scf["ci_q_pf"]),
        d_ao=_snapshot(scf["ci_d_ao"]), displacement=float(displacement),
        diagnostics=scf["scf_diagnostics"],
    )
