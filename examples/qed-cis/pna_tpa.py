"""Molecular and cavity-dressed two-photon absorption in para-nitroaniline.

Run from the repository root with python examples/qed-cis/pna_tpa.py.
Add --cavity for the resonant QED-CIS scan and --csv PATH for its spectra.
The idealized planar geometry and minimal basis keep a complete singlet CIS
sum affordable. The results illustrate interference, not experimental values.
"""

import argparse

import numpy as np
import psi4

from maria import CQEDCalculator, CQEDConfig
from maria.spectroscopy import compute_tpa_sos

EV = psi4.constants.Hartree_energy_in_eV
X = (1.0, 0.0, 0.0)
COUPLING = 0.005

# Donor NH2 on the left and acceptor NO2 on the right, along x.
PNA = """0 1
C 1.4 0 0
C -1.4 0 0
C .7 1.2124 0
C .7 -1.2124 0
C -.7 1.2124 0
C -.7 -1.2124 0
H 1.24 2.1477 0
H 1.24 -2.1477 0
H -1.24 2.1477 0
H -1.24 -2.1477 0
N -2.77 0 0
H -3.275 .875 0
H -3.275 -.875 0
N 2.87 0 0
O 3.44 1.08 0
O 3.44 -1.08 0
symmetry c1
no_com
no_reorient
units angstrom"""


def cis_states(coupling=0.0, omega=0.0, n_photon=0):
    """Retain every intermediate within the chosen photon cutoff."""
    config = CQEDConfig(
        lambda_vector=(coupling, 0.0, 0.0),
        omega=omega,
        psi4_options={"basis": "sto-3g", "scf_type": "pk"},
        reference="rhf",
        functional=None,
        charge=0,
        multiplicity=1,
        dispersion_policy="none",
        quiet=True,
    )
    return CQEDCalculator(config=config).cis(
        PNA, solver="dense", nroots=None, n_photon=n_photon,
        compute_state_dipoles=True, print_results=False,
    )


def molecular_tpa():
    states = cis_states()
    energies = states.excitation_energies
    mu = states.state_dipoles

    # Select the first strong x-polarized line by its oscillator strength.
    fx = (2 / 3) * energies * mu[0, 0]**2
    f = np.flatnonzero(fx > 0.1)[0]
    print("Cavity-free pNA   RHF/CIS   STO-3G   Lorentzian FWHM 0.1 eV")
    print(f"Final root {f}    excitation {energies[f]*EV:.4f} eV    "
          f"probe {energies[f]*EV/2:.4f} eV    f_x {fx[f]:.4f}")
    print(f"|mu_0f,x| {abs(mu[0, 0, f]):.4f} a.u.    "
          f"Delta mu_x {mu[0, f, f] - mu[0, 0, 0]:.4f} a.u.")
    print("\n   States   delta_linear (a.u.)   linear (GM)   circular (GM)   ratio")

    # Hold the final state fixed. Start with the dipolar pathway alone,
    # then include successively larger sets from the same diagonalization.
    for count in (2, 10, 20, 50, 100, 200, len(energies)):
        keep = [0, f] if count == 2 else np.arange(count)
        tpa = compute_tpa_sos(
            energies[keep], mu[:, keep][:, :, keep],
            final_states=[1 if count == 2 else f], fwhm_au=0.1 / EV,
        )
        print(f"{count:9d} {tpa.delta_linear[0]:20.3f} "
              f"{tpa.sigma_linear_gm[0]:13.3f} {tpa.sigma_circular_gm[0]:15.3f} "
              f"{tpa.polarization_ratio[0]:7.4f}")
    return tpa


def cavity_tpa(omega, coupling, cutoff):
    """Select the resonant pair while retaining every state in the SOS."""
    states = cis_states(coupling, omega, cutoff)
    if coupling == 0:
        # At resonance, any rotation of the degenerate pair is valid.
        pair = np.flatnonzero(abs(states.excitation_energies - omega) < 1e-8)
        if len(pair) != 2:
            raise RuntimeError("Expected one molecular and one photon state at resonance")
    else:
        pair = states.polariton_indices()
    weights = states.reference_weights[pair, 1]
    if weights.sum() < 0.95:
        raise RuntimeError("One-photon character is too spread out for a two-line model")
    tpa = compute_tpa_sos(
        states.excitation_energies, states.state_dipoles,
        final_states=pair, fwhm_au=0.1 / EV,
    )
    return tpa, weights, states.oscillator_strengths[pair]


def cavity_scan(bare):
    """Tune the x-polarized mode to the molecular final state, in Hartree."""
    omega = bare.excitation_energies[0]
    control, _, _ = cavity_tpa(omega, 0.0, 1)
    for probe in (X, "linear", "circular"):
        np.testing.assert_allclose(
            control.peak_cross_sections(probe).sum(), bare.peak_cross_sections(probe)[0],
            rtol=1e-6, err_msg="Zero-coupling pair failed to recover molecular TPA",
        )
    print(f"\nFixed x probe, zero coupling: molecule {bare.peak_cross_sections(X)[0]:.4f} GM"
          f"    resonant pair {control.peak_cross_sections(X).sum():.4f} GM")
    print(f"Cavity along x    mode {omega*EV:.6f} eV    lambda_x {COUPLING} a.u.")
    print(" n_max  line  root  |ref,1>^2   f_1PA   gap (eV)   probe (eV)   x peak (GM)")
    results = {}
    for cutoff in (1, 2, 3):
        tpa, weights, strengths = cavity_tpa(omega, COUPLING, cutoff)
        results[cutoff] = tpa
        peaks = tpa.peak_cross_sections(X)
        for i, label in enumerate(("LP", "UP")):
            print(f"{cutoff:6d}  {label:>4}  {tpa.final_states[i]:4d}  {weights[i]:9.5f}"
                  f"  {strengths[i]:6.4f}  {tpa.excitation_energies[i]*EV:9.6f}"
                  f"  {tpa.photon_energies[i]*EV:11.6f}  {peaks[i]:12.5f}")

    # Check individual lines since their sum can hide intensity redistribution.
    de = EV * np.max(abs(results[3].excitation_energies - results[2].excitation_energies))
    ds = np.max(abs(results[3].peak_cross_sections(X) - results[2].peak_cross_sections(X)))
    print(f"Max change from n_max=2 to 3: {de:.2e} eV and {ds:.3e} GM")
    if de > 1e-5 or ds > 0.01:
        raise RuntimeError("Increase the photon cutoff to converge this pNA example")
    return results


def main(cavity=False, csv=None):
    bare = molecular_tpa()
    if cavity or csv:
        results = cavity_scan(bare)
        if csv:
            grid = (bare.photon_energies[0] * EV + np.linspace(-0.25, 0.25, 501)) / EV
            spectra = [t.spectrum(grid, X) for t in (bare, *results.values())]
            np.savetxt(csv, np.column_stack([grid * EV, *spectra]), delimiter=",",
                       header="probe_eV,molecule_x_GM,pair_n1_x_GM,pair_n2_x_GM,pair_n3_x_GM",
                       comments="")
    return bare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cavity", action="store_true", help="run the photon cutoff scan")
    parser.add_argument("--csv", help="run the scan and write selected-line spectra to PATH")
    main(**vars(parser.parse_args()))
