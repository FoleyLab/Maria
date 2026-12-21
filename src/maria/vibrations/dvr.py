"""Colbert–Miller sinc DVR for anharmonic vibrations along one normal mode."""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from .results import FrequencyResults, SincDVRResults
import psi4


def sinc_dvr(
    frequency: FrequencyResults,
    mode_index: int,
    energy_at_geometry: Callable[[NDArray[np.float64]], float],
    *,
    sample_points: int = 11,
    sample_half_width_sigma: float = 4.0,
    fit_degree: int | None = None,
    dvr_points: int | None = None,
    dvr_half_width_sigma: float | None = None,
    allow_extrapolation: bool = False,
) -> SincDVRResults:
    """Solve the one-dimensional nuclear Hamiltonian along a Maria normal mode.

    frequency
        Result from ``calc.frequency(..., return_wfn=True)``. Use a
        reference geometry stationary along the selected coordinate on
        the surface being sampled.
    mode_index
        Zero-based column in the full mode analysis. Select a retained mode
        with a real, positive harmonic frequency.
    energy_at_geometry
        Callable taking an (n_atoms, 3) Cartesian array in Bohr, in the
        reference atom order and frame, and returning total energy in
        Hartree. Keep all other normal coordinates fixed.
    sample_points, sample_half_width_sigma
        Number of electronic-energy samples and half-width of the symmetric
        sampling grid. The count must be odd and at least three. The width
        unit is sigma_Q = 1 / sqrt(2 * omega_H), with omega_H in atomic units.
    fit_degree
        Polynomial degree for a least-squares fit to the sampled energies.
        None uses the sampled energies directly as the DVR potential.
    dvr_points, dvr_half_width_sigma
        Optional odd point count and half-width for the fitted-potential
        grid. Omitted values inherit the corresponding sampling settings.
        A different DVR grid requires a fit.
    allow_extrapolation
        Permit evaluating the fit outside the electronic sampling interval.
        Return a Boolean mask identifying those DVR points.

    Returns
    -------
    SincDVRResults
        Sample and DVR coordinates in sqrt(m_e) * Bohr, sampled energies,
        the reference energy E(Q=0), kinetic and diagonal potential
        matrices in Hartree, and sorted eigenvalues of T + V relative to
        E(Q=0). Includes the fundamental in Hartree and cm^-1, the
        Hessian harmonic frequency in atomic units and cm^-1, and the
        dimensionless chi_e estimated from the first three levels.
    """
    # get the mode frequency and normal coordinate vector
    omega = frequency.frequency_analysis["omega"].data[mode_index].real
    omega_cm1 = frequency.frequencies_cm1()[mode_index].real
    q_au = frequency.frequency_analysis['q'].data

    # get the sampling width
    if omega <= 0:
        raise ValueError(f"Mode {mode_index} has non-positive frequency {omega_cm1:.2f} cm^-1")
     
    sigma_Q = 1 / np.sqrt(2 * omega)

    # get the sampling grid spacing assuming symmetric sampling
    if sample_points < 3:
        raise ValueError("sample_points must be odd and at least 3")

    if sample_half_width_sigma <= 0:
        raise ValueError("sample_half_width_sigma must be positive")
    if sample_points % 2 == 0:
        raise ValueError("sample_points must be odd") # might want to adjust the grid points to be odd if even is given, but for now just raise an error
    if sample_points % 2 == 1:
        sample_min = -(sample_points - 1) / 2 
        sample_max = (sample_points - 1) / 2




    # get the DVR grid spacing assuming symmetric sampling
    if dvr_points is None:
        dvr_points = sample_points
        dvr_min = sample_min
        dvr_max = sample_max
    else:
        if dvr_points < 3:
            raise ValueError("dvr_points must be odd and at least 3")
        if dvr_points % 2 == 0:
            raise ValueError("dvr_points must be odd") # might want to adjust the grid points to be odd if even is given, but for now just raise an error   
        dvr_min = -(dvr_points - 1) / 2
        dvr_max = (dvr_points - 1) / 2

    if dvr_half_width_sigma is None:
        dvr_half_width_sigma = sample_half_width_sigma

    # reject DVR grids that differ from sampled grid if fit_degree is None
    if fit_degree is None and (dvr_points != sample_points or dvr_half_width_sigma != sample_half_width_sigma):
        raise ValueError("dvr_points and dvr_half_width_sigma must match sample_points and sample_half_width_sigma if fit_degree is None")
    

    # relax this once we have tested extrapolation more thoroughly. For now, we want to avoid extrapolation.
    if dvr_half_width_sigma > sample_half_width_sigma:
        raise ValueError("dvr_half_width_sigma must be less than or equal to sample_half_width_sigma to avoid extrapolation")

    # raise errors if the DVR grid is invalid
    if dvr_points < 3:
        raise ValueError("dvr_points must be odd and at least 3")
    if dvr_half_width_sigma <= 0:
        raise ValueError("dvr_half_width_sigma must be positive")
    if dvr_points % 2 == 0:
        raise ValueError("dvr_points must be odd") # might want to adjust the grid points to be odd if even is given, but for now just raise an err

    # get physical max of the sampled and DVR grids in atomic units
    Q_max_sample = sample_half_width_sigma * sigma_Q
    Q_max_dvr = dvr_half_width_sigma * sigma_Q


    # set up the sampled and DVR grids in atomic units and return the grid spacing for each
    Q_grid_sample, h_sample = np.linspace(-Q_max_sample, Q_max_sample, sample_points, retstep=True, dtype=float)
    Q_grid_dvr, h_dvr = np.linspace(-Q_max_dvr, Q_max_dvr, dvr_points, retstep=True, dtype=float)

    # enforce central point is zero
    Q_grid_sample[sample_points // 2] = 0.0
    Q_grid_dvr[dvr_points // 2] = 0.0


    # establish the grid of geometries to sample along the normal coordinate
    geometries = np.array([
        frequency.displaced_geometry(mode_index, Q=Q)
        for Q in Q_grid_sample
    ])

    # now loop over geometries and evaluate the energy at each point
    sample_energies = np.array([
        energy_at_geometry(geom)
        for geom in geometries 
    ])

    # compute the reference energy at Q=0 and shift the sampled energies to be relative to that value
    reference_energy = sample_energies[sample_points // 2]
    relative_sample_energies = sample_energies - reference_energy

    # This doesn't extrapolate but does interpolate if fit_degree is not None. If fit_degree is None, then the sampled energies are used directly as the DVR potential.
    if fit_degree is not None:
        dvr_fit_potential = CubicSpline(Q_grid_sample, relative_sample_energies, extrapolate=False)
        relative_dvr_energies = dvr_fit_potential(Q_grid_dvr)
        V = np.diag(relative_dvr_energies)

    else:
        relative_dvr_energies = np.copy(relative_sample_energies)
        V = np.diag(relative_sample_energies)

    # build the DVR kinetic energy matrix and grid
    T = build_dvr_T(dvr_points=dvr_points, dvr_h=h_dvr)
    H = T + V

    # diagonalize the Hamiltonian
    e, eigenvectors = np.linalg.eigh(H)

    # collect results
    delta_01 = e[1] - e[0]
    delta_12 = e[2] - e[1]
    omega_spec = 2 * delta_01 - delta_12
    chi_e = (delta_01 - delta_12) / (2 * omega_spec)

    # convert the fundamental to cm^-1
    fundamental_cm1 = delta_01 * psi4.constants.hartree2wavenumbers
    # this should be the harmonic frequency in cm^-1 at whatever level of theory used along the DVR grid
    omega_spec_cm1 = omega_spec * psi4.constants.hartree2wavenumbers

    # return the results in the SincDVRResults dataclass
    results = SincDVRResults(
        mode_index = mode_index,
        sample_q = Q_grid_sample,
        sample_energies_eh = sample_energies,
        sample_h = h_sample,
        relative_sample_energies_eh = relative_sample_energies,
        reference_energy_eh = reference_energy,
        dvr_q = Q_grid_dvr,
        dvr_h = h_dvr,
        relative_dvr_energies_eh = relative_dvr_energies,
        extrapolation_mask = (Q_grid_dvr < -Q_max_sample) | (Q_grid_dvr > Q_max_sample),
        kinetic_eh = T,
        potential_eh = V,
        eigenvalues_eh = e,
        fundamental_eh = delta_01,
        fundamental_cm1 = fundamental_cm1,
        omega_h_au = omega,
        omega_h_cm1 = omega * psi4.constants.hartree2wavenumbers,
        omega_spec_au = omega_spec,
        omega_spec_cm1 = omega_spec * psi4.constants.hartree2wavenumbers,
        chi_e = chi_e,
    )

    return results


def build_dvr_T(
    dvr_points: int,
    dvr_h: float,
) -> NDArray[np.float64]:
    """Build the kinetic energy matrix and DVR grid for a sinc DVR.

    Parameters
    ----------
    dvr_points
        Number of DVR points. Must be odd and at least 3.
    dvr_h
        DVR grid spacing.

    Returns
    -------
    T : ndarray
        Kinetic energy matrix in Hartree.
    """

    # get the DVR grid spacing assuming symmetric sampling
    if dvr_points < 3 or dvr_points % 2 == 0:
        raise ValueError("dvr_points must be odd and at least 3")

    # define prefactor for kinetic energy matrix in atomic units
    _prefac = 1.0 / (2 * dvr_h ** 2)

    # build the kinetic energy matrix in atomic units
    T = np.empty((dvr_points, dvr_points))
    for i in range(dvr_points):
        for j in range(dvr_points):
            if i == j:
                T[i, j] = _prefac * (np.pi ** 2) / 3
            else:
                T[i, j] = _prefac * 2 * ((-1) ** (i - j)) / ((i - j) ** 2)

    
    return T


