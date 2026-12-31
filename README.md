<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/maria_cavity_dark.svg">
    <img alt="Maria: two cavity mirrors holding a standing wave with a molecule at its centre" src="docs/logo/maria_cavity_light.svg" width="640">
  </picture>
</p>

# maria
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24889541.svg)](https://doi.org/10.5281/zenodo.24889541)
[![Documentation source](https://img.shields.io/badge/docs-source-blue)](docs/)

Maria is a Python package for *ab initio* cavity quantum electrodynamics used for studying how
coupling molecules to optical cavities changes molecular structure, properties, and dynamics.
Maria leverages a python interface to the [Psi4](https://psicode.org) quantum chemistry package for molecular integrals and other core functionality like basis set and exchange correlation functional support.

## Getting started

Start with the [conda environment](environment.yml) and install the Python
package in **A**. For correlated calculations, continue with **B** on Apple
Silicon or **C** on Linux. Conda installs Python 3.10–3.13, Psi4, the
numerical libraries and the test dependencies.

```bash
git clone https://github.com/FoleyLab/Maria.git
cd Maria
conda env create -f environment.yml
conda activate maria
```

### A. Python only

Install Maria from the repository root. This step needs no compiler.

```bash
python -m pip install -e .
python -c "import maria; print(maria.__version__)"
python examples/qed-rhf/cqed_rhf_energy.py
```

The [water example](examples/qed-rhf/cqed_rhf_energy.py) builds a
`CQEDConfig`, passes it to `CQEDCalculator` and prints a QED-RHF energy
in Hartree. For the core methods, you're ready to explore the
[examples](examples/README.md).

For QED-FCI, QED-CASCI or QED-CASSCF, choose **one** of the following
builds. Keep the `maria` environment active and use the same checkout
for both packages.

### B. Apple Silicon with Apple Clang

Install the Xcode Command Line Tools with `xcode-select --install` if
needed. Once installation finishes, add LP64 OpenBLAS, LAPACKE and LLVM
OpenMP and compile the C kernels.

```bash
conda install -c conda-forge openblas liblapacke llvm-openmp
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir ./native
python examples/qed-ci/lih_fci_casci.py
```

### C. Linux x86-64 with Intel oneAPI

Install Intel oneAPI with the `icx` C compiler, LP64 MKL and Intel OpenMP.
Adjust the path to `setvars.sh` for your installation. Source it again
in each new shell after activating the conda environment.

```bash
source /opt/intel/oneapi/setvars.sh
command -v icx
test -f "$MKLROOT/include/mkl.h"
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir ./native
OMP_NUM_THREADS=4 python examples/qed-ci/lih_fci_casci.py
```

Both native builds use the [LiH example](examples/qed-ci/lih_fci_casci.py)
to check that full-active-space CASCI reproduces FCI within 1e-9 Hartree.
See the [installation guide](docs/installation.md) for the tested toolchains,
runtime libraries, rebuild instructions and regression tests.

## Capabilities

| Method | What you can calculate | Installation |
| --- | --- | --- |
| QED-RHF, QED-RKS, QED-UHF and QED-UKS | Ground-state energies, [Mulliken](examples/qed-rhf/mulliken_charges.py) and [Löwdin](examples/qed-rhf/lowdin_charges.py) populations | Python only |
| Restricted QED-RHF and QED-RKS | Analytic nuclear gradients, [geometry optimization](examples/optimization/) and [molecular dynamics](examples/molecular-dynamics/) | Python only |
| [QED-SAPT0](examples/qed-sapt0/) | Six interaction energy components for two fragments with restricted references, using full or density-fitted integrals | Python only |
| [QED-CIS](examples/qed-cis/) | Polaritonic excited states, photon character and transition properties from restricted references | Python only |
| [Two-photon absorption](#two-photon-absorption-by-a-sum-over-states) | Sum-over-states spectra from molecular or polaritonic states | Python only |
| [QED-FCI and QED-CASCI](examples/qed-ci/lih_fci_casci.py) | Fixed-orbital ground and excited states, dipoles, photon occupations and reduced density matrices | Native |
| [QED-CASSCF](examples/qed-ci/lih_casscf.py) | Ground-state and state-averaged orbital optimization, [analytic gradients and derivative couplings](examples/qed-ci/lih_derivatives.py), [state tracking](examples/qed-ci/lih_state_tracking.py) and [minimum-energy crossing points](examples/qed-ci/lih_mecp.py) | Native |

The correlated methods use a closed-shell singlet RHF reference with
`symmetry c1` and kernels from [QED-CI](https://github.com/mapol-chem/qed-ci).
For analytic CASSCF derivatives, use conventional integrals and a fixed
coordinate frame as shown in the [derivative example](examples/qed-ci/lih_derivatives.py).

### Validation and near-term goals

In the [Linux comparison with QED-CI](docs/notes/qed_ci_linux_validation.md),
all 1,980 state-averaged energies in the numerical validation set agreed
within 3.11e-11 Hartree. All nine gradient and coupling residuals in Table 1
were below the published bounds. The [correlated benchmarks](benchmarks/correlated/README.md)
describe the reference calculations and independent checks.

At high symmetry, Davidson can converge while missing a lower state.
Compare several `ci_guess_seed` values and check against dense CI where
feasible. Near a degeneracy, individual states can rotate within a nearly
degenerate pair. Check overlaps and state character before assigning roots.

Our next steps are to test larger root sets, compare nearly degenerate
states as a group, investigate the LiH resonance and gap differences,
and complete the tight ethylene finite-difference checks. Reproducing
the full ethylene workflow from primary inputs remains open.

## Contributors

<!-- credits-start -->

Nam Vu, Kenny Ampoh, Ruby Manderna, Peyton Roden, Saye Xavier, Jonathan
McTague, Laila Eshel, Tran Nguyen, Ashlyn Shehan, Ian Chaput, Jay Foley

| Method | Key developers |
| --- | --- |
| QED-RHF and QED-RKS analytic gradients | Ruby Manderna, Peyton Roden, Nam Vu, Jay Foley |
| QED-CIS | Jonathan McTague, Jay Foley |
| QED-CASCI | Nam Vu, Jay Foley |
| QED-CASSCF | Nam Vu |
| QED-CASSCF analytic gradients and derivative couplings | Nam Vu |
| QED-SAPT0 | Kenny Ampoh, Jay Foley |

<!-- credits-end -->

To update the credits, edit [contributors.json](src/maria/data/contributors.json)
or the linked BibTeX files and run `python docs/update_credits.py`.

## How to cite

If you use Maria in your research, please cite it:

> Vu, N., Ampoh, K., Manderna, R., Roden, P., Xavier, S., McTague, J.,
> Eshel, L., Nguyen, T., Shehan, A., Chaput, I., & Foley, J. J., IV.
> *Maria: ab initio cavity quantum electrodynamics*. Zenodo, 2026.
> [doi:10.5281/zenodo.24889541](https://doi.org/10.5281/zenodo.24889541)

```bibtex
@software{maria,
  author    = {Vu, Nam and Ampoh, Kenny and Manderna, Ruby and Roden, Peyton
               and Xavier, Saye and McTague, Jonathan and Eshel, Laila
               and Nguyen, Tran and Shehan, Ashlyn and Chaput, Ian
               and Foley, IV, Jonathan J.},
  title     = {Maria: ab initio cavity quantum electrodynamics},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24889541},
  url       = {https://doi.org/10.5281/zenodo.24889541}
}
```

The concept DOI above resolves to the latest release. GitHub's "Cite this
repository" button reads [`CITATION.cff`](CITATION.cff). For reproducibility,
cite the Zenodo record for the version you used.

| Release | Archived source | Version DOI |
| --- | --- | --- |
| v0.2.1 | `5efcc79` | [10.5281/zenodo.25818761](https://doi.org/10.5281/zenodo.25818761) |
| v0.1.0 | `1ff22e7` | [10.5281/zenodo.24889542](https://doi.org/10.5281/zenodo.24889542) |

The Git tags `v0.2.0` and `v0.2.1` point to the same commit. The archived
code reports `maria.__version__ == "0.2.0"`. Cite **v0.2.1** for that snapshot.

### Method papers

Please also cite the papers for the methods you used. Maria shows each
method's credits once per Python session and adds its reference to
`maria.bibtex` in the working directory. Existing citation keys are kept.
For QED-CASSCF gradients or derivative couplings, cite both the QED-CASSCF
and derivatives papers. Setting `quiet=True` suppresses the banners and
file updates.

<!-- papers-start -->

<details>
<summary>QED-CIS</summary>

[BibTeX file](src/maria/data/cis.bib)

```bibtex
@article{MF_JCP_2022_1,
  author  = {McTague, J. and {Foley IV}, J. J.},
  title   = {Non-Hermitian Cavity Quantum Electrodynamics -- Configuration
             Interaction Singles Approach for Polaritonic Structure with
             ab initio Molecular Hamiltonians},
  journal = {J. Chem. Phys.},
  volume  = {156},
  pages   = {154103},
  year    = {2022}
}
```

</details>

<details>
<summary>QED-CASCI</summary>

[BibTeX file](src/maria/data/casci.bib)

```bibtex
@article{VMB_JCTC_2024_1,
  author  = {Vu, Nam and Mejia-Rodriguez, Daniel and Bauman, Nicholas P.
             and Panyala, Ajay and Mutlu, Erdal and Govind, Niranjan
             and Foley, Jonathan J. IV},
  title   = {Cavity Quantum Electrodynamics Complete Active Space
             Configuration Interaction Theory},
  journal = {J. Chem. Theory Comput.},
  volume  = {20},
  number  = {3},
  pages   = {1214--1227},
  year    = {2024},
  doi     = {10.1021/acs.jctc.3c01207}
}
```

</details>

<details>
<summary>QED-CASSCF</summary>

[BibTeX file](src/maria/data/casscf.bib)

```bibtex
@article{VAM_JCTC_2025_1,
  author  = {Vu, Nam and Ampoh, Kenny and Matousek, M. and Veis, L.
             and Govind, N. and {Foley IV}, Jonathan J.},
  title   = {Modeling Strong Light-Matter Coupling in Correlated Systems:
             State-Averaged Cavity Quantum Electrodynamics Complete Active
             Space Self-Consistent Field Theory},
  journal = {J. Chem. Theory Comput.},
  volume  = {21},
  number  = {18},
  pages   = {8812--8822},
  year    = {2025},
  doi     = {10.1021/acs.jctc.5c00927}
}
```

</details>

<details>
<summary>QED-CASSCF analytic gradients and derivative couplings</summary>

[BibTeX file](src/maria/data/casscf_gradient.bib)

```bibtex
@article{VF_ChemRxiv_2026_1,
  author  = {Nam Vu and Jonathan J. Foley},
  title   = {Analytic Nuclear Gradients and Derivative Couplings for
             {SA-QED-CASSCF}},
  journal = {ChemRxiv},
  volume  = {2026},
  number  = {1005},
  pages   = {},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15009951/v1},
  URL     = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15009951/v1},
  eprint  = {https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15009951/v1},
  abstract = {Exploring the potential energy surfaces of molecules in optical
    cavities requires analytical derivatives. We present analytical nuclear
    gradients and nonadiabatic derivative couplings for state-averaged
    quantum-electrodynamics complete-active-space
    self-consistent field theory (SA-QED-CASSCF) for the coherent-state
    Pauli–Fierz Hamiltonian, including the coupled perturbed response of the
    QED-Hartree–Fock reference and the photon contribution to the coupling that
    arises because the coherent-state displacement depends on the geometry.
    The derivatives agree with finite differences to within 10−6 atomic units
    (5×10−6 for the state of smallest weight in an unequal average) for equal,
    unequal and zero-weight state averaging, and with independent codes without
    the cavity. With them we locate a polariton-induced conical intersection
    in LiH, where the cavity makes the molecular orientation a second coordinate
    and a reflection combined with photon parity makes the crossing
    symmetry-allowed. In ethylene, the S0/S1 conical intersection persists
    under coupling and keeps its twisted–pyramidalized geometry, and it becomes
    more accessible from the Franck–Condon point, because the dipole self-energy
    raises the diffuse π → 3s state more than the crossing pair. Capturing the
    partial return of this penalty through the bilinear coupling requires the
    polarization-axis partner orbital in the active space, a rule for
    polaritonic CASSCF in general.}
}
```

</details>

<details>
<summary>QED-SAPT0</summary>

[BibTeX file](src/maria/data/sapt0.bib)

```bibtex
@article{ACS_ChemRxiv_2026_1,
  author  = {Kenny Ampoh and Ian Chaput and Ashlyn Shehan and Tran Nguyen
             and Laila Eshel and Jonathan J. Foley},
  title   = {Symmetry-adapted perturbation theory for cavity-modified
             intermolecular interactions: {QED-SAPT0} theory and implementation},
  journal = {ChemRxiv},
  volume  = {2026},
  number  = {1016},
  pages   = {},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15010615/v1},
  URL     = {https://chemrxiv.org/doi/abs/10.26434/chemrxiv.15010615/v1},
  eprint  = {https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15010615/v1},
  abstract = {We develop a cavity quantum electrodynamics symmetry adapted
    perturbation theory (QED-SAPT) formalism that directly models intermolecular
    interactions in quantized cavity environments. By formulating the zeroth-order
    problem in a coherent state basis, we define the inter-monomer perturbation
    as the sum of the standard Coulombic contribution and an inter-monomer dipole
    self energy contribution. This yields a particularly convenient structure
    whereby the new inter-monomer cavity components can be incorporated through
    a simple augmentation of the dressed integrals that arise in standard SAPT
    theory. We also leverage this structure in a density fitted implementation
    and demonstrate the performance advantage over an implementation that utilizes
    the full electron integral tensor. Finally, we utilize this formalism to
    explore several representative molecular clusters from the S66 data set and
    provide comparison to QED-CCSD and QED-DFT formalisms.}
}
```

</details>

<!-- papers-end -->

## Namesake

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/maria_logo_dark.png">
    <img alt="ASCII-art portrait of Maria Goeppert Mayer" src="docs/logo/maria_logo_light.png" width="480">
  </picture>
</p>

Maria is named for Maria Goeppert Mayer (1906–1972), who predicted the
phenomenon of [two-photon absorption](#two-photon-absorption-by-a-sum-over-states) in her 1931 doctoral dissertation
under Max Born in Göttingen[^tpa] and shared the 1963 Nobel Prize in Physics with
J. Hans D. Jensen, who developed the nuclear shell model independently, and
Eugene Wigner. To
formulate two-photon absorption, she introduced a canonical gauge
transformation that shifts light–matter coupling from the minimal-coupling
($\mathbf{p} \cdot \mathbf{A}$) form into the electric dipole, or **length
gauge** ($-\boldsymbol{\mu} \cdot \mathbf{E}$). Decades later, Power, Zienau,
and Woolley generalized her semi-classical transformation to quantized
electromagnetic fields—yielding the **Power–Zienau–Woolley (PZW)
transformation** that maps the Coulomb-gauge Pauli–Fierz Hamiltonian into the
length-gauge Hamiltonian (complete with dipole self-energy) used throughout
this package.

She published her thesis as Maria Göppert, and later as Maria Goeppert Mayer.
We use "Goeppert Mayer" for her name, following her usage in the United
States, and "Göppert-Mayer" (GM) for the unit of two-photon absorption cross
section, following convention.

To learn more about Maria Goeppert Mayer, listen to [this interview with Prof. Katja Lindenberg](https://www.buzzsprout.com/1442191/episodes/8494742-episode-11-statistical-mechanics-with-prof-katja-lindenberg),
who was colleagues with Maria at UC San Diego, and [this interview with Jeamme Chia](https://www.buzzsprout.com/1442191/episodes/7573144-episode-8-interview-with-jeamme-chia-on-maria-goeppert-mayer),
who wrote about Maria's time at Sarah Lawrence College and her involvement with
the Manhattan Project. The portrait above is an ASCII-art rendering of a
photograph of her. The logo files, a startup banner, and the script that makes
the ASCII versions are in [`docs/logo`](docs/logo).

## Two-photon absorption by a sum over states

Maria Goeppert Mayer predicted two-photon absorption (TPA) in 1931.
These examples explore it in *para*-nitroaniline, a model donor–acceptor
molecule.

- The [sum-over-states example](examples/qed-cis/pna_tpa.py) shows how
  intermediate states interfere in molecular TPA.
  Run `python examples/qed-cis/pna_tpa.py --cavity` to follow the molecular
  line into lower and upper polaritons and check photon cutoff convergence.
- The [self-contained pQED notebook](examples/pqed/pna_pqed_tpa.ipynb)
  compares a model built from cavity-free CIS states with direct QED-CIS.
  The spectra show how similar polariton splittings can accompany different
  distributions of absorption intensity.

Maria's two-photon absorption (TPA) example honors Maria Goeppert Mayer, who
predicted the effect in her doctoral dissertation (M. Göppert-Mayer, "Über
Elementarakte mit zwei Quantensprüngen," *Ann. Phys.* **401**, 273–294 (1931),
[doi:10.1002/andp.19314010303](https://doi.org/10.1002/andp.19314010303)).
It computes degenerate, single-beam electric-dipole absorption from electronic
or polaritonic eigenstates. The solver supplies energies and dipole matrices.
The spectroscopy module uses NumPy and SciPy and has no solver-specific inputs.

The [TPA theory note](docs/theory/tpa_sos.md) explains polarization, linewidths
and cross sections in Göppert-Mayer units. See [all examples](examples/README.md)
for other methods and the [example style guide](examples/README.md#writing-examples).


[^tpa]: M. Göppert-Mayer, "Über Elementarakte mit zwei Quantensprüngen,"
    *Annalen der Physik* **401**, 273–294 (1931).
    [doi:10.1002/andp.19314010303](https://doi.org/10.1002/andp.19314010303)

