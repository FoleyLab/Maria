# Maria

**Maria** is a Python package for *ab initio* cavity quantum electrodynamics
(QED). It treats molecules strongly coupled to cavity photons with the
Pauli-Fierz Hamiltonian and builds on [Psi4](https://psicode.org) for
integrals, DFT machinery, and reference calculations.

The package is named for Maria Goeppert Mayer, whose doctoral thesis predicted
two-photon absorption.

Maria's Python package provides the methods originally developed in
[cqed-scf](https://github.com/FoleyLab/cqed-scf):

- QED-RHF, QED-RKS, QED-UHF, and QED-UKS energies
- analytic nuclear gradients for restricted references, geometry optimization,
  and molecular dynamics
- QED-SAPT0 interaction energies and components
- QED-CIS polaritonic excited states

Starting in Maria 0.2, the optional native package adds QED-FCI, QED-CASCI
and ground-state and state-averaged QED-CASSCF using Maria RHF references
and the [QED-CI](https://github.com/mapol-chem/qed-ci) kernels. QED-CASSCF
also supports analytic gradients, derivative couplings and minimum-energy
crossing point searches.

```{toctree}
:maxdepth: 2
:caption: User guide

installation
quickstart
user_guide
examples
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
theory
```

```{toctree}
:maxdepth: 1
:caption: Project

development
citing
changelog
```
