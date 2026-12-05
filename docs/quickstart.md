# Quick start

Every calculation is set up with a {class}`~maria.config.CQEDConfig` and run
through a {class}`~maria.calculator.CQEDCalculator`.

## QED-RKS energy and gradient

```python
import numpy as np
from maria import CQEDCalculator, CQEDConfig

geom = """
0 1
O  0.000000  0.000000 -0.068516
H  0.000000 -0.790690  0.543701
H  0.000000  0.790690  0.543701
units angstrom
no_reorient
no_com
symmetry c1
"""

config = CQEDConfig(
    lambda_vector=np.array([0.0, 0.0, 0.05]),  # coupling, atomic units
    omega=0.0,                                  # photon energy, Hartree
    psi4_options={
        "basis": "6-311g",
        "scf_type": "df",
        "e_convergence": 1e-10,
        "d_convergence": 1e-8,
    },
    reference="rks",
    functional="PBE0",
    density_fitting=True,
    charge=0,
    multiplicity=1,
)

calc = CQEDCalculator(config=config)
energy, gradient, _ = calc.energy_and_gradient(geom)
```

Use `reference="rhf"` (with `functional=None`) for QED-RHF, and `"uhf"` or
`"uks"` with `multiplicity > 1` for open-shell systems.

## QED-SAPT0 components

```python
import psi4
from maria import CQEDCalculator, CQEDConfig

dimer = psi4.geometry("""
0 1
He 0.0 0.0 0.0
--
0 1
He 0.0 0.0 2.0
units angstrom
symmetry c1
no_reorient
no_com
""")

config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05),
    omega=0.1,
    psi4_options={"basis": "6-31g", "scf_type": "pk"},
    reference="rhf",
    functional=None,
    density_fitting=False,
    quiet=True,
)

components = CQEDCalculator(config=config).sapt0_components(
    dimer,
    integral_backend="full_eri",
    include_cavity_terms=True,
    monomer_reference_frame="monomer_com",
)
print(components.elst10, components.exch10, components.disp20, components.total)
```

## QED-CIS excited states

```python
results = calc.cis(geom, nroots=5, n_photon=1, solver="davidson")
```

See {doc}`user_guide` for the meaning of each option and {doc}`examples` for
complete scripts.
