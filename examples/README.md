# Examples

Examples are organized by method into dedicated subfolders. Canonical user-facing
examples use `CQEDConfig` and `CQEDCalculator`. The lower-level diagnostic and development
scripts from Maria were not ported; they remain available in
[FoleyLab/cqed-scf](https://github.com/FoleyLab/cqed-scf).

| Subfolder | Content | Key files |
|---|---|---|
| `qed-rhf/` | CQED-RHF energy, gradient and atomic charges | [Energy](./qed-rhf/cqed_rhf_energy.py), [gradient](./qed-rhf/cqed_rhf_energy_gradient.py), [Mulliken charges](./qed-rhf/mulliken_charges.py) |
| `qed-rks/` | QED-DFT (RKS/PBE0/wB97X-D), projected gradients, H2 dimer example | examples/qed-rks/cqed_dft_energy_gradient.py; examples/qed-rks/h2_dimer_example.py; examples/qed-rks/h2_dimer_qed_dft_wb97x.ipynb |
| `qed-sapt0/` | QED-SAPT0 components: cavity-free comparison with native Psi4 SAPT0, He dimer (dense), benzene dimer (density-fitted); scans/ subfolder | examples/qed-sapt0/sapt0_water_methylamine_density_fitting_vs_native_psi4.py; examples/qed-sapt0/cqed_sapt0_he_dimer_full_eri.py; examples/qed-sapt0/cqed_sapt0_benzene_dimer_density_fitting.py |
| `qed-uhf/` | CQED-UHF open-shell energies with psi4 reference baselines | examples/qed-uhf/cqed_uhf_h2o_singlet.py; examples/qed-uhf/cqed_uhf_oh_doublet.py |
| `qed-cis/` | Polaritonic excited states and molecular and cavity-dressed two-photon absorption | [pNA sum over states](./qed-cis/pna_tpa.py), [all QED-CIS examples](https://github.com/FoleyLab/Maria/tree/main/examples/qed-cis) |
| `qed-ci/` | QED-FCI, QED-CASCI and QED-CASSCF with the optional native package | [LiH active-space comparison](./qed-ci/lih_fci_casci.py), [LiH state averaging](./qed-ci/lih_casscf.py), [LiH gradients and couplings](./qed-ci/lih_derivatives.py), [LiH polaritonic crossing](./qed-ci/lih_mecp.py), [LiH state tracking](./qed-ci/lih_state_tracking.py) |
| `pqed/` | Parametrized Pauli–Fierz models in an electronic eigenbasis | [pNA TPA with pQED and direct QED-CIS](./pqed/pna_pqed_tpa.ipynb) |
| `optimization/` | BFGS, projected gradients, frequency analysis, nitrobenzene isomers | examples/optimization/cqed_dft_projected_gradient.py; examples/optimization/example_ZPE_meta.py; examples/optimization/example_ZPE_ortho.py |
| `molecular-dynamics/` | Velocity-Verlet MD with frozen atoms (water + nitrobenzene) | examples/molecular-dynamics/h2o_md_basic.py; examples/molecular-dynamics/md_water_freeze_oxygen.ipynb; examples/molecular-dynamics/nitrobenzene_frozen_br.py |

## Writing examples

Write for a student who knows the scientific question and is opening Maria
for the first time. Make the calculation easy to follow from top to bottom.
The [Mulliken example](./qed-rhf/mulliken_charges.py) is a short template.

1. **Ask one question.** State it in the opening docstring or notebook cell.
   Include the run command, any optional dependencies and expected output files.
   Choose a small system that illustrates the effect.
2. **Make it stand alone.** Include the geometry, imports and settings.
   Avoid local paths, running other examples for their definitions, and
   notebook cells that depend on hidden state. Put reusable scientific
   calculations in Maria so examples can call them directly.
3. **Show the public interface.** Lay out the geometry, Psi4 options,
   `CQEDConfig`, `CQEDCalculator(config=config)`, calculation and results in
   that order. Use `config.copy_with(...)` to highlight a single change in a
   comparison. Explain why a lower-level interface is needed if you use one.
4. **Comment the science.** Use short comments to explain the role of a
   module, a choice of polarization or the meaning of a result. Keep names
   descriptive. Label units, axes and table columns. Explain how to interpret
   the sign or scale of the effect.
5. **Give the reader a check.** When appropriate, compare with Psi4 at zero
   coupling, a known limit or a converged reference. Keep the geometry,
   basis and orientation fixed when comparing cavity effects. Identify
   approximations that limit what the example can demonstrate.
6. **Run it fresh.** Run the script from the repository root or restart the
   notebook kernel and run all cells in order. Check the output, add the
   example to the table above and put numerical regression tests in `tests/`.

### Parameter ownership

- Put basis, SCF type, convergence thresholds and DFT grid settings in
  `psi4_options`.
- Put coupling, frequency, reference, functional, density fitting, charge,
  multiplicity and dispersion policy in `CQEDConfig`.
- Start every geometry string with charge and multiplicity matching the
  configuration. Set units and coordinate frame explicitly where relevant.

## QED-SAPT0 examples (`qed-sapt0/`)

All three scripts print a formatted component table and wall-clock timing, run
quietly (`quiet=True`, `debug=False`), and are run from the repository root
with an environment that has Psi4 and `Maria` installed:

```bash
python examples/qed-sapt0/<script>.py
```

| Script | System | SCF / SAPT integrals | Cavity | Compares to Psi4? |
|---|---|---|---|---|
| `sapt0_water_methylamine_density_fitting_vs_native_psi4.py` | water ... methylamine, jun-cc-pVDZ | `scf_type: df` / `integral_backend="df"` | off (λ = 0) | yes |
| `cqed_sapt0_he_dimer_full_eri.py` | He ... He, 6-31G | `scf_type: pk` / `integral_backend="full_eri"` | on | no |
| `cqed_sapt0_benzene_dimer_density_fitting.py` | benzene ... benzene, jun-cc-pVDZ | `scf_type: df` / `integral_backend="df"` | on | no |

### Cavity-free comparison with native Psi4 SAPT0

`sapt0_water_methylamine_density_fitting_vs_native_psi4.py` checks that
QED-SAPT0 reduces to ordinary SAPT0 when the cavity coupling is zero. Both
codes use density fitting for the SCF, and Psi4's SAPT0 is density-fitted
internally, so Maria is run with `density_fitting=True` and
`integral_backend="df"` (the cavity code path is still exercised with
`include_cavity_terms=True`).

It prints:

- a table of the six components from Maria and Psi4 side by side, with the
  difference in µEh and in percent, and the sum of the six components;
- Psi4's total SAPT0 energy on its own line. It is *not* expected to equal the
  sum of the six components, because Psi4's total includes the delta-HF
  correction and the full (non-S²) exch10, while Maria's exchange is the S²
  form and its total has no delta-HF term;
- the largest component difference, and a timing table for Maria versus
  Psi4 with their ratio.

Sample output (4 Psi4 threads):

```
Component                Maria (Eh)       Psi4 (Eh)   Diff (uEh)   Diff (%)
------------------------------------------------------------------------------
Electrostatics           -0.0086628887   -0.0086628887        0.000     0.0000
Exchange (S^2)            0.0031362133    0.0031362133       -0.000    -0.0000
Induction                -0.0018142655   -0.0018121968       -2.069    -0.1142
Exchange-induction        0.0008362630    0.0008356945        0.569     0.0680
Dispersion               -0.0013246014   -0.0013246014        0.000     0.0000
Exchange-dispersion       0.0001917810    0.0001917810        0.000     0.0000
------------------------------------------------------------------------------
Sum of six components    -0.0076374983   -0.0076359981       -1.500    -0.0196
Psi4 total SAPT0*                        -0.0080654267

Maria QED-SAPT0 (DF):            1.58 s
Psi4 native SAPT0 (DF):           1.74 s
Ratio Maria / Psi4:              0.91
```

Electrostatics, exchange, dispersion and exchange-dispersion agree to about
1e-10 Eh. The induction and exchange-induction terms differ by about 2 and
0.6 µEh (roughly 0.1%), and the sum of the six components agrees to 1.5 µEh.
Timings are single-run, end-to-end wall-clock times; Psi4's thread count is set
with `psi4.set_num_threads`, while the NumPy/BLAS threads Maria uses are
controlled separately (for example with `OMP_NUM_THREADS`).

### Helium dimer in a cavity (dense integrals)

`cqed_sapt0_he_dimer_full_eri.py` is the simplest cavity example. With two
atoms and a small basis, exact integrals (`scf_type: pk`,
`integral_backend="full_eri"`) are cheap, so no density fitting is used. It
prints the six components in Eh and kcal/mol with the total, and the wall time.

### Benzene dimer in a cavity (density fitting)

`cqed_sapt0_benzene_dimer_density_fitting.py` uses density fitting for both the
SCF (`scf_type: df`) and the SAPT components (`density_fitting=True`,
`integral_backend="df"`); these are independent switches and both should be on
for large systems. Each monomer is solved in the full dimer basis, and a dense
N⁴ two-electron tensor for a basis this size would need tens of gigabytes; the
script prints the basis-function count and the size of that tensor. Besides the
six components, it partitions the dispersion into standard `[c,c]`, cross
`[c,d]` and cavity `[d,d]` terms with their percentage shares. The cross term is
required: standard + cavity alone does not sum to the total dispersion.

### Monomer reference frame

The cavity examples pass `monomer_reference_frame="monomer_com"` to
`sapt0_components`. CQED orbital energies are not translation invariant, so
solving each monomer's reference with that monomer's own centre of mass at the
origin keeps the cavity-mediated dispersion independent of where the dimer sits
in space. This matters most for distance scans (see
[`qed-sapt0/scans/scan_readme.md`](https://github.com/FoleyLab/Maria/blob/main/examples/qed-sapt0/scans/scan_readme.md)). It has no
effect in the λ = 0 comparison above.
