---
orphan: true
---

# Notes for the SAPT and qcage migrations

At Maria `36317e1`, importing `maria` imports the dynamics drivers and
redirects Psi4 output to `MD_test.out` in the current directory, potentially
truncating a file shared by workers. Step 7 removes this import-time call.
Check the pinned revision with `tests/test_output.py`. Give each compute
worker a separate working directory and set its Psi4 log explicitly.
On older pins, set the log after importing Maria. Keep analysis-only
imports lazy since Maria still imports Psi4.

The Step 7 non-slow suite retained both expected failures in
`tests/test_dse_df.py::test_dispersion_energy_is_translation_invariant`.
In the dimer frame the monomer orbital gaps can change under translation,
affecting Disp20 and ExchDisp20 even when the SCF energy is invariant.
Record `monomer_reference_frame` with each comparison. Use `"monomer_com"`
for distance scans and preserve the original frame for historical controls.
Step 7 did not change the SAPT operators or frame defaults.
