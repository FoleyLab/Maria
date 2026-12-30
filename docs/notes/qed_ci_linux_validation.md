# Linux gradient-paper validation, 23 December 2026

This is a review of the archived Linux runs, without new electronic
structure calculations. Keep the original reports and their exit statuses.
The launcher reported a nonzero exit for all five stages. Only the three
fresh finite-difference tasks failed to return their complete numerical data.

## Provenance

The gradient-paper repository was at `3ea87f51f4e8a5d6a4ea30a7f9a38d0c81703119`.
Maria was at `5f397f65455677062d5ee72245663897bc0384cb` with local edits to
`native/build_backend.py` and `docs/installation.md`. Save those diffs from the
workstation before changing the checkout. The commit alone cannot reproduce
the build. The native SHA-256 was
`2c06a8a2f51e85e896d1214a9a4d376678b32847ccc8c694803ea22458c987fd`.
All four preflights passed 93 tests each on Python 3.13.18 and Psi4 1.11.

The source files below are relative to the paper checkout's `reruns/`.

| Directory | Stages | Evidence |
|---|---|---|
| `linux_20261223T233822_901765Z` | validation, lih | COMPARE.md, exceptions.csv, rerun.log, results tables |
| `linux_20261223T233842_596855Z` | replay, audit | Result_3_Ethylene/results/comparisons.json |
| `linux_20261223T233855_045197Z` | derivatives | Result_3_Ethylene/outputs/seed_*/worker.log and maria.jsonl |

## Result 1

All 129 tags were extracted and the summary checks passed. Nine nonzero
worker verdicts matched the archive across three seeds each for
`hs_off_4e-3`, `ions_nonuc` and `nac_nohf_111`. Six archived failures
became passes for `stock_h1e-4` and `vscan_1e-5`.

The 299 flagged cells consist of 273 numerical derivative values,
three analytic values (all stock H₂O state 2, O0 Y), six exit codes,
nine rounded bounds and eight other summary values. All nine new worst
residuals were smaller than their archived counterparts and below the
archived bounds, so the exact rounded-bound comparison flagged improvements.
All 1,980 mean energies agreed within 3.11e-11 Eh. All 567 Richardson rows
passed both comparisons at 1e-6. Retain the stock and small-step differences
when reporting the convergence study.

## Result 2

All 66 workers returned zero. All 12 optimizer logs report convergence.
Summary generation stopped after writing tables when the maximum absolute
Cartesian deviation from the printed PICI geometry reached 3.8123e-6 Å
against a 1e-6 Å limit. Figure regeneration was skipped. Preserve that check.

Of 2,463 flagged cells, 2,389 concern individual map energies. For each of
939 matching (tag, R, angle) keys, subtract the archived UP minus LP gap
from the Maria gap and multiply by 27211.386 meV/Eh. The absolute difference
exceeds 1 meV at 108 keys, peaking at 4.090 meV at 1.6000 Å and 67.50°.
The full and DSE-only resonance positions agree at printed precision. The
free SA-2 and zero-coupling SA-3 positions moved from 1.7000 to 1.6986 Å
and from 1.7011 to 1.7042 Å respectively.

Repeat the peak point and neighbors (1.58 Å, 70° and 1.62 Å, 65°), the
two zero-coupling scans and the seed-12345 cone search from 45°. Compare
the original and tighter convergence settings, mean energies, active
orbitals and root character before assigning a cause.

## Result 3

All 126 replay workers returned zero. The diagonal and seeded runs passed
37 and 38 of 63 comparisons respectively. Three points improved and two
regressed. The maximum absolute energy deviation over all roots with
positive averaging weight was below 7.39e-8 Eh in both runs.

The same 19 seam points failed property comparisons in both runs. For
each, sum roots 0 and 1 separately in Maria and the archive, using
`results/raw/lines/ci_root_ph2.csv` keyed by file and root. Across both
runs the maximum absolute pair-sum discrepancies were below 8.19e-6 for
nonzero photon probability and 8.18e-5 for the second moment in atomic units.
The largest splitting within these pairs was below 1.27e-6 Eh. This is
consistent with rotation of nearly degenerate roots. Confirm with subspace
overlaps and both initial states' transition moments before accepting it.

The remaining six seeded failures were Franck–Condon points with zero-weight
root energy discrepancies. Both own-orbital projection variants showed
the following signed differences (Maria minus archive, zero-based roots).

| Point | Roots | Difference in Eh |
|---|---|---|
| fc_dse_0.00 | 3 | +0.00000191 |
| fc_dse_0.05 | 5 | −0.018341 |
| fc_full_0.20 | 5, 6, 7 | −0.028888, −0.006710, −0.000953 |

Seeding recovered the previously missing lower root at zero coupling.
For the large differences Maria now returns lower energies. Check both
spectra with more roots on identical fixed orbitals before deciding which
roots were missed. Keep the original state-average weights unchanged.

## Tight derivatives

The original paper requests 1e-12 Eh. The adapter requested 7e-13 Eh,
which Maria also enforced on the independently recomputed residual.
The internal Davidson test uses the linear combination of cached Hamiltonian
products. The final check applies the Hamiltonian again to the Ritz vectors.
These need not round identically.

| Seed | Last failure | Largest direct residual (Eh) | Completed displacements |
|---|---|---:|---:|
| 12345 | H0 y | 7.01524730e-13 | 5 |
| 1 | H0 x | 7.09950445e-13 | 2 |
| 2 | Center | 7.24313614e-13 | 0 |

Seed 12345 completed H0 x and passed both gradient comparisons and the
coupling comparison. The three aborted solves were within the paper's
threshold. This does not establish convergence of the remaining displacements.
Use a tighter internal target than the final direct residual threshold,
retain the 1e-12 Eh paper check and test the boundary case before rerunning
the three seeds. The nine-stage workflow remains a separate milestone.
