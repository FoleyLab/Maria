---
orphan: true
---

# Bringing QED-CI into Maria before journal submission

**Proposed plan, pending numerical validation.** Start the two existing SCF/SAPT migrations now. Develop correlated methods separately on Maria main. Aim to submit with a versioned Maria reproduction route for each paper and a permanent record of the original calculation route. Keep the decision to switch each project independent. A package release alone does not establish that a particular result was reproduced.

## Baselines reviewed

| Repository | Revision | Role |
| --- | --- | --- |
| Maria main | `cfbbf04716f64933eae6eb571b8d31f104979911` | Integration base. See [development guidance](../development.md) and [reserved package](../../src/maria/correlated/__init__.py). |
| [Maria PR #4](https://github.com/FoleyLab/Maria/pull/4) | `08ff800ef82ec4a5f0f3b600e7dc87fa605cec2e` | Local checkout on `dvr`. Reviewed separately against main. |
| [mapol-chem/qed-ci](https://github.com/mapol-chem/qed-ci/tree/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a) | `864dc59bd1856c0e40be2f78ef8ccb3df2e6962a` | Upstream main and the gradient repository's recorded rerun commit. Local `rdm_study` at `beb9732` is separate research. |
| cqed-scf | `b84072b423390abeedb4fc0f0150024b7f1e8989` | Local comparison only. Its version string 0.1.0 does not uniquely identify the paper or campaign code. |
| sapt_demonstration_data | `741480264e07d08eb658446258f6a2f4bc94d3ca` | Supported targets 1–5. Uncommitted Result 6 data and other local files must be preserved separately. |
| qed_casscf_gradient_results | `7a24487caa7e1744d67033e78c989b081186e79e` | Includes the tight ethylene derivative check. |
| qcage | `a50018caa6de7365a192641a57e3e3a0386855c6` | Phase 2 campaign and accumulated surface rows. |

Freeze each preprint's exact corresponding data revision, original build instructions and inputs before changing the default. Recover missing source identities from logs, installed distribution hashes and archived environments where possible. Mark unknown identities explicitly. Preserve the distinction between preprint, later rerun and submission snapshots. Record the actual imported package path and binary hash for every new run.

## Maria delivery sequence

Use separate reviews for the following steps. Capture upstream fixtures before changing the reference. Keep the native numerical kernels unchanged through the first comparison so discrepancies can be isolated.

| Step | Deliverable | Exit criterion |
| --- | --- | --- |
| 0. Baselines | Freeze upstream canonical decks, resolved controls and small reference outputs. Record separate SCF, transformed-integral, CI, optimizer and derivative checkpoints. Inventory source origins, contributor credits and license headers. | Clean upstream build reproduces selected fixtures. Resolve the metadata difference between upstream GPL-3.0-only and Maria GPL-3.0-or-later with maintainers before redistributing copied code. Retain notices and record the applicable terms for the combined distribution. |
| 1. Native support | Adapt upstream `tools/build_backend.py`, `setup.py`, manifest and loader. Package `ci_solver.c`, `orbital.c`, headers and BLAS interface under `maria.correlated._native`. Treat the optional Psi4 DPD C++ shim separately. | Core install, imports, docs and existing tests work without a compiler or correlated dependencies. Dedicated native jobs build editable, sdist and wheel installs, load the intended library and execute a small solve outside the checkout. |
| 2. Reference and configuration | Define one typed reference object and a private mapping to the inputs of `helper_PFCI.parseArrays`. Extract the solver entry point from the constructor that currently calls `helper_cqed_rhf`. | One Maria reference per geometry. Replaying the same arrays through both drivers agrees before switching to Maria-generated arrays. No production import of the upstream SCF helper. |
| 3. Fixed orbitals | Bring across graph/string tables, integral transformations, frozen-core constants, dense checks, Davidson, RDMs and state properties. Expose FCI and CASCI. | Compare LiH in both representations, water at zero coupling, full-active CASCI against FCI, and small dense against iterative calculations. Verify spin, root count, photon weights, dipoles and RDM traces. |
| 4. Orbital optimization | Bring across orbital rotations, sigma builds, trust-region solvers, augmented Hessian, convergence controls, symmetry, orbital import/export and restarts. Expose ground-state and state-averaged CASSCF. | Reproduce equal and unequal weights, zero-weight roots, Molpro fixtures, restart and capped-run behavior. Compare stationary solutions and residuals, including repeated starts. |
| 5. Derivatives | Port `nuclear_grad.py`, response solvers, effective densities and photon-frame terms. Expose state gradients and derivative couplings from a single optimized job. | Pass upstream numerical gradient/NAC tests, translation and near-degeneracy checks, then the tight ethylene check. Require converged SCF, CI, orbital and response stages for accepted derivatives. |
| 6. Research workflows and release | Expose documented access to CI vectors, RDMs, state character, orbitals, restart files and MECP optimization. Migrate paper drivers, canonical examples, API docs, citation, changes and installation recipes. | Pass the project checks below from clean environments. Archive exact source, builds, environments, comparison tables and release identifiers. |

### Build and support policy

Keep the existing Python 3.11/3.12 core test jobs. Maria metadata allows Python >=3.10, qcage uses 3.11, and upstream correlated packaging targets 3.12–3.13 with Numba, llvmlite and psutil. Start native validation on 3.12. Provide an explicit opt-in native build with documented dependencies and a clear error if requested compilation or loading fails. A Python extra can install dependencies but cannot by itself select a wheel build. Keep pure and native artifacts distinguishable and prevent cached pure wheels from satisfying a required native test.

Test Linux oneAPI/MKL with the paper's Psi4 1.9.1 first and Apple Silicon LP64 OpenBLAS/LAPACKE plus LLVM OpenMP with the documented Mac stack. Verify thread runtimes, index widths, symbol resolution and shim compatibility with the installed Psi4. Compare shim and fallback routes on a small case and measure memory before large runs. Skip native tests only in explicitly core-only jobs. Run the full Maria suite on both builds, including SAPT, unrestricted, gradients, response and CIS. Avoid loading native libraries, mutating global Psi4 options or redirecting output on import. Isolate concurrent jobs in separate processes.

### Proposed user contract

Keep Maria's `CQEDConfig` as the only source of geometry charge/multiplicity, reference, functional, dispersion policy, Psi4 options, density fitting, lambda, omega and output settings. Add typed method options for active space, roots, photon cutoff, representation, spin targeting, weights, solver controls and restarts. Resolve them once and include effective values in results. Reuse upstream validation internally. Keep legacy dictionaries in a transitional adapter with explicit diagnostics for ignored or conflicting keys. Preserve historical weight padding only there.

Illustrative target API, unavailable today. Assume a neutral singlet geometry with an explicit charge/multiplicity line in a fixed C1 frame and a suitable two-electron active space.

```python
from maria import CQEDCalculator, CQEDConfig

config = CQEDConfig(
    lambda_vector=(0.0, 0.0, 0.05), omega=0.1,
    psi4_options={"basis": "sto-3g", "scf_type": "pk"},
    reference="rhf", functional=None, density_fitting=False,
    charge=0, multiplicity=1, dispersion_policy="none",
)
calc = CQEDCalculator(config=config)
space = dict(active_electrons=2, active_orbitals=2, nroots=2, n_photon=1)
fci = calc.fci(geometry, nroots=2, n_photon=1)
casci = calc.casci(geometry, **space)
sa = calc.casscf(geometry, **space, state_weights=(0.5, 0.5))
energy = sa.energies[0]
gradient = sa.gradient(state=0)
coupling = sa.derivative_coupling(0, 1, form="full")
energy0, gradient0 = calc.casscf_energy_and_gradient(geometry, **space, state=0,
                                                    state_weights=(0.5, 0.5))
```

The last line is a standalone convenience call. Use the retained job for multiple properties without reoptimizing. Return absolute per-root energies in Eh, weighted energy separately, zero-based state labels, normalized weights, gradients shaped (natom, 3) in Eh/Bohr and convergence records. Distinguish ETF and full couplings in Bohr⁻¹ from the energy-scaled vector in Eh/Bohr. Preserve the upstream state order and phase convention. Retain failed-run diagnostics and block ordinary energy/gradient consumption after failure. Keep large arrays opt-in for serialization.

Leave `energy()`, `energy_and_gradient()`, `cis()`, SAPT and their return types intact. Do not replace Maria CIS with upstream dense CIS. Audit upstream CIS-dependent natural-orbital guesses separately. Follow [upstream method limits](https://github.com/mapol-chem/qed-ci/blob/864dc59bd1856c0e40be2f78ef8ccb3df2e6962a/docs/methods.md). Require RHF singlet references, validate active electron and orbital bounds, root dimension and weights, and reject unsupported representation pairs. Dense FCI/CASCI requires a one-photon cutoff, CASSCF requires iterative CI. Preserve zero-photon DSE-only calculations including omega zero. No unrestricted or KS correlated reference, FCI/CASCI analytic gradient, distributed backend or automatic correlated dynamics in this release.

### Reference and physics checks

1. Use [the calculator SCF path](../../src/maria/calculator.py) for both representations. For coherent QED-RHF use the physical coupling. For canonical RHF plus number states run [Maria's restricted driver](../../src/maria/scf/restricted.py) to convergence with zero SCF coupling and keep the physical coupling for the CI operators. Psi4 supplies the initial guess. Preserve Maria's final orbital ordering and signs in the wavefunction and every MO transform. Use the same molecule, AO ordering and origin throughout. Validate any supplied reference against geometry, basis, options, occupation and coupling. Own copies of mutable Psi4 arrays and protect the SCF state from orbital optimization.
2. Map `energy_psi4`, `energy_scf`, `coefficients`, one-spin `density`, `F`, `wfn`, `mints`, occupations and nuclear terms. Expose missing kinetic, potential, Cartesian dipole, PF quadrupole and one-energy terms with the upstream definitions. Check overlap orthogonality, electron count, occupied projector, Fock occupied–virtual residual and transformed integrals after orbital alignment. Avoid comparing raw MO signs.
3. In the coherent basis use **`d_exp_el`**, since Maria's `d_exp` includes nuclei. With electronic projection x, the scaled one-body term is −x d_AO and the constant x²/2. For number states use +d_nuc d_AO, d_nuc²/2 and the upstream displacement −d_nuc. Check the MO transform, off-axis quadrupole terms and two-electron DSE exactly once. Test a displaced polar molecule with nonzero nuclear projection. Preserve the finite-photon representation dependence.
4. Distinguish DF for a Psi4 guess, DF for converged SCF and correlated integral approximations. Maria's `density_fitting=True` forces DF. Start with explicit PK and no DF guess for paper parity. Compare λ=0 including photon replicas, finite λ, multiple cutoffs, DSE-only and coupling switches individually. Preserve explicit frame controls and test translation with the original protocol.
5. Compare gradients to central differences of the same tracked state at multiple step sizes. For couplings use independent overlap/finite-difference checks, phase alignment and near-degenerate subspace or branching-plane invariants. Never divide by a vanishing gap to validate the scaled vector. Reuse upstream `test_helperPFCI.py`, `test_unequal_weight_sa_vs_molpro.py`, `test_orbital_restart.py`, numerical and solver tests.

## Interaction with PR #4

The 24-file diff adds `hessian()` and `frequency()` immediately before response methods, changes restricted gradient timing output to `output.echo`, adds projector selection flags with previous defaults, and introduces vibrations, tests, docs and examples. It leaves config, SCF, SAPT, correlated code and packaging untouched. Merge independently in either order. Put new methods in a separate calculator section, rebase once and run `test_fd_hessian.py`, `test_frequency.py`, `test_vibrational_analysis.py`, `test_cartesian_projection.py` and restricted gradient tests together after integration.

The DVR callable already accepts Cartesian Bohr coordinates and returns scalar Eh. A later example could sample a tracked correlated state on a stationary surface with an explicit frame. Current finite-difference Hessians call the existing SCF gradient path. Correlated frequencies require separate state-following and gradient work.

## Common reproducibility protocol

Keep three independently testable routes for the papers. First, rebuild figures and tables from immutable committed records with the existing analysis environment, `make check` and `make figures` in a disposable checkout. Second, retain the pinned original compute environment. Third, run a Maria environment into a separate output root and compare keyed numerical records. Never redirect the original raw-data paths to new results. Version the comparison code and publish its report.

* Use matched hardware, Psi4, BLAS, threads, seeds, grids, geometry, thresholds and input hashes first. Change the engine alone, then vary platforms. Record resolved settings, exact releases and SHAs, build flags, native hashes, command, exit status, convergence, peak memory and runtime. Archive failures and omissions.
* Before full runs, set per-observable pass criteria from the existing tests, published precision and repeated controls. For deterministic small fixtures, proposed initial investigation triggers are 10⁻⁸ Eh per energy/component and 10⁻⁶ Eh/Bohr per gradient component. These are planning values. Tighten for small cavity shifts, gaps and published residual bounds. Establish separate criteria for finite differences, near crossings, platform variation and timing. Preserve stricter existing tests.
* Match rows by physical input and state identity. Reject missing, duplicate, nonfinite or unconverged values. Report maximum absolute deviations, responsible rows, units, any changed rounded manuscript values and the disposition of each difference. Check derived differences and fitted quantities directly. A changed scientific conclusion requires investigation, a documented rerun of affected results and updated text, figures and supplement.
* For each manuscript table or panel, record original dataset ID, generating software, Maria reproduction ID, coverage, agreement and exceptions. Update README, REPRODUCIBILITY, environments, commands, validators, Methods, software citations, data/code availability and preprint change notes together. Archive release tags and DOI links when issued. Cite the actual generating code alongside Maria for historical results. Label partial checks explicitly.

## SAPT implementation paper

**Low interface risk, moderate provenance work.** The supported scripts already use the facade. The local predecessor's SAPT driver forms electronic dipoles from occupied orbitals explicitly, while Maria calls `ao_density(...).expectation`. Check the density factor and cavity components numerically. This migration can start with a pinned core-only Maria build.

1. Preserve the Python 3.13, Psi4 1.11, cqed-scf 0.1.0 and separately built Hilbert `5eb7104742ac1bd096a3d7abf062a02858e5d77b` recipe. Add a parallel Maria environment pinned by immutable revision or artifact hash. Check same-environment availability before changing Psi4. Leave `environment-analysis.yml` independent.
2. Change imports in Result 1's two `cqed-scf_*.py` drivers, Result 2's four DFT/SAPT drivers, Result 3's benchmark worker and version probe, Result 4's three QED-SAPT drivers and Result 5's translation script. Preserve filenames or update every invoking command. Add isolated rerun and comparison targets. Keep original version assertions in `scripts/validate_repository.py` for historical records. Add engine name, distribution, version and revision fields for Maria, since both packages currently report 0.1.0.
3. Run near-equilibrium and long-range checks before complete production scans. Recheck the final submission pin with Maria's `test_qedsapt0_driver.py` and `test_dse_df.py`.

| Result | Required evidence |
| --- | --- |
| 1. Water dimer | Compare λ=0 full ERI and DF separately against their historical curves and conventional Psi4 components. Preserve S² exchange and the six-term total without delta HF. |
| 2. Water in a cavity | Compare cavity-free and finite-coupling DFT dimer and both ghost monomers, counterpoise energy, SAPT components, cavity shifts and units. Preserve post-SCF dispersion and monomer COM. Retain Hilbert reference records. |
| 3. Water–methylamine performance | Preserve original measurements and hardware attribution. For Maria performance claims repeat the basis series in fresh subprocesses with matching timer boundaries, repeats, thread counts, RSS accounting and dense failure limits. Use a new JSONL file. Never resume into old timings. |
| 4. Benzene slip | Compare the slip grid, minima, six components and Disp20 standard + cross + cavity partition. Check that cross is counted once. |
| 5. Translation | Repeat both origins, both monomer frames and both backends. Compare the observed frame dependence as well as the invariant quantities. |
| 6. Water–benzene | Outside current Makefile figures. Preserve local raw edits and untracked work. If included for submission, freeze the inputs separately, migrate the two QED DFT/SAPT drivers, inventory CP/no-CP and external CCSD/DLPNO data and add a validated target before claiming coverage. |

## Gradient paper

**Highest risk and longest dependency chain.** The recorded upstream main reruns are the primary comparator. Preserve the original paper-code commit `f7d48c3968b89d779a472cc9feef96abde0a8de4`, the printed LiH geometry exception and ethylene `steps.csv` history. The old ethylene provenance header hashed a fixed path. Hash the loaded modules and library instead.

1. Add an explicit engine choice to `scripts/rerun.py`, Makefile, environment setup, Python workers, shell launches and Snakemake stages. Retain `scripts/build_qedci_linux.sh`, `QEDCI_SRC` and `QEDCI_PYTHON` for the legacy route only. Run the Maria route without the legacy checkout on the import path. Ensure the copied rerun trees include any adapter and each subprocess reports the selected engine. Keep PySCF separate and retain Molpro references.
2. Inventory runtime dependencies before rewriting drivers. Map `PFHamiltonianGenerator`, `nuclear_grad.compute_grad`, `total_gradient`, `eigenvals`, `h_vector`/`h0`, `CIeigs`, `CIvecs`, string indexing, low-level one/two-RDM builders, direct RHF helpers and `MECPOptimizer` to tested Maria calls. Preserve array ordering, spin sums, phases, root tracking and restart conventions. Use a paper-local adapter for log/CSV compatibility. Do not expose raw ABI details as general calculator options. Check every parser against structured outputs.
3. Preserve `QED_SCF_GUESS_DF=0`, true-energy acceptance where used, D2h projection per leg, tight and stock tolerances, seed 12345 plus replicates 1 and 2 and single-thread validation/LiH runs. Retain the unseeded 4–8-thread ethylene protocol and distinct seeded audits. Record resolved equivalents, including zero-weight roots and the zero-photon, nonzero-lambda DSE model.
4. Use one water derivative, LiH partner and stored-orbital ethylene point as early tests. Then run the following gates in separate directories.

| Gate | Full scope and checks |
| --- | --- |
| Result 1 | All 129 validation runs. Compare analytic versus numerical gradients and couplings, equal and unequal weights, translation, λ=0, PySCF and saved Molpro comparisons. Inspect seed bounds. |
| Result 2 | All 66 LiH runs. Check resonance, FCI partner and photon fractions, optimized PICI geometry, gaps, cone, branching-plane invariants, CSV/XYZ and rounded bounds across seeds. Retain the original geometry provenance. |
| Result 3 replay | Run the 63 stored-orbital ethylene single points and separately port and run `python/calculations/derivative_check/run.sh`. Check state assignments, gradients, scaled coupling, active orbitals, symmetry and competing solutions. |
| Result 3 end to end | Run the nine-stage Snakemake workflow from primary inputs before claiming full regeneration. Compare stage products, starts, MECP branches, derived tables and paper claims. Same-solution energy variation around 10⁻⁸–10⁻⁷ Eh is documented for ethylene. Review branch changes individually. |

The existing rerunner's zero exit code means completion. Its CSV report does not enforce numerical agreement, and workflow mode lacks a raw-data comparison. Add explicit pass/fail checks and a reviewed exception ledger. Budget separately for the full workflow, historically about a day on 32 cores per the rerunner. If only restart replay passes by submission, retain the upstream full workflow as the authoritative route and describe exactly which results Maria reproduced.

## qcage forward workflow

**Small code entry point, substantial dataset risk.** The inspected local store contains 941 JSON files (465 wb97x-d, 408 qed-sapt0, 68 sapt0). These are files, not counts of completed assignments. The grouping key in `src/qcage/store.py` includes scientific settings such as integral backend but lacks an engine revision. A mixed store could hide provenance or produce duplicate conflicts.

1. Use a maintainer change separate from the operator campaign. Preserve claims, assignments, archived curves, historical rows and run IDs. Snapshot current status and manifests. Keep ongoing batches on their recorded environment until a documented boundary. No campaign job or claim change is required for this review.
2. Replace the lazy loader in `src/qcage/compute/interaction_energy.py` with a lazy Maria factory using `CQEDConfig` and `CQEDCalculator(config=...)`. Cover CP, no-CP and `compute_qed_sapt0`. Keep Psi4-only and Hilbert QED-CCSD routes independent, including Hilbert's λ/√(2ω) conversion. Keep import isolation for analysis, CLI, tools and dry runs. Fail clearly if the selected engine is missing. Avoid automatic fallback.
3. Pin a core Maria build in the Python 3.11 environment. Retain ω=0.06615, campaign λ magnitude 0.05, original raw vectors, frames, grids (75/302, no pruning), convergence, units and quiet behavior. Check ωB97X-D post-SCF correction exactly once, RHF/DF SAPT, jun-cc-pVDZ, monomer COM, matched cavity-free rows and existing placeholder fields. Keep the historical 627.509 conversion for comparisons.
4. Record effective SCF settings separately from the SAPT integral backend. The qcage helper passes a DF SCF option even for full ERI while toggling the density-fitting flag. Check the actual monomer settings before interpreting a dense control. Add engine, revision, environment ID and protocol ID to manifests and a versioned store namespace. Treat missing historical provenance as unknown where necessary. Keep validation output outside production discovery. Require explicit selection in aggregation, status and resume logic. Test legacy reads, missing metadata, duplicate detection and rejecting unintended mixed comparisons.
5. Update `test_cqed_config_contract.py`, `test_lazy_cqed_import.py`, workflow integration tests, fake calculators, import guards and provenance tests. Require installed Maria in the integration job so the old import skip cannot give a false pass. Validate in a separate maintainer pilot after campaign authorization. Sample hydrogen-bonded, dispersion and mixed dimers, CP/no-CP, λ=0 controls and each polarization. Compare individual energies, six SAPT terms, interaction shifts, fitted curves and orientation averages. Include a Hilbert and a Psi4-only smoke check.
6. Update README, environment, agent instructions, Phase 2 templates and operator preflight together. Replace rolling pulls with a pinned manifest. Switch at a batch boundary and keep paired references and orientations together. If parity holds, retain validated existing rows with explicit provenance. If drift is systematic, isolate the affected stratum and recompute complete matched sets before pooling. Roll back by selecting the frozen environment and store.

## Submission decision

Start with the baseline manifests, SAPT water comparison, qcage contract tests and a small upstream CI fixture. The first correlated implementation milestone is LiH CASCI from a Maria reference. The last scientific gate is the ethylene workflow. Freeze a tested Maria release per project and repeat its critical checks if the pin moves. Publish links to immutable data and software snapshots, separate original and reproduced values and list known limitations. Keep any unvalidated route experimental until its comparison is complete.
