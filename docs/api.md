# API reference

Import {class}`~maria.config.CQEDConfig` and {class}`~maria.calculator.CQEDCalculator`
from the top-level `maria` package.

## Correlated calculations

| Task | Entry point |
|---|---|
| Fixed-orbital states | {meth}`~maria.calculator.CQEDCalculator.fci` and {meth}`~maria.calculator.CQEDCalculator.casci` return {class}`maria.correlated.ci.QEDCIResults` |
| Optimized states | {meth}`~maria.calculator.CQEDCalculator.casscf` returns {class}`maria.correlated.casscf.QEDCASSCFResults`. Its `ci` property provides the same CI analysis in optimized orbitals. |
| State character | {meth}`maria.correlated.ci.QEDCIResults.one_rdm` accepts a photon index. {meth}`maria.correlated.ci.QEDCIResults.state_overlaps` compares two jobs. |
| Crossing search | {func}`maria.dynamics.mecp.casscf_mecp` returns {class}`maria.dynamics.mecp.MECPResult` with the final job and evaluated steps. |

See the [user guide](user_guide.md) for density conventions, phase
alignment, restart behavior and convergence checks.

## Modules

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   maria.config
   maria.calculator
   maria.analysis
   maria.scf
   maria.gradients
   maria.sapt
   maria.response
   maria.dynamics
   maria.utils
   maria.correlated
```
