# Two-photon absorption by a sum over states

Maria's two-photon absorption (TPA) example honors Maria Göppert Mayer.
It computes degenerate, single-beam electric-dipole absorption from electronic
or polaritonic eigenstates. The solver supplies energies and dipole matrices.
The spectroscopy module uses NumPy and SciPy and has no solver-specific inputs.

## Cavity-free para-nitroaniline

Run [pna_tpa.py](../../examples/qed-cis/pna_tpa.py) from the repository root.

~~~bash
python examples/qed-cis/pna_tpa.py
~~~

The script places the amino donor and nitro acceptor along the x axis of
an idealized planar geometry. With zero coupling and `n_photon=0`, the
restricted HF calculation reduces to ordinary singlet CIS. The small STO-3G
basis makes it practical to retain all 721 roots, including the ground state.
The first transition with $f_x=(2/3)\Delta E_f|\mu^x_{0f}|^2>0.1$ is root 4
at 7.1298 eV. The probe photon energy is 3.5649 eV.

| Retained states | Linear strength (a.u.) | Linear peak (GM) |
| ---: | ---: | ---: |
| Ground and final only | 572.38 | 21.32 |
| 10 | 1129.90 | 42.09 |
| 20 | 751.23 | 27.98 |
| 50 | 773.37 | 28.81 |
| 100 | 798.06 | 29.73 |
| 200 | 807.07 | 30.06 |
| 721 | 806.29 | 30.03 |

These values use a 0.1 eV Lorentzian FWHM in total excitation energy.
The final state stays fixed as the sum grows. Amplitudes interfere before
squaring, so additional states can reduce the strength. Convergence here is
within the chosen CIS space. CIS omits genuine double excitations, and this
geometry and basis are intended for teaching. A quantitative assignment of
charge-transfer character would require electronic-state analysis and basis
checks. Solvent effects are also significant in
[pNA measurements](https://www.sciencedirect.com/science/article/abs/pii/S0143720814003623).

### Independent PySCF regression

The [reference generator](../../tests/reference/response/pna_tpa_pyscf.py)
reads only the coordinates from the example. With PySCF installed, run

~~~bash
python tests/reference/response/pna_tpa_pyscf.py
~~~

PySCF computes its own RHF orbitals, dipole integrals and singlet
[TDA matrix A](https://pyscf.org/pyscf_api_docs/pyscf.tdscf.html).
At zero coupling the HF singlet TDA matrix is the molecular CIS Hamiltonian
in the singles space. This equivalence concerns the electronic Hamiltonian.
The reference evaluates the same truncated CIS dipole model as Maria.

Instead of summing over eigenstates, the generator solves
$(A-\omega_f I)X_\alpha=\sqrt{2}\,\mu^\alpha_{ov}$ for three response
vectors. Contracting their transition densities with the final CIS state
and the dipole integrals gives the two time orderings after symmetrization.
Numerical angular integration of linear and circular probe intensities
independently checks the rotational invariants.

The [PySCF 2.14.0 values](../../tests/data/pna_tpa_pyscf.json) give
806.29459 and 814.19876 a.u., or 30.03171 and 30.32611 GM for linear
and circular probes. The regression reads the stored values without
requiring PySCF. The comparison checks the full sum and the specified
linewidth convention. It does not assess the error of CIS relative to
correlated methods or experiment.

## Cavity-dressed pNA final states

~~~bash
python examples/qed-cis/pna_tpa.py --cavity --csv pna.csv
~~~

The example tunes an x-polarized cavity mode to the **full molecular
excitation** (7.129818 eV). The two incident photons each supply half the
relevant dressed excitation energy. The example uses direct QED-CIS on
CQED-RHF orbitals, $\lambda_x=0.005$ a.u., and a fixed x-polarized
molecular dipole probe. These are illustrative couplings and intrinsic
transition strengths. No cavity transmission or local-field correction is
included.

At zero coupling, retaining the one-photon block puts a photon state
exactly on top of the target molecular state. Individual eigenvectors can
rotate within that degenerate space. The example sums the two **intensities**
and checks against the photon-free calculation for x, isotropic linear and
isotropic circular probes. The x-polarized molecular peak is 168.1824 GM,
while the isotropic linear peak is 30.0317 GM.

At finite coupling, `polariton_indices()` selects the two roots carrying
the most reference one-photon weight, ordered by energy. Together they carry
over 99% of this weight. A nearby molecular root lies between them. The
example checks their combined weight and evaluates every gap relative to
the dressed ground state. Both the intermediate states and the final states
come from the same diagonalization at each photon cutoff.

| Highest photon number | LP gap (eV) | UP gap (eV) | LP x peak (GM) | UP x peak (GM) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7.046826 | 7.210843 | 81.43271 | 86.62623 |
| 2 | 7.043860 | 7.208378 | 78.67619 | 89.39109 |
| 3 | 7.043858 | 7.208376 | 78.67431 | 89.39298 |

Each space contains $721(n_{\max}+1)$ states. The final two cutoffs agree
within $10^{-5}$ eV and 0.01 GM **per branch**. The near cancellation of
changes in the summed intensity would hide the error at one photon. These
tolerances apply to this example and require reassessment at stronger coupling.

`tpa.peak_cross_sections([1, 0, 0])` gives the isolated line heights in the
table. The optional CSV sums the overlapping Lorentzians on a common probe
energy grid via `tpa.spectrum`. It includes just the selected molecular
line or LP/UP pair as final states. Other final states would contribute
additional lines to a full spectrum.

## Using the API

Given a configured `CQEDCalculator` and the geometry from the example,

~~~python
import numpy as np
from maria.spectroscopy import compute_tpa_sos

states = calc.cis(
    geometry, n_photon=0, solver="dense", nroots=None,
    compute_state_dipoles=True, print_results=False,
)
tpa = compute_tpa_sos(
    states.excitation_energies, states.state_dipoles,
    final_states=[4], fwhm_au=0.1 / 27.211386,
    lineshape="lorentzian", return_contributions=True,
)
print(tpa.sigma_linear_gm, tpa.sigma_circular_gm)
grid = np.linspace(0.10, 0.16, 301)  # incident photon energy in Hartree
isotropic = tpa.spectrum(grid, polarization="linear")
along_x = tpa.spectrum(grid, polarization=[1, 0, 0])
~~~

- Supply a unique ground state at index zero and energies in Hartree.
  A common energy offset cancels. Both `excitation_energies` and
  `total_energies` work.
- Supply Hermitian dipoles of shape `(3, N, N)` in atomic units, in the same
  eigenbasis and phase convention. The diagonal contains permanent moments.
  The existing `transition_dipoles` array only covers transitions from the
  ground state and cannot supply the full sum.
- `final_states` selects output rows in the requested order. It defaults to
  every excited state. Every supplied state participates in the intermediate
  sum. To truncate, subset both dipole axes and energies together.
- `contributions[i, k]` is the complex tensor from intermediate $k$ for
  `final_states[i]`. Summing over $k$ gives `transition_tensors[i]`.
  Enable this only when needed because storage scales as $9N_f N$.
- The peak arrays describe individual lines. `spectrum` sums broadened
  sticks with their resonant tensors and photon-energy prefactors held fixed.
  This approximation does not evaluate a frequency-dependent resolvent
  across the bandwidth of each line.

## Dipole operator in QED-CIS

For real singlet CIS states, let $c^p_n$ and $t^p_n$ be the reference
coefficient and occupied-by-virtual amplitudes in photon sector $n$.
For one Cartesian component $m$ in the molecular orbital basis,

$$
\mu_{pq} = \mu_{\rm SCF}\delta_{pq} +
\sum_n \left[
\sqrt{2}\left(c^p_n\, m_{ov}:t^q_n+c^q_n\,m_{ov}:t^p_n\right)
+ t^p_n:(t^q_n m_{vv}-m_{oo}t^q_n)
\right].
$$

The colon denotes the elementwise inner product. The molecular dipole acts
as the identity in photon space, so both states have the same $n$ in each
term. The SCF constant includes the nuclear dipole. The default calculation
uses only the ground bra and omits this constant as before. The opt-in
`state_dipoles` array restores it on every diagonal and uses all bras from
one diagonalization. Both dense and Davidson solvers support this option.

## Degenerate transition tensor

Write $\Delta E_k=E_k-E_0$ and $\omega_f=\Delta E_f/2$ in atomic units.
Here $\omega_f$ is the probe photon energy. The cavity mode energy is a
separate parameter in `CQEDConfig`. Center the molecular dipole on the
actual ground state (the ground polariton for dressed states),

$$
\bar\mu^\alpha_{ij}=\mu^\alpha_{ij}-\mu^\alpha_{00}\delta_{ij}.
$$

Maria uses the $0f$ ordering with both photon permutations,

$$
S^{0f}_{\alpha\beta} =
\sum_{k\ne 0}
\frac{\bar\mu^\alpha_{0k}\bar\mu^\beta_{kf}
     +\bar\mu^\beta_{0k}\bar\mu^\alpha_{kf}}
{\Delta E_k-\omega_f-i\gamma}.
$$

At resonance with $\gamma=0$, combining the original $k=0$ and $k=f$
terms gives the centered $k=f$ term exactly. With only these states,

$$
S^{0f}_{\alpha\beta} =
\frac{\mu^\alpha_{0f}\Delta\mu_f^\beta+
      \mu^\beta_{0f}\Delta\mu_f^\alpha}{\omega_f},
\qquad \Delta\mu_f=\mu_{ff}-\mu_{00}.
$$

For finite `damping_au` ($\gamma$ in Hartree), centering **before**
damping defines a phenomenological, origin-independent prescription.
Adding a constant times the identity to each dipole leaves it unchanged.
An undamped intermediate within $10^{-12}$ Hartree of resonance raises an
error. Near a real intermediate resonance sequential absorption may matter.
A finite damping value alone cannot distinguish the two processes.

## Polarization

For the symmetric tensor set $A=|\mathrm{Tr}\, S|^2$ and
$B=\sum_{\alpha\beta}|S_{\alpha\beta}|^2$. The isotropic strengths are

$$
\delta_{\rm lin}=(A+2B)/15,\qquad
\delta_{\rm circ}=(3B-A)/15,\qquad
\Omega=\delta_{\rm circ}/\delta_{\rm lin}.
$$

The ratio is undefined (`NaN`) for a dark line. A sole $S_{xx}$ component
gives $2/3$, an isotropic tensor gives zero, and a nonzero traceless tensor
gives $3/2$. For a fixed real unit probe polarization $\mathbf e$ use
$|\mathbf e^T S\mathbf e|^2$. Averaging a single dressed tensor assumes
rigid rotation of the molecule and cavity together. For molecules rotating
inside a fixed polarized cavity, recompute the states at each orientation.

## From strengths to Göppert-Mayer units

Following the symmetrized single-beam convention of
[Beerepoot et al., PCCP (2015), section 2](https://doi.org/10.1039/C5CP03241E),
use a prefactor of $4\pi^3$ with the two permutations above.
With $a_0$ in cm, $c$ in cm/s and $\alpha$ the fine-structure constant,

$$
\sigma^{\rm peak}_{f,\rm GM}
=10^{50}\frac{4\pi^3\alpha a_0^5}{c}
\,\omega_f^2 g(0)\delta_f
\approx 0.01252737\,\omega_f^2 g(0)\delta_f.
$$

Here $a_0^5/c$ has units of $\mathrm{cm^4\,s}$ and
$1\,\mathrm{GM}=10^{-50}\,\mathrm{cm^4\,s\,photon^{-1}}$.
Use numerical atomic units for $\omega_f$, $\delta_f$ and $g$.
In particular, substituting the full excitation energy for the probe
energy would increase the peak by a factor of four.

For detuning $x=2\omega-\Delta E_f$ and `fwhm_au` $=\Gamma$ in Hartree,

$$
g_L(x)=\frac{2}{\pi\Gamma[1+(2x/\Gamma)^2]},\qquad
g_G(x)=\frac{2\sqrt{\ln 2}}{\sqrt{\pi}\Gamma}
       \exp[-4\ln 2\,(x/\Gamma)^2].
$$

Both integrate to one over total energy and have units of inverse Hartree.
On a probe-energy axis the FWHM is $\Gamma/2$. The final linewidth is
independent of intermediate damping. The default is a Lorentzian with
$\Gamma=0.003675$ Hartree (about 0.1 eV).

## Parametrized QED in a finite electronic basis

The [pNA notebook](../../examples/pqed/pna_pqed_tpa.ipynb) runs both
models and plots their selected-line spectra and difference. Start from
cavity-free molecular eigenstates as in the example above. For example,
use the lowest 100 states and tune the x mode to the fourth excited root.

~~~python
from maria.models import PQEDModel

model = PQEDModel(
    states.excitation_energies[:100], states.state_dipoles[:, :100, :100],
    lambda_vector=(0.005, 0.0, 0.0), omega=states.excitation_energies[4],
    n_photon=2,
)
dressed = model.kernel()
pair = dressed.polariton_indices()
print(dressed.reference_weights[pair, 1])
tpa = compute_tpa_sos(
    dressed.excitation_energies, dressed.state_dipoles,
    final_states=pair, fwhm_au=0.1 / 27.211386,
)
print(tpa.peak_cross_sections([1, 0, 0]))
~~~

The product basis is photon-major with electronic state zero first in
each photon block. In atomic units, omit the common mode zero-point energy
and define $D=\boldsymbol\lambda\cdot(\boldsymbol\mu-\boldsymbol\mu_{00}I)$
using the input electronic ground state. Set `center=False` for the
undisplaced Fock basis. With diagonal electronic energies $E$ the blocks are

$$
H_{n,n}=E+n\omega_c I+V_{\rm DSE},\qquad
H_{n,n+1}=-\sqrt{(n+1)\omega_c/2}\,D.
$$

The reverse hopping is the Hermitian adjoint. For an electronic projector
$P$, the default DSE is $(PDP)^2/2$. A separately computed
$PD^2P/2$ includes paths through excluded states and can be supplied as
`dse_matrix` in Hartree. It must already include the coupling, displacement
and factor of one half. At zero coupling it must vanish. For a larger
electronic model in the same basis, taking its DSE submatrix implements
this projection within that larger space.

The dressed probe operator is $U^\dagger(I\otimes\mu_\alpha)U$ using
the original molecular dipoles. The SOS step centers this operator on the
dressed ground state. At zero coupling photon number is conserved, and
summed intensities in a degenerate final manifold recover the molecular
line. At finite coupling, even the full singlet CIS input keeps cavity-free
orbitals and omits dipole paths outside CIS. Direct QED-CIS uses relaxed
CQED-RHF orbitals and orbital-level DSE terms. Converge the electronic
basis, photon cutoff and intermediate sum separately before comparing them.

