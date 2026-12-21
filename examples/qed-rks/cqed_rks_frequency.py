"""How does a z-polarized cavity change the H2 stretch curvature?

Run python examples/qed-rks/cqed_rks_frequency.py from the repository root.
Requires Maria and Psi4. Prints a comparison table, no output files.
"""

from maria import CQEDCalculator, CQEDConfig

geometry = """
0 1
H 0 0 -0.7
H 0 0  0.7
units bohr
no_com
no_reorient
symmetry c1
"""

options = {"basis": "cc-pVDZ", "scf_type": "pk",
           "e_convergence": 1e-10, "d_convergence": 1e-9}
config = CQEDConfig(
    lambda_vector=(0., 0., 0.), omega=0.1, psi4_options=options,
    reference="rks", functional="PBE0", charge=0, multiplicity=1,
    dispersion_policy="none", quiet=True,
)

# Keep orientation fixed and exclude rotations for both calculations.
# These local curvatures at a common bond length are not relaxed frequencies.
print("lambda_z (au)    energy (Eh)   omega (au)   stretch (cm^-1)")
for settings in (config, config.copy_with(lambda_vector=(0., 0., .05))):
    calc = CQEDCalculator(config=settings)
    energy, result = calc.frequency(geometry, project_rot=True, return_wfn=True)
    k, = result.vibrational_indices
    omega = result.frequency_analysis["omega"].data[k]
    nu_bar = result.frequency_analysis["nu_bar"].data[k]
    print(f"{settings.lambda_vector[2]:13.3f} {energy:14.9f} {omega:12.7f} {nu_bar:16.3f}")
