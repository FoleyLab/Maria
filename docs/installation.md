# Installation

Maria needs Python 3.10 or newer and Psi4 1.9 or newer. Psi4 is distributed
through conda-forge and is not available from PyPI, so install it with conda,
mamba, or micromamba first.

## Conda environment (recommended)

```bash
git clone https://github.com/FoleyLab/Maria.git
cd Maria
conda env create -f environment.yml
conda activate maria
pip install -e .
```

`environment.yml` installs Psi4, NumPy, SciPy, opt-einsum, and pytest from
conda-forge.

## Existing Psi4 environment

If you already have an environment with Psi4:

```bash
pip install -e .            # Maria and its pip dependencies
pip install -e ".[test]"    # also installs pytest
pip install -e ".[docs]"    # also installs Sphinx for building these docs
```

The PyPI distribution name is `maria-qed`; the import name is `maria`.

## Checking the installation

```bash
python -c "import maria; print(maria.__version__)"
pytest -m "not slow"
```

The fast test suite takes a few minutes on a laptop. See {doc}`development`
for the full suite.

(optional-correlated-backend)=
## Optional correlated backend

The standard Maria installation works without a compiler. QED-FCI, QED-CASCI
and QED-CASSCF require the companion package from the same checkout. It supplies
the CI and orbital kernels.

### macOS (Apple Silicon)

Use Xcode Command Line Tools and the active Psi4 environment
with LP64 OpenBLAS, LAPACKE and LLVM OpenMP. From Maria's repository root run

```bash
conda install -c conda-forge openblas liblapacke llvm-openmp
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir ./native
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_*.py
python examples/qed-ci/lih_fci_casci.py
```

### Linux

The Linux build requires Intel oneAPI with `icx`, LP64 MKL and Intel OpenMP.
GCC is not supported. Until the correlated backend is merged into `main`, clone
the `correlated` branch, because `main` has no `native/` directory.

```bash
git clone -b correlated https://github.com/FoleyLab/Maria.git
cd Maria
conda env create -f environment.yml
conda activate maria
pip install -e .

source /opt/intel/oneapi/setvars.sh    # adjust to your oneAPI location
echo "$MKLROOT"                        # must contain include/mkl.h
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir ./native

export OMP_NUM_THREADS=4
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_*.py
python examples/qed-ci/lih_fci_casci.py
```

The Intel runtime libraries are also needed every time the backend is used.
In each new shell, source `setvars.sh` again or add only the compiler runtime:

```bash
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/<version>/lib:$LD_LIBRARY_PATH
```

The second form relies on the Psi4 environment to supply MKL, as the
conda-forge environment above does. Without either, loading the backend fails
with `libsvml.so: cannot open shared object file`.

This path was validated in December 2026 on x86-64 Ubuntu 24.04 with Python
3.13, Psi4 1.11 and oneAPI 2024.1 and 2025.2. All correlated tests passed with
both compilers, as did an editable build with 2024.1.

### Editable builds and rebuilding

Use `-e ./native` for an editable build. Repeat the install after changing
C sources or headers, then restart Python. The wheel depends on runtime
libraries in the build environment. Rebuild locally if the prefix, architecture,
BLAS or OpenMP runtime changes. Set `MARIA_BUILD_PREFIX` explicitly when a
build frontend uses a temporary Python environment.

### Limitations

- The Linux library does not record the location of the Intel runtime, so it
  depends on `LD_LIBRARY_PATH` as described above.
- Linux has been tested only on the configuration listed above. Psi4 1.9.1,
  other distributions and non-x86-64 processors are untested. There is no
  continuous integration job for the Linux native build.
- Using every core can be slower for small systems. On a 32-core machine the
  correlated tests took about two minutes with the default thread count and
  under one minute with `OMP_NUM_THREADS=4`.
- Outside the correlated backend, the `x_only` and `general` OH radical cases
  of `test_canonical_qed_uks_matches_hilbert` in
  `tests/test_uks_matches_psi4_reference.py` failed on this Linux machine, on
  `main` as well. OH has near-degenerate π states, and the SCF can converge to a
  different solution from the stored reference. These tests are marked slow,
  so `pytest -m "not slow"` does not run them.
- The optional Psi4-specific DPD C++ shim is separate and is omitted from this
  build on all platforms.
