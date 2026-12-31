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
python -m pip install -e .
```

`environment.yml` selects Python 3.10–3.13 and installs Psi4, NumPy, SciPy,
opt-einsum, pytest and PyYAML from conda-forge.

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

Maria 0.2.0 ships with `maria-qed-native` 0.1.0. The two packages have
separate version numbers. Build both from the same Git revision.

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

The x86-64 Linux build requires Intel oneAPI with `icx`, LP64 MKL and Intel
OpenMP. GCC is not supported. After installing the Python package above,
run these commands from the repository root in the same environment.

```bash
source /opt/intel/oneapi/setvars.sh    # adjust to your oneAPI location
command -v icx
test -f "$MKLROOT/include/mkl.h"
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
- The OH radical has near-degenerate π states. Earlier Linux runs showed
  sensitivity to the SCF guess. The OH/PBE0 tests now select SADNO on
  Psi4 1.11. To include the slow Hilbert comparisons, run
  `python -m pytest -q tests/test_uks_matches_psi4_reference.py`.
- The optional Psi4-specific DPD C++ shim is separate and is omitted from this
  build on all platforms.
