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

## Optional correlated backend

The standard Maria installation works without a compiler. Developers working
on FCI, CASCI and CASSCF can install the companion package from the same
checkout. It supplies the CI and orbital kernels. The correlated calculator
methods are still under development.

On Apple Silicon, use Xcode Command Line Tools and the active Psi4 environment
with LP64 OpenBLAS, LAPACKE and LLVM OpenMP. From Maria's repository root run

```bash
conda install -c conda-forge openblas liblapacke llvm-openmp
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir ./native
MARIA_REQUIRE_NATIVE=1 python -m pytest -q tests/test_correlated_native.py
```

Use `-e ./native` for an editable build. Repeat the install after changing
C sources or headers, then restart Python. The wheel depends on runtime
libraries in the build environment. Rebuild locally if the prefix, architecture,
BLAS or OpenMP runtime changes. Set `MARIA_BUILD_PREFIX` explicitly when a
build frontend uses a temporary Python environment.

The Linux path expects Intel oneAPI `icx`, LP64 MKL and Intel OpenMP. Source
oneAPI's `setvars.sh` and check `MKLROOT` before installing `./native`. This
path awaits Linux validation. The optional Psi4-specific DPD C++ shim is
separate and is omitted from this build.
