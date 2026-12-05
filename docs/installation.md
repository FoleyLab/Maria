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
