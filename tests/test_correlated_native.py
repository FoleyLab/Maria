"""Optional backend packaging, error handling and BLAS/LAPACK contracts."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from maria.correlated import _native


def test_import_is_lazy(tmp_path):
    subprocess.run([sys.executable, "-c", """
import sys
import maria
import maria.correlated
from maria.correlated import _native
assert 'maria_qed_native' not in sys.modules
assert _native.load_backend.cache_info().currsize == 0
"""], cwd=tmp_path, check=True)


def test_missing_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "maria_qed_native", None)
    with pytest.raises(ImportError, match="pip install"):
        _native.backend_path()


def test_invalid_install(monkeypatch, tmp_path):
    package = SimpleNamespace(__file__=str(tmp_path / "__init__.py"), ABI_VERSION=0)
    monkeypatch.setitem(sys.modules, "maria_qed_native", package)
    with pytest.raises(ImportError, match="ABI"):
        _native.backend_path()
    package.ABI_VERSION = 1
    with pytest.raises(ImportError, match="Missing native library"):
        _native.backend_path()
    (tmp_path / "cfunctions.so").touch()
    monkeypatch.setattr(_native.ctypes, "CDLL", lambda path: SimpleNamespace())
    with pytest.raises(ImportError, match="get_graph"):
        _native.load_backend.__wrapped__()


@pytest.fixture
def native_env():
    if (importlib.util.find_spec("maria_qed_native") is None
            and os.getenv("MARIA_REQUIRE_NATIVE") != "1"):
        pytest.skip("optional native package absent")
    return dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


@pytest.mark.parametrize("args", [[], ["--maria-reference"]], ids=["frozen", "maria"])
def test_lih_casci(native_env, tmp_path, args):
    script = Path(__file__).resolve().parents[1] / "benchmarks/correlated/replay_casci.py"
    subprocess.run([sys.executable, str(script), *args], cwd=tmp_path, env=native_env,
                   timeout=60, check=True)


@pytest.mark.parametrize("qr", ["0", "1"])
def test_lapack_eigenpairs(qr, tmp_path, native_env):
    # The C solver caches QED_DSYEV on its first invocation. Exercise both
    # drivers in isolated interpreters, outside the source tree.
    (tmp_path / "cfunctions.so").touch()
    subprocess.run([sys.executable, "-c", """
import ctypes
import numpy as np
from maria.correlated._native import load_backend

lib = load_backend()
assert load_backend() is lib
matrix = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
solve = lib.symmetric_eigenvalue_problem
solve.argtypes = [matrix, ctypes.c_int, matrix]
solve.restype = None
a = np.array([[3., -1., 0.5], [-1., 2., 1.], [0.5, 1., 4.]])
vectors, values = a.copy(), np.empty(3)
solve(vectors, len(values), values)
np.testing.assert_allclose(values, np.linalg.eigvalsh(a), atol=1e-12, rtol=0)
np.testing.assert_allclose(a @ vectors, vectors * values, atol=1e-12, rtol=0)
np.testing.assert_allclose(vectors.T @ vectors, np.eye(3), atol=1e-12, rtol=0)
"""], check=True, cwd=tmp_path, timeout=60,
                   env=dict(native_env, QED_DSYEV=qr))


def test_kernel_source_parity():
    """Require explicit review if the upstream kernel snapshot changes."""
    import hashlib

    kernels = Path(__file__).resolve().parents[1] / "native/kernels"
    expected = {
        "ci_solver.c": "1f1c1261cd612cf2cdc1fde053e8b35c4ccd4a4dae969ff817b10785f3ae29ac",
        "ci_solver.h": "49de3393c82c9eab564eec9ffec139564181f7c1aa4439376a1eaec6aa5ff01e",
        "orbital.c": "8c49d695e4af2d7e4cf6023eb3176cd51db8f9561e17bbc554be2adc4eb05fa3",
        "orbital.h": "e0dd88c6bf97a23a62f4c04011f76c1a1a2122bb88afc68ac0f3d2e8c37dc49d",
        "qed_blas.h": "afa8b028fd412b06dc42d50ad072e43ddddb2dd55d1741b4d29c38a1b60c2c4f",
    }
    for name, digest in expected.items():
        assert hashlib.sha256((kernels / name).read_bytes()).hexdigest() == digest
