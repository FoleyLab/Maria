"""Internal boundary to the optional QED-CI and orbital kernels."""
import ctypes
from functools import lru_cache
from pathlib import Path


_SYMBOLS = ("get_graph", "get_roots", "getMemory2", "symmetric_eigenvalue_problem",
            "full_transformation_macroiteration")
_INSTALL = ("Build maria-qed-native from the matching Maria checkout with "
            "'python -m pip install --no-cache-dir ./native'. See docs/installation.md.")


def backend_path() -> Path:
    """Resolve only the companion package, never a library in the working directory."""
    try:
        import maria_qed_native
    except ModuleNotFoundError as exc:
        if exc.name != "maria_qed_native":
            raise
        raise ImportError(f"Maria's optional correlated backend is missing. {_INSTALL}") from exc
    if getattr(maria_qed_native, "ABI_VERSION", None) != 1:
        raise ImportError(f"Incompatible maria-qed-native ABI. {_INSTALL}")
    path = Path(maria_qed_native.__file__).resolve().with_name("cfunctions.so")
    if not path.is_file():
        raise ImportError(f"Missing native library at {path}. {_INSTALL}")
    return path


@lru_cache(maxsize=1)
def load_backend() -> ctypes.CDLL:
    """Load once per process and fail early for missing runtime libraries or symbols."""
    path = backend_path()
    try:
        lib = ctypes.CDLL(str(path))
        for symbol in _SYMBOLS:
            getattr(lib, symbol)
    except (OSError, AttributeError) as exc:
        raise ImportError(
            f"Cannot load {path}: {exc}. Check the BLAS and OpenMP runtimes. {_INSTALL}"
        ) from exc
    return lib
