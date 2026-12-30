# Maria native kernels

This optional companion to `maria-qed` builds the QED-CI Davidson and
orbital transformation library. Install it from the same revision as Maria.
The Python drivers access the library through `maria.correlated._native`.

From this directory, in a conda environment with Xcode Command Line Tools,
LP64 OpenBLAS, LAPACKE and LLVM OpenMP on macOS, run

```bash
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir .
```

The Linux build expects Intel oneAPI with `icx`, `MKLROOT` and Intel OpenMP
and awaits validation. Wheels require the BLAS and OpenMP runtimes used
at build time. Rebuild when changing environments. See NOTICE for the
upstream revision and LICENSE for the distribution terms.
