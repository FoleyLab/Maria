# Maria native kernels

This optional companion to `maria-qed` builds the QED-CI Davidson and
orbital transformation library. Install it from the same revision as Maria.
The Python drivers access the library through `maria.correlated._native`.

From this directory, in a conda environment with Xcode Command Line Tools,
LP64 OpenBLAS, LAPACKE and LLVM OpenMP on macOS, run

```bash
MARIA_BUILD_PREFIX="$CONDA_PREFIX" python -m pip install --no-cache-dir .
```

The x86-64 Linux build was tested on Ubuntu 24.04 with Intel oneAPI,
`icx`, LP64 MKL and Intel OpenMP. Source `/opt/intel/oneapi/setvars.sh`
before building and again in each new shell to use the library. Adjust
the path to your installation. Run the same pip command above from this
directory. See the [installation guide](../docs/installation.md) for details.

Wheels require the BLAS and OpenMP runtimes used
at build time. Rebuild when changing environments. See NOTICE for the
upstream revision and LICENSE for the distribution terms.
