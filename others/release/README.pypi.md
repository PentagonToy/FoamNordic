# FoamNordic

Run OpenFOAM cases, inspect fields and couple mathematical or learned models to solver equations from Python. Use the same workload interface for local and Slurm runs.

[Installation](https://pentagontoy.github.io/FoamNordic/foamnordic/installation/) · [First case](https://pentagontoy.github.io/FoamNordic/foamnordic/getting-started/#quick-start) · [Tutorials](https://pentagontoy.github.io/FoamNordic/foamnordic/tutorials/) · [API](https://pentagontoy.github.io/FoamNordic/foamnordic/api/)

## Install

Use CPython 3.11 or 3.12 on Linux x86_64, Linux aarch64 or macOS arm64.

```console
pip install foamnordic
```

Activate your OpenFOAM environment and run `foamnordic build` followed by `foamnordic doctor`. Build for each OpenFOAM ABI you use. See the [tested runtimes](https://pentagontoy.github.io/FoamNordic/foamnordic/getting-started/#openfoam-compatibility) and [native build options](https://pentagontoy.github.io/FoamNordic/foamnordic/api/command-line/#native-build).

Install `foamnordic[ml]` to train and export models with scikit-learn, ONNX or Equinox. Use `foamnordic[ml-cuda12]` for CUDA 12 JAX on Linux.

[Public source](https://github.com/PentagonToy/FoamNordic) · [Changelog](https://github.com/PentagonToy/FoamNordic/blob/main/CHANGELOG.md) · [GPL-3.0 licence](https://github.com/PentagonToy/FoamNordic/blob/main/LICENSE)
