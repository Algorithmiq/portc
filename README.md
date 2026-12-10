# portc

[![arXiv](https://img.shields.io/badge/arXiv-2611.37370-b31b1b.svg)](https://arxiv.org/abs/2611.37370)
[![Documentation](https://github.com/Algorithmiq/portc/actions/workflows/docpages.yml/badge.svg)](https://algorithmiq.github.io/portc/)
[![Test portc](https://github.com/Algorithmiq/portc/actions/workflows/test.yml/badge.svg)](https://github.com/Algorithmiq/portc/actions/workflows/test.yml)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=Algorithmiq_src-method&metric=coverage&token=ab544eca4948ef2f80dffa566c31a9c00026a825)](https://sonarcloud.io/summary/new_code?id=Algorithmiq_src-method)
[![Quality gate status](https://sonarcloud.io/api/project_badges/measure?project=Algorithmiq_src-method&metric=alert_status&token=ab544eca4948ef2f80dffa566c31a9c00026a825)](https://sonarcloud.io/summary/new_code?id=Algorithmiq_src-method)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Parallel Out-of-Core Randomized Tensor-Network Compression.**

`portc` contracts and compresses tensor trains (MPS and MPO) in a single sweep
with the Successive Randomized Compression (SRC) algorithm of
[*Quantum* **10**, 2022 (2026)](https://doi.org/10.22331/q-2026-03-10-2022).
It extends SRC to stacks of several trains, multiple GPUs and memory-budgeted
out-of-core execution. The design, cost model and scaling results are described
in [arXiv:2611.37370](https://arxiv.org/abs/2611.37370).

### Highlights

- **One sweep for a whole stack.** `MPO^k`, `MPO^k . MPS` and `MPS . MPO^k` are
  compressed without ever forming the full product, alongside the usual MPO-MPS
  and MPO-MPO products and plain MPS/MPO compression.
- **Multi-GPU.** The sweep splits across the GPUs of a node; on a 50-site stack
  compressed from bond dimension 256000 to 2000 this gives 3.8x on four GH200s
  and 5.8x on eight RTX PRO 6000s over a single device.
- **Out-of-core.** Inputs are read one site at a time (NumPy, `np.memmap`, zarr,
  HDF5) and intermediates are staged across GPU memory, host memory and disk, so
  problems larger than either still run.
- **No framework lock-in.** Plain lists of per-site arrays in the `quimb`
  layout, NumPy on CPU and CuPy on NVIDIA (CUDA) or AMD (ROCm) GPUs.
- **No transposed copies.** The contractions run on TBLIS on the CPU and on
  cuTENSOR on NVIDIA GPUs, which read their operands in place, and fall back to
  plain matrix products when neither is installed.

### Quick start

```python
import quimb.tensor as qtn

from portc import apply, compress, src

H1 = qtn.MPO_rand(20, bond_dim=32, seed=0)
H2 = qtn.MPO_rand(20, bond_dim=32, seed=1)
psi = qtn.MPS_rand_state(20, bond_dim=32, seed=2)

H = apply(H1.arrays, H2.arrays, chi_out=64)  # H1 H2, compressed
phi = compress(psi.arrays, chi_out=16)  # psi, compressed
state = src(H1.arrays, H2.arrays, psi.arrays, chi_out=64)  # H1 H2 |psi>, one sweep

result = qtn.MatrixProductOperator(H)
```

All three functions are pure and return new site arrays. Whether a train is an
MPS or an MPO is inferred from its first site tensor. Pass `device="gpu"` to run
on a GPU, and `resources=Resources(...)` to set memory budgets, a scratch
directory or several devices:

```python
from portc import Resources

out = src(
    *layers,
    chi_out=2000,
    device="gpu",
    resources=Resources(devices=4, gpu_memory="36GB", scratch_dir="/local/scratch"),
)
```

The [documentation](https://algorithmiq.github.io/portc/) covers the
[index and contraction conventions](https://algorithmiq.github.io/portc/concepts/conventions),
[oversampling and adaptive truncation](https://algorithmiq.github.io/portc/features/cutoff),
[when stacks pay off](https://algorithmiq.github.io/portc/features/stacks),
[large problems](https://algorithmiq.github.io/portc/features/large-problems)
and the [benchmarks](https://algorithmiq.github.io/portc/benchmarks).

## Installation

```bash
# CPU only (default)
uv pip install portc

# With TBLIS, which contracts without transposed copies on the CPU
uv pip install "portc[tblis]"

# With NVIDIA GPU support (CUDA 13.x, driver >= 580)
uv pip install "portc[gpu-nvidia]"

# With AMD GPU support (ROCm)
uv pip install "portc[gpu-rocm]"
```

## Nix flake

The repository ships a `flake.nix` that provides
a development shell with [uv], [Git] and the [GitHub CLI], plus the native
libraries the binary wheels need at runtime. Python itself and all project
dependencies remain managed by `uv`.

With [flakes enabled](https://nixos.wiki/wiki/Flakes#Enable_flakes_temporarily), run:

```bash
nix develop
```

Entering the shell runs `uv sync --all-groups --extra tblis` and activates the uv project
environment (`$UV_PROJECT_ENVIRONMENT` if set, otherwise `.venv`), so you land
in a ready-to-use environment. GPU extras are not installed by the flake: add them
explicitly with `uv sync --all-groups --extra gpu-nvidia` (or `--all-groups --extra gpu-rocm`) on a machine with the matching drivers.

If you use [direnv], the provided `.envrc` enters the shell automatically:

```bash
direnv allow
```

Unlike the DevContainer, the Nix shell does not install the git hooks for
you. Run `prek install --prepare-hooks` once after the first `nix develop`.

## Citing

If `portc` is useful in your work, please cite our paper and the paper that
introduced SRC:

```bibtex
@misc{panades2026portc,
  title         = {portc: Parallel Out-of-Core Randomized Tensor-Network Compression},
  author        = {Panad{\'e}s-Barrueta, Ram{\'o}n L. and Materia, Davide and Rossi, Matteo A. C. and Di Remigio Eik{\aa}s, Roberto},
  year          = {2026},
  eprint        = {2611.37370},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
}
```

[GitHub CLI]: https://cli.github.com/
[Git]: https://git-scm.com/
[direnv]: https://direnv.net/
[uv]: https://docs.astral.sh/uv/
