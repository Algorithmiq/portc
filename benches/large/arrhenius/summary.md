# Arrhenius CPU benchmark (`complex128`)

Reference CPU measurements for the `benches/large/bench_large.py` benchmark
(`N . V . M . U`, 50 sites, physical dimension 4, `complex128`, `optimize="dp"`,
seed 0) on EuroHPC Arrhenius (NSC Sweden, allocation `ehpc-dev-2026d12-513-cpu`,
commit `74183a3`).

## Hardware and software stack

- **`cpu` partition (`n294`, `n377`, `n399`):** 2× AMD EPYC 9755 (256 Zen 5 cores,
  8 NUMA nodes / NPS4, 755 GiB DDR5 RAM).
- **`fat` partition (`n18`):** 2× AMD EPYC 9745 (256 Zen 5 cores, 2 NUMA nodes /
  NPS1, 3.0 TiB DDR5 RAM).
- **Storage:** Lustre (`/nobackup/proj/disk/ehpc-dev-2026d12-513`).
- **Python / BLAS:** Standard PyPI NumPy wheels ship `scipy-openblas` compiled with
  `MAX_THREADS=64`, leaving 75% of a 256-core node idle. These runs use Arrhenius's
  `Python/3.13.5-bundle-SciPy-2025.07-mpi4py-4.1.0-gcc-2025b-eb` module (NumPy 2.3.2
  built with `-march=native` for `el9_epyc9005` against FlexiBLAS 3.4.5 and
  **AOCL-BLAS 5.1.0** `zen5` AVX-512 kernels), with `portc` and `opt_einsum 3.4.0`
  installed into a `--system-site-packages` venv.

| Job | Partition / node | What |
|---|---|---|
| `6402715` | `cpu` / `n294` | FlexiBLAS backend comparison (`AOCL_mt`, `BLIS`, `OpenBLAS`) at 256 threads |
| `6404921` | `cpu` / `n377` | `Resources(devices=G)` × `256/G` `AOCL_mt` threads sweep (`n=10, D_M=1000, χ=500`) |
| `6409527` | `cpu` / `n399` | Raw 256-core GEMM ceiling (`AOCL_mt`, `IMKL`), NUMA interleaving check, `D_M=2000, χ=1024` probe |
| `6410838` | `fat` / `n18` | Full 50-site `D_M=1000, χ=500` and flagship `D_M=4000, χ=2000` sweeps (`16×16`) |

## Raw 256-core GEMM ceiling (`n399`, EPYC 9755)

EPYC 9755 has two 512-bit FMA pipes per core (32 FP64 flops/cycle/core, 22.1 TFLOP/s
base peak across 256 cores). Measured with `probe_ceiling_256.py`:

| Backend / NUMA policy | `dgemm(16384)` | `zgemm(4096)` | `zgemm(8192)` | `zgemm(12288)` |
|---|---:|---:|---:|---:|
| `AOCL_mt` (default) | 10.18 TFLOP/s | 7.99 TFLOP/s | 14.78 TFLOP/s | **17.76 TFLOP/s** |
| `AOCL_mt` (`MPOL_INTERLEAVE`) | **15.68 TFLOP/s** | 8.64 TFLOP/s | 14.30 TFLOP/s | 16.56 TFLOP/s |
| `IMKL 2025.2` (`MKL_THREADING_LAYER=GNU`, interleaved) | 9.31 TFLOP/s | 7.37 TFLOP/s | 10.10 TFLOP/s | 8.01 TFLOP/s |

`AOCL_mt` reaches **84% of a Leonardo A100's 21.2 TFLOP/s `complex128` GEMM** and is
2.2× faster than Intel MKL on Zen 5.

## Why `Resources(devices=G)` speeds up CPU sweeps 6× (`n377`, `n=10, D_M=1000, χ=500`)

With `devices=1` and 256 BLAS threads, all three FlexiBLAS backends took 312–333 s
(`AOCL_mt`: 311.8 s, `BLIS`: 324.0 s, `OpenBLAS`: 333.2 s) despite a 2.3× gap in
`zgemm` throughput. Profiling `SiteKernels` isolated the bottleneck:

1. In `ltr`, `opt_einsum` marks step 4 (`inhlafg,gkoal->inhafko`) as `blas=False`
   because the sketch index `a` appears in both operands and the output. On GPU,
   `cupy.einsum` runs a parallel CUDA kernel; on CPU, `numpy.einsum` falls back to a
   single-threaded C loop on 1 core out of 256 (~95% of wall time at `devices=1`).
2. `TDOT` steps execute single-threaded `np.transpose` copies on multi-GB intermediates.

Because `np.einsum`, `np.transpose`, `np.copyto`, and BLAS all release the Python GIL,
partitioning sketch columns across `Resources(devices=G)` threads with `256/G` `AOCL_mt`
threads per rank parallelizes both bottlenecks with no code changes:

| `devices × BLAS threads` | L→R (s) | R→L (s) | Total (s) | Speed-up vs `1×256` | Max RSS (GB) | Batch |
|---|---:|---:|---:|---:|---:|---:|
| `1 × 256` (`6402715`) | ~270 | ~42 | 311.8 | 1.00× | 29.9 | 500 |
| `8 × 32` | 32.9 | 45.1 | 78.1 | 3.99× | 25.1 | 32 |
| `16 × 16` | 19.4 | **38.8** | 58.2 | 5.36× | 43.4 | 32 |
| `32 × 8` | 13.3 | 40.8 | 54.2 | 5.75× | 54.6 | 16 |
| `64 × 4` | **11.0** | 40.7 | **51.7** | **6.03×** | 82.6 | 8 |
| `128 × 2` | 12.9 | 50.8 | 63.9 | 4.88× | 140.8 | 4 |
| `256 × 1` | 22.8 | 73.0 | 96.0 | 3.25× | 279.0 | 2 |

Enabling `MPOL_INTERLEAVE` slowed `16×16` / `32×8` / `64×4` by 16–25% (`70.1 / 63.0 /
64.5 s` in `6409527`): default local first-touch keeps each rank's private buffers
inside its own NUMA node.

## Full 50-site `fat` node results (`n18`, EPYC 9745, 3.0 TiB RAM)

Both runs used `FLEXIBLAS=AOCL_mt`, `devices=16` × `16` BLAS threads,
`OMP_PROC_BIND=false`, default local NUMA policy, and Lustre-backed `.npy` stacks via
`bench_large.py --debug scaling --devices 16 --device cpu`. Every environment stayed in
RAM (`tiers={'device': 50, 'host': 0, 'disk': 0}`, `0 B` spilled, `0.000 s` environment
stalls).

| Problem (`n=50, c128, dp`) | Real PFLOPs | Wall (s) | L→R (s) | R→L (s) | Sustained rate | Peak RSS | Site stalls | CholeskyQR |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `D_M=1000, χ=500` | 0.812 | **362.7** | 123.6 | 239.0 | **2.24 TFLOP/s** | 73.3 GB | 0.04 s | off (`χ < 1024`) |
| `D_M=4000, χ=2000` | 50.734 | **10154.5** (2.82 h) | 2757.6 | 7396.8 | **5.00 TFLOP/s** | **1.06 TB** | 31.0 s (0.3%) | 45 / 47 sites (96%) |

### Key takeaways

- **Efficiency scales up with problem size:** Moving from `D_M=1000` to `D_M=4000`
  increases exact `dp` path flops by 62.5×, but wall time grows by only 28.0×
  (`2.24 → 5.00 TFLOP/s`) as batch size rises from 32 to 96, distributed CholeskyQR
  engages across 45/47 sites, and GEMM intensity grows relative to NumPy transposes.
- **Comparison against GPU platforms (`n=50, D_M=4000, χ=2000, complex128`):**
  - JUPITER 1× GH200 (`dp`): `1357 s` (22.6 min) — ~7.5× faster.
  - Leonardo 1× A100: `3925 s` (`auto`, 4 environments spilled to Lustre) / `~2855 s`
    (`dp` estimate from `benches/large/README.md`) — ~2.6–3.5× faster.
  - Arrhenius 1× `fat` CPU node (`dp`, `16×16`): `10154.5 s` (2.82 h), `0 B` spilled,
    1.06 TB RSS (~33% of node RAM), Lustre reads 99.7% overlapped (`31.0 s` stalls).
  - Nebius 1× RTX PRO 6000 (`complex128` GEMM 1.5 TFLOP/s): ~3.5–4× slower than the
    Arrhenius CPU node.
- **Remaining CPU gap:** The sweep sustains ~30–35% of Zen 5 `zgemm` peak (vs 75–87%
  on A100/CuPy) mainly because NumPy's `TDOT` strided transposes remain single-threaded
  within each rank.
