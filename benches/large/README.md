# Out-of-core benchmark

`bench_large.py` compresses the stack `N . V . M . U` of Pauli-transfer-matrix MPOs
(physical legs of 4) on one GPU or several, where `M` has a large bond and is read
from disk.

```bash
# Write the stack to node-local NVMe (205 GB for M at the defaults, complex128).
uv run python benches/large/bench_large.py generate /local/stack --bond-m 4000

# Compress it with detected budgets, spilling to the same disk.
uv run python benches/large/bench_large.py run /local/stack --chi-out 2000 \
    --scratch-dir /local/scratch

# Check that the plan does not change the result: two GPU budgets, same seed.
uv run python benches/large/bench_large.py generate /local/medium --bond-m 1000
uv run python benches/large/bench_large.py compare /local/medium --chi-out 500 \
    --small 40GB --large 80GB --scratch-dir /local/scratch

# Split the sweep among the GPUs of the node: 1, 2, 4 and 8 of them, in turn.
uv run python benches/large/bench_large.py scaling /local/stack --chi-out 2000 \
    --devices 1 2 4 8 --scratch-dir /local/scratch --results scaling.jsonl
```

`run` logs the wall time, the size of CuPy's pool on each GPU at the end (its high-water mark,
since the pool keeps its blocks), the host peak (`ru_maxrss`), the planned peaks,
the bytes spilled and the tiers. With `--debug` before the command, `portc` also
logs its plan, the time of each pass and the stall time (`SRC stalls`).

Acceptance of the out-of-core sweep on one A100-40GB, with at least 300 GB of host
memory and node-local NVMe:

1. `run` completes at 50 sites, `D_M = 4000`, `chi_out = 2000`, complex128.
2. The pool size stays within the GPU budget plus the `max(10%, 1 GiB)` margin
   the pool cap allows for fragmentation, and the host peak within the host
   budget.
3. The stall time is below 10% of the wall time.
4. `compare` at `D_M = 1000`, `chi_out = 500` reports a distance below `1e-10`.

`scaling` logs, for each GPU count, the wall time, the speed-up and the parallel
efficiency `T_1 / (G T_G)` against the first count, and the relative distance to
its output; `--results` appends the same as JSON lines. `--devices` with
`run` splits a single run. Acceptance of the multi-GPU sweep, at the reference
size on 8xH100 or 8xH200 (and 4xA100 on Leonardo):

1. Every distance is below `1e-10`.
2. The parallel efficiency is at least 80% on all the GPUs of the node.

`scaling` reports two distances. `distance` comes from inner products and cancels
down to about `sqrt(eps)`, near `1.5e-8` in complex128, so it cannot show `1e-10`.
`QR distance` sweeps a QR over the MPO `a - b` (the direct sum of the two outputs)
and resolves differences down to rounding; the acceptance applies to it.

## Contraction backends

`bench_backends.py` compares the backends that contract the kernels' pairwise
steps (see [Contraction backends](https://algorithmiq.github.io/portc/features/backends)),
on the CPU or the GPU:

```bash
# Each kernel at the reference shapes, with tensordot and cuTENSOR, step by step.
uv run python benches/large/bench_backends.py kernels --device gpu --steps

# The same on the CPU, with TBLIS, at a smaller bond.
uv run python benches/large/bench_backends.py kernels --device cpu \
    --bonds 4 4 1000 4 --eta 500 --steps

# Three sweeps of a stack per backend, then the QR distance of their outputs.
for b in tensordot cutensor; do
    uv run python benches/large/bench_backends.py sweep /local/medium \
        --backend $b --save-dir /local/out
done
uv run python benches/large/bench_backends.py distance /local/out \
    --reference tensordot --other cutensor
```

`kernels` records, for each kernel, batch and backend, the median time, the
planned and the measured peak beyond the inputs (CuPy's pool on the GPU,
`tracemalloc` on the CPU), and the relative difference to the first backend's
output; with `--steps`, the time of every pairwise step and whether it ran
directly or as a GEMM, with the elements that GEMM copied. On the GPU every call
and step is an NVTX range, so `nsys profile -t cuda,nvtx,cublas` names them.
`bench_large.py run` and `scaling` take `--backend` as well.

### CPU: one Arrhenius node

2x AMD EPYC 9755 (Zen 5, 256 cores, 755 GB), FlexiBLAS with AOCL, the stock
pytblis 0.0.16 `libtblis` (loaded with `BLIS_ARCH_TYPE=skx`), no thread binding.
The sweep is split among 16 simulated devices with 16 threads each
(`Resources(devices=16)`, `OMP_NUM_THREADS=16`). Stacks are drawn as `generate`
draws them, held in memory; complex128, 4 layers, physical legs 4.

End to end, against portc 0.6 (`origin/main`, opt_einsum `dp`), each variant run
twice, interleaved (main, tensordot, tblis, tblis, tensordot, main), mean:

| Sites, `D_M`, `chi_out` | 0.6 (s) | `tensordot` (s) | `tblis` (s) | Speed-up `tensordot` / `tblis` | Max RSS 0.6 / `tensordot` / `tblis` (GB) | QR distance to 0.6, `tensordot` / `tblis` |
|---|---|---|---|---|---|---|
| 10, 1000, 500 | 60.3 | 26.9 | 26.0 | 2.24x / 2.31x | 43.3 / 42.2 / 33.2 | 7.9e-15 / 8.7e-15 |
| 6, 2000, 1024 | 145.7 | 89.9 | 87.5 | 1.62x / 1.67x | 151.1 / 137.9 / 115.9 | 4.7e-15 / 5.1e-15 |

- Most of the gain over 0.6 is in `tensordot` already: its steps are laid out to
  copy as little as they can, and the environment kernel's batched step is a
  `matmul` rather than an `einsum` that NumPy ran on one thread. TBLIS adds 1-3%
  and uses 16-21% less memory.
- All variants plan the same batches; the repeats agree within 2%.

`kernels --steps` at the reference shapes, `D = (4, 4, 4000, 4)`, `eta = 2000`, in
16 concurrent processes of 16 threads, two timed calls each, no warm-up beyond the
untimed call that measures the peak. Throughput of the node, from the mean over
the processes of their median times; peak beyond the inputs, per process:

| Kernel | Batch | `tensordot` (TFLOP/s) | `tblis` (TFLOP/s) | Peak `tensordot` / `tblis` (GB) |
|---|---|---|---|---|
| sketch | 48 | 12.1 | 13.9 | 9.4 / 6.3 |
| project | 16 | 14.7 | 16.5 | 3.1 / 2.1 |
| env | 64 | 13.8 | 11.0 | 12.7 / 8.4 |

- Most of each kernel's time is in the steps through the core of `M` and the
  projected environment. On TBLIS the sketch's last one is 35% faster and its
  first 13% slower; the others are within 8%. The steps through the small cores
  run 3-5x faster on TBLIS, which does not copy their operands.
- The environment kernel took 21% longer on TBLIS as a whole, although its
  steps, timed one by one in the same processes, add up to 5% less than on
  `tensordot` (9.85 against 10.37 s). The processes drift apart over a run, so
  kernels timed at the same moment compete with different work; this one is not
  settled.
- The measured peaks equal the planned ones.

At the reference size, 50 sites, `D_M = 4000`, `chi_out = 2000`, on a fat node
(2x AMD EPYC 9745, 3 TB) with the same settings and every environment in memory,
one sweep per backend, against the 0.6 run of 9 December 2026 on the same node
type (`bench/arrhenius-cpu`). The two branch runs ran at the same time, on two
nodes:

| Variant | Time (s) | Speed-up | Left-to-right (s) | Right-to-left (s) | Host peak (GB) |
|---|---|---|---|---|---|
| 0.6 | 10154.5 | 1.00x | 2757.6 | 7396.8 | 1060.5 |
| `tensordot` | 8496.9 | 1.20x | 1767.7 | 6733.7 | 985.2 |
| `tblis` | 7835.3 | 1.30x | 1855.2 | 5985.7 | 944.2 |

- TBLIS takes 11% less time than `tensordot` in the right-to-left pass, the
  sketches and projections, and 5% more in the left-to-right pass, as the
  environment kernel did in the table of kernels above.
- Each device waited about 470 s for the input cores, against 31 s in the 0.6 run.
  The stack is read from the project file system, whose load was not controlled,
  so part of the remaining time may be I/O.
- These runs predate the planner's preferred batch of 128, which leaves their
  plan unchanged: every environment fits in memory either way.

### GPU: one 8xH100 node

A Nebius node: 8 H100 80GB SXM on NVSwitch, driver 570 (CUDA 12.8), 2x Xeon
Platinum 8468, 1.5 TB of RAM. CUDA 13 needs driver 580, so both trees run CuPy
14.2.0 on the CUDA 12.8 wheels (`cupy-cuda12x[ctk]` with `cuda-toolkit==12.8.*`),
and the branch adds cuTENSOR 2.9.0 (`cutensor-cu12`). Complex128, stacks on the
boot disk.

End to end, 50 sites, `D_M = 1000`, `chi_out = 500`, against portc 0.6
(`origin/main`). Each variant runs twice, interleaved (main, tensordot, cutensor,
cutensor, tensordot, main), each run a process with two sweeps; the mean of the
second sweeps, after CuPy's and cuTENSOR's warm-up:

| GPUs | 0.6 (s) | `tensordot` (s) | `cutensor` (s) | Speed-up `tensordot` / `cutensor` | Pool 0.6 / `tensordot` / `cutensor` (GB) | QR distance to 0.6, `tensordot` / `cutensor` |
|---|---|---|---|---|---|---|
| 1 | 26.10 | 23.87 | 19.09 | 1.09x / 1.37x | 56.6 / 56.6 / 48.2 | 4.0e-13 / 4.5e-13 |
| 8 | 5.75 | 5.14 | 4.71 | 1.12x / 1.22x | 6.6 / 6.6 / 6.2 | 3.2e-13 / 4.1e-13 |

- The repeats agree within 6%, and no sweep split a batch for lack of memory.
- The first sweep of a process takes 0.4-1.7 s longer.

`kernels --steps` at the reference shapes on one H100, two warm-up calls, median
of five:

| Kernel | Batch | `tensordot` (TFLOP/s) | `cutensor` (TFLOP/s) | Peak `tensordot` / `cutensor` (GB) | Planned (GB) |
|---|---|---|---|---|---|
| env | 224 | 46.4 | 52.6 | 45.2 / 29.6 | 44.0 / 29.4 |
| sketch | 96 | 42.9 | 52.3 | 20.5 / 14.2 | 18.9 / 12.6 |
| sketch | 192 | 41.9 | 49.1 | 39.8 / 27.1 | 37.8 / 25.2 |
| project | 8 | 47.4 | 57.5 | 2.0 / 2.0 | 1.6 / 1.1 |
| project | 32 | 37.3 | 53.4 | 8.3 / 6.1 | 6.3 / 4.2 |
| project | 128 | 44.8 | 52.7 | 27.2 / 18.2 | 25.2 / 16.8 |

- The rates count four real products per complex one. cuTENSOR's complex GEMMs
  are "gaussian" kernels, which take three (an Nsight Systems trace of one site's
  kernels names them), and that accounts for most of its 13-43% lead. The
  transposed copies take 4.3% of `tensordot`'s GPU time in the same trace, so on
  the GPU they cost memory more than time; real dtypes should gain less.
- The pool's high-water mark runs 0.2-2.1 GB above the planned peak on both
  backends.

At the reference size, 50 sites, `D_M = 4000`, `chi_out = 2000` (a 205 GB
stack), on 8 GPUs. One sweep per process, warm-up included, run in the order of
the table; the planner's preferred batch, below, was 512 columns, as in 0.6, for
the first three runs and 128 for the last two:

| Variant | Preferred batch | Time (s) | Speed-up | Left-to-right (s) | Right-to-left (s) | Pool (GB) | Batches split |
|---|---|---|---|---|---|---|---|
| 0.6 | 512 | 219.3 | 1.00x | 66.8 | 148.9 | 80.9 | 0 |
| `cutensor` | 512 | 164.3 | 1.33x | 53.9 | 106.9 | 79.1 | 0 |
| `tensordot` | 512 | 190.3 | 1.15x | 63.0 | 123.6 | 80.9 | 0 |
| `cutensor` | 128 | 157.0 | 1.40x | 48.2 | 105.1 | 81.7 | 8 |
| `tensordot` | 128 | 188.8 | 1.16x | 51.8 | 133.1 | 77.6 | 16 |

- At 128, each GPU keeps 41 of the 50 environments rather than 28 with
  `cutensor`, and 32 rather than 13 with `tensordot`, whose copies take more
  memory. The left-to-right pass is 11-18% faster on both backends;
  `tensordot`'s right-to-left pass is 8% slower, so its total barely moves.
- At 128, every GPU split one environment batch (`cutensor`) or two
  (`tensordot`) for lack of memory and finished each in halves. The pools
  reached 81.7 and 77.6 GB, 5.8 and 2.6 GB above the planned peaks.
- The outputs were not kept, so this size has no distances here; the scaling
  runs below compare theirs.

Strong scaling at the reference size: `scaling --devices 1 2 4 8` with `cutensor`
on the same stack, every environment in device or host memory. First with the
planner's preferred batch at 512 columns, then at 128, the default since:

| GPUs | 512: time (s) | Efficiency | 128: time (s) | Efficiency | Environments on each GPU, 512 / 128 | QR distance, 128 |
|---|---|---|---|---|---|---|
| 1 | 1053.9 | 100% | 1003.6 | 100% | 1 / 5 | |
| 2 | 559.0 | 94% | 521.0 | 96% | 1 / 9 | 2.7e-13 |
| 4 | 314.1 | 84% | 278.7 | 90% | 1 / 19 | 2.8e-13 |
| 8 | 167.4 | 79% | 152.3 | 82% | 27 / 40 | 2.7e-13 |

- Both acceptance criteria hold at 128: 82% efficiency on all eight GPUs and QR
  distances below `1e-10`. At 512 the QR distances were 1.9-2.0e-13.
- At 512, the plan filled each GPU with batches of 352-448 columns, so up to four
  GPUs kept one environment on the device. Batches of 128 run the kernels at the
  same speed (see the table of kernels above), and the room goes to environments.
  Every count got 5-11% faster, the left-to-right pass on four GPUs most (108.4
  to 81.8 s). On one to four GPUs no batch splits for lack of memory any more,
  where at 512 one did in every pass; on eight, one environment batch still did.
- At 128, right-to-left scales at 97, 93 and 85% on two, four and eight GPUs, and
  left-to-right at 94, 82 and 72%.
- At 8 GPUs every GPU logs 15-22 s of waiting for the site cores, and none on
  fewer GPUs. They are not lost time: a repeated 8-GPU sweep whose left-to-right
  pass scales perfectly still logs 18 s (see the performance model below), so they
  count waiting for the GPU's own queue.

### GPU against CPU

At the reference size, a sweep on the 8xH100 node took 157.0 s with `cutensor`,
about 50x less than the 7835.3 s of the Arrhenius fat node with `tblis`, each
node on its fastest backend. One H100 alone (1003.6 s, in the scaling runs) took
7.8x less than the whole CPU node. With 0.6 on both nodes the ratio is 46x, so
the gap comes from the hardware, not from the backends.

- Node against node, not per watt or per euro. The EPYC 9745s are two years newer
  than the H100s.
- Each variant ran once. The CPU run waited about 470 s for the input cores on
  the shared project file system; without that wait the ratio is still about 47x.
- The right-to-left pass gains more than the left-to-right one: 57x against 38x.

## Performance model on the 8xH100 node

The paper's model (eq. *time*, arXiv:2611.37370) predicts the multi-GPU time from
a traced 1-GPU sweep and probes of the links and of CholeskyQR. The scripts in
`model/` are ports of `benches/large/jupiter/` (branch `bench/jupiter-gh200`) to
the schedule-based kernels:

```bash
# Read the stack once after a boot: a cold page cache adds its disk read to the trace.
python benches/large/model/trace.py /local/flagship --devices 1 --out trace_g1.json
python benches/large/model/probe_env.py > probe.json
python benches/large/model/predict.py probe.json trace_g1.json
# Term by term on G GPUs, and the staging copy alone:
python benches/large/model/trace.py /local/flagship --devices 8 --out trace_g8.json
python benches/large/model/staging.py /local/flagship --threads 1 2 4 8 16
```

`trace.py` times every kernel, collective and QR with CUDA events on the rank's
stream, per site, without changing what runs; `--device cpu` smoke-tests it with
simulated devices. `predict.py` defaults to complex128 (`--itemsize 16`).

The 8xH100 node above, the reference stack, complex128, `cutensor`, against the
measured scaling. The prediction takes `T_1` from the untraced 1-GPU run (1003.6
s): the first traced run after a boot read the stack from a cold page cache, which
added 420 s to its left-to-right pass.

| GPUs | Predicted (s) | Measured (s) | Error |
|---|---|---|---|
| 2 | 505.9 | 521.0 | -2.9% |
| 4 | 255.3 | 278.7 | -8.4% |
| 8 | 130.1 | 152.3 | -14.6% |

- The terms the model has are right. The links run at 200-390 GB/s per GPU, as
  probed; CholeskyQR with its Gram allgathers takes 2.4 s per GPU on 8 GPUs.
- On one GPU the right-to-left kernels and QR take 699 of the 723 s of the pass:
  the 637 s of "environment stalls" its log reports are waits for the GPU's own
  queue, not for transfers.
- The traced 8-GPU sweep (160.0 s) against an eighth of the 1-GPU run: the
  left-to-right pass takes 48.3 s against 33.5 s, with 11-16 s per GPU outside
  kernels and collectives; the right-to-left pass 104.2 s against 91.2 s, with
  kernels 2-5% slower on the smaller batches and 10 s of collectives, including
  waiting for the slowest GPU. About 7.5 s fall outside the passes.
- The 11-16 s are a start-up cost, not a cost per site: the first site of the
  left-to-right pass takes 11-16 s on every GPU (1.1-2.8 s of it in kernels), and
  every later site spends about 0.01 s outside kernels and collectives. It is paid
  once per process and set of GPUs: in one process, after 1, 2 and 4 GPUs, a first
  8-GPU sweep took 151.3 s and a second one 138.9 s (90% efficiency), with a
  left-to-right pass of 34.1 s, about an eighth of the 1-GPU pass (266.8 s). What the start-up
  spends its time on (pool growth, cuTENSOR plans, page-locked allocations) was not
  measured; it is likely the first-run cost seen on the A100s (Leonardo, below).
- Staging the cores is not the bottleneck. One thread copies them into the
  page-locked buffer at 8 GB/s from the page cache, 0.5 s for a bulk site, hidden
  behind the 0.58 s a left-to-right site takes on 8 GPUs. Copying each large core
  with 8 threads (tried, and dropped) gave the same time per site and
  a traced sweep of 163.7 s against 160.0 s. `staging.py`, 20 bulk sites (82 GB)
  from the page cache:

| Threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| GB/s | 7.8-8.3 | 21.7 | 40.5 | 58.7 | 72-73.5 |

With the threaded copy and the stack in the page cache, the scaling took 997.3,
520.3, 278.6 and 151.3 s on 1, 2, 4 and 8 GPUs (100, 96, 89 and 82%), as without
it (1003.6, 521.0, 278.7 and 152.3 s), then 138.9 s on 8 again; QR distances
2.7-2.8e-13.

## Leonardo

Recorded on Booster nodes of Leonardo at CINECA; see
[HPC clusters](https://algorithmiq.github.io/portc/hpc/leonardo) for the setup
and a job script. The nodes have no local disk, so the stacks and the spilled
environments live on Lustre scratch rather than NVMe.

### One GPU: D_M = 1000, chi_out = 500

`compare --small 4GB --large 60GB`, complex128, on one A100-64GB:

| GPU budget | Wall time (s) | Pool (GB) | Planned device peak (GB) | Host peak (GB) | Tiers (device/host/disk) |
|---|---|---|---|---|---|
| 4GB  | 129.8 | 5.46  | 3.86  | 40.6 | 1 / 49 / 0 |
| 60GB | 109.9 | 60.81 | 58.84 | 40.6 | 50 / 0 / 0 |

The two plans keep opposite tiers yet give bit-identical outputs (relative distance
`0.000e+00`). Spilling 49 of 50 environments to the host costs 18 % of the wall
time. Both pools stay within their caps (budget plus 10 % of the card, 6.9 GB).

### Several GPUs: D_M = 1000, chi_out = 500

One node, 4 A100-SXM-64GB fully connected by NVLink, with peer access on every
pair, so each GPU uploads a slice of every core and gathers the rest from its
peers. `scaling --devices 1 2 4`, complex128, every environment on the device:

| GPUs | Time (s) | Speed-up | Efficiency | QR distance |
|---|---|---|---|---|
| 1 | 109.9 | 1.00 | 100% | |
| 2 | 43.6 | 2.52 | 126% | 2.8e-13 |
| 4 | 32.7 | 3.36 | 84% | 4.4e-13 |

- The single-GPU time is that of a second SRC run in its job; the first SRC run of
  a job takes about 22 s longer, for a reason not isolated.
- The 2-GPU point is superlinear. The plan and tiers are the same on every count,
  and the sketch batch drops from 480 to 224 columns per GPU, which may run the
  contractions more efficiently; this was not isolated.
- This problem fits on one GPU, so it says little about the reference size.

### Several GPUs: D_M = 4000, chi_out = 2000 (reference size)

50 sites, complex128, 184 GB of input: 49 environments of 8.19 GB, 401 GB in all.
Speed-up and efficiency are against the single-GPU run:

| GPUs | Time (s) | Speed-up | Efficiency | Left-to-right (s) | Right-to-left (s) | Environments device / host / disk | QR distance |
|---|---|---|---|---|---|---|---|
| 1 | 3925.3 | 1.00 | 100% | 794.8 | 3112.1 | 0 / 45 / 4 | |
| 2 | 2348.8 | 1.67 | 84% | 730.6 | 1606.3 | 1 / 35 / 14 | 7.5e-13 (vs 4 GPUs) |
| 4 | 1099.9 | 3.57 | 89% | 240.4 | 844.1 | 1 / 45 / 3 | |

- Both efficiencies are above the 80% target.
- Before the out-of-memory split, every run at this size failed. The live memory
  stayed within the plan, but CuPy's pool held up to 66.7 GB in split blocks and a
  12.6-14.7 GB allocation did not fit under its 67.6 GB cap. Each GPU of the
  multi-GPU runs now splits one sketch batch in two and finishes.
- Four GPUs keep only one environment on the device. The plan picks the largest
  batches that fit first, and their working set takes each GPU's budget (59.0 GB
  planned peak), although a GPU holds only 2.05 GB of each environment.
- Three or four environments go to disk on one and four GPUs: the host budget, 90%
  of the available memory (about 470 GB), falls short of the 487-496 GB that
  keeping them all in host memory takes. On two GPUs, 14 go to disk with a planned
  host peak of 381.7 GB against 462.6 GB on four; why the plan leaves that host
  memory unused was not investigated.
- The stall times the sweep logs include waiting for the GPU's own queue, so they
  cannot tell slow transfers from a GPU-bound pass.

### Einsum paths: `auto` against `dp`

Recorded when `src`, `apply` and `compress` took an `optimize` argument, the
opt_einsum path optimizer of the kernels, and the planner sized batches for the
same path. These measurements made `dp` the default; the results above ran with
`auto`. Since then portc plans `dp`'s path itself (`portc._contract`), and the
argument is gone, along with `bench_einsum_dp.py`, which compared the two:
`kernels` timed `SiteKernels.env`, `.sketch` and `.project` on random arrays of
the reference shapes, and `sweep`
with `distance` ran the `D_M = 1000` stack, `chi_out = 500`, under the 60 GB
budget, three times per optimizer and compared the outputs. Run on A100-SXM-64GB
(CuPy 14.2.0, NumPy 2.4.4, opt_einsum 3.4.0), complex128.

Full sweep, median of 3 (range), every environment on the device:

| GPUs | `auto` (s) | `dp` (s) | Speed-up | Right-to-left `auto` / `dp` (s) | Planned peak `auto` / `dp` (GB) | QR distance |
|---|---|---|---|---|---|---|
| 1 | 109.7 (109.6-130.6) | 56.2 (56.2-74.1) | 1.95x | 95.4 / 42.3 | 58.8 / 50.3 | 2.7e-13 |
| 4 | 32.4 (32.3-51.7) | 17.4 (17.4-40.1) | 1.86x | 28.6 / 13.6 | 32.3 / 12.2 per GPU | 4.0e-13 |

- The gain is in the right-to-left pass; the left-to-right pass takes the same
  time (14.3 against 13.9 s on one GPU). At these shapes `auto`'s sketch and
  projection paths cost 3.9x and 2.0x `dp`'s flops. Both optimizers give the
  same planned batches.
- The first sweep of each job is 18-23 s slower with either optimizer (the
  first-run effect noted above), and is left out of the medians. `dp`'s path
  search takes about 1 ms per shape: 0.03-0.10 s per sweep.

Kernels at the reference shapes, `D = (4, 4, 4000, 4)`, physical legs 4,
`eta = 2000`, median of 5 after 2 warm-ups (ms per row or column):

| Kernel | Batch | `auto` | `dp` | Flops `auto` / `dp` |
|---|---|---|---|---|
| project | 8 | 25.2 | 11.8 | 7.9e11 / 4.0e11 |
| project | 16 | 22.1 | 11.0 | 1.6e12 / 7.9e11 |
| project | 32, 64, 128 | over 50 GB | 10.6, 10.5, 10.5 | 9.7e12 / 1.6e12 at 32 |
| sketch | 96 | 10.27 | 10.65 | 4.78e12 / 4.76e12 |
| sketch | 192 | 10.14 | 10.53 | 9.56e12 / 9.51e12 |
| env | 224 | 7.17 | 7.18 | 7.4e12 / 7.4e12 |

- The projection runs at 16-19 TFLOP/s with either optimizer, so the time follows
  the flops. From 32 rows `auto` plans an 8.19e9-element intermediate (265-283
  GB), which is why it cannot leave 16 rows; `dp` needs 10-25 GB up to 128 rows.
- 384 sketch columns (75 GB) and 256 projection rows with `dp` (50.3 GB) exceed
  the 50 GB limit and were not run.
- `dp` is 3.7-3.8% slower on the sketch, where its path has 0.5% fewer flops.
- The outputs of the two optimizers agree to 1.6e-14 or better.
- The reference-size sweep (over an hour) was not run. Taking these per-row and
  per-column times for each site predicts its right-to-left pass at about 2060 s
  with `dp`, 1.5x faster than the 3112 s measured with `auto`.
