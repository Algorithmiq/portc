"""Contraction backends of the SRC kernels, on the CPU or the GPU.

Three commands:

- ``kernels``: time `SiteKernels.env`, ``.sketch`` and ``.project`` on random arrays
  of the reference shapes with each backend, in one process, and check that the
  backends agree; with ``--steps``, time every pairwise step of the kernels too;
- ``sweep``: run the SRC of a ``generate``-d stack of `bench_large` a few times with
  one backend, logging the plan and the pass times, and save the last output;
- ``distance``: the QR distance between the saved outputs of two backends.

Each command logs its rows and appends them as JSON lines under ``OUT``. On the GPU
every kernel call and every step is an NVTX range named after it, so a profile of
``kernels``, e.g. ``nsys profile -t cuda,nvtx,cublas``, shows them by name.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import sys
import tracemalloc
from contextlib import nullcontext
from functools import partial
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

import cyclopts
import numpy as np

import portc
import portc._sweep as sweep_module
from portc import Resources, src
from portc._contract import describe, parse, schedule
from portc._kernels import SiteKernels, equations
from portc._plan import make_plan
from portc.utils import gemm, resolve_backend

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from types import ModuleType

    from portc._contract import Schedule
    from portc.utils import Backend

logger = logging.getLogger(__name__)
app = cyclopts.App(
    help="Compare the contraction backends of the SRC kernels.",
    default_parameter=cyclopts.Parameter(consume_multiple=True),
)

HERE = Path(__file__).parent
OUT = Path("backends")
GB = 1e9
Device = Literal["cpu", "gpu"]
NATIVE = {"cpu": "tblis", "gpu": "cutensor"}


def _xp(device: Device) -> ModuleType:
    if device == "cpu":
        return np
    import cupy  # noqa: PLC0415  (GPU only)

    return cupy


def provenance(device: Device, backend: str | None = None) -> dict[str, Any]:
    """Versions (``portc`` carries the commit), job and device of this process."""
    meta: dict[str, Any] = {
        "device": device,
        "backend": backend,
        "portc": portc.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "host": socket.gethostname(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "threads": {
            v: os.environ.get(v)
            for v in ("OMP_NUM_THREADS", "TBLIS_NUM_THREADS", "BLIS_ARCH_TYPE")
        },
    }
    if device == "gpu":
        import cupy  # noqa: PLC0415

        meta |= {
            "cupy": cupy.__version__,
            "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "gpus": cupy.cuda.runtime.getDeviceCount(),
        }
        try:
            from cupy_backends.cuda.libs import cutensor  # noqa: PLC0415

            meta["cutensor"] = cutensor.get_version()
        except ImportError:
            meta["cutensor"] = None
    return meta


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _shapes(
    kernel: str, b: int, bonds: tuple[int, ...], phys: int, eta: int
) -> tuple[tuple[int, ...], ...]:
    """Operand shapes of one kernel call, as the planner sizes them."""
    cores = tuple((d, d, phys, phys) for d in bonds)
    return {
        "env": ((b, *bonds), (b, phys, phys), *cores),
        "sketch": ((b, *bonds), *cores, (eta, *bonds)),
        "project": ((b, eta, phys, phys), *cores, (eta, *bonds)),
    }[kernel]


def _random(xp: ModuleType, shape: tuple[int, ...], seed: int) -> Any:  # noqa: ANN401
    rng = np.random.default_rng(seed) if xp is np else xp.random.default_rng(seed)
    scale = 1 / np.sqrt(2 * prod(shape[1:]))
    return (
        rng.standard_normal(shape) * scale + 1j * (rng.standard_normal(shape) * scale)
    ).astype(np.complex128)


class _Marks:
    """Timestamps in the device's order: CUDA events on the GPU, the clock on the CPU."""

    def __init__(self, device: Device) -> None:
        self.device = device
        self.marks: list[Any] = []

    def mark(self) -> None:
        if self.device == "cpu":
            self.marks.append(perf_counter())
            return
        import cupy  # noqa: PLC0415

        event = cupy.cuda.Event()
        event.record()
        self.marks.append(event)

    def intervals(self) -> list[float]:
        """Seconds between consecutive marks, once the last one has passed."""
        if self.device == "cpu":
            return [b - a for a, b in zip(self.marks, self.marks[1:])]
        import cupy  # noqa: PLC0415

        self.marks[-1].synchronize()
        return [
            cupy.cuda.get_elapsed_time(a, b) / 1e3
            for a, b in zip(self.marks, self.marks[1:])
        ]


def _range(device: Device, name: str) -> AbstractContextManager[Any]:
    if device == "cpu":
        return nullcontext()
    from cupyx.profiler import time_range  # noqa: PLC0415

    return time_range(name)


def _steps(
    plan: Schedule,
    operands: Sequence[Any],
    backend: Backend,
    device: Device,
    marks: _Marks,
) -> Any:  # noqa: ANN401
    """`portc._kernels.contract`, marking the end of every step."""
    live = list(operands)
    marks.mark()
    for k, (step, eq) in enumerate(zip(plan.steps, describe(plan))):
        i, j = step.pop
        a, b = live.pop(i), live.pop(j)
        with _range(device, f"step {k} {eq}"):
            if step.gemm is None:
                live.append(backend.mult(a, b, step.a, step.b, step.out))
            else:
                live.append(gemm(a, b, step.gemm))
        del a, b
        marks.mark()
    return live[0]


def _measured_peak(device: Device, call: Callable[[], Any]) -> int:
    """Bytes allocated beyond the inputs while ``call`` runs, its output included."""
    if device == "cpu":
        tracemalloc.start()
        try:
            call()
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    import cupy  # noqa: PLC0415

    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    held = pool.used_bytes()
    call()
    cupy.cuda.Device().synchronize()
    return pool.total_bytes() - held


def _call(
    device: Device, name: str, method: Callable[..., Any], args: Sequence[Any]
) -> Any:  # noqa: ANN401
    with _range(device, name):
        return method(*args)


def _write(f: Any, row: dict[str, Any]) -> None:  # noqa: ANN401
    f.write(json.dumps(row) + "\n")
    f.flush()


@app.command
def kernels(  # noqa: C901, PLR0912
    *,
    device: Device = "gpu",
    backends: tuple[str, ...] = (),
    bonds: tuple[int, ...] = (4, 4, 4000, 4),
    phys: int = 4,
    eta: int = 2000,
    project: tuple[int, ...] = (8, 16, 32, 64, 128),
    sketch: tuple[int, ...] = (96, 192),
    env: tuple[int, ...] = (224,),
    steps: bool = False,
    limit_gb: float = 50.0,
    warmups: int = 2,
    runs: int = 5,
    output: Path = OUT / "kernels.jsonl",
) -> None:
    """Time each kernel, batch and backend on random arrays of the reference shapes.

    A kernel row has the median time, the planned and the measured peak beyond the
    inputs, and the relative difference to the first backend's output; a step row
    has the median time of one pairwise step and whether it ran directly or as a
    GEMM, with the elements that GEMM copies. A (kernel, batch, backend) whose
    planned peak exceeds ``limit_gb`` is skipped and recorded as such.

    Args:
        device: ``gpu`` or ``cpu``.
        backends: The backends to compare, the reference first; ``tensordot`` and
            the native one of the device (TBLIS or cuTENSOR) when omitted.
        bonds: The bond dimensions of the layers.
        phys: The physical leg dimension.
        eta: The sketch size (rows of the projected environment).
        project: Projection batches (rows).
        sketch: Sketch batches (columns).
        env: Environment batches (columns).
        steps: Also time every step of every kernel.
        limit_gb: Skip calls whose planned peak exceeds this many GB.
        warmups: Untimed calls before timing.
        runs: Timed calls; the median is reported.
        output: JSON lines file, appended to.
    """
    xp = _xp(device)
    names = backends or ("tensordot", NATIVE[device])
    contractors = {name: resolve_backend(name, xp) for name in names}
    itemsize = np.dtype(np.complex128).itemsize
    output.parent.mkdir(parents=True, exist_ok=True)
    batches = {"env": env, "sketch": sketch, "project": project}
    eqs = equations(len(bonds))
    with output.open("a") as f:
        _write(f, {"meta": provenance(device, ",".join(names))})
        for kernel, sizes in batches.items():
            eq = {"env": eqs.ltr, "sketch": eqs.rtl_m, "project": eqs.rtl_s}[kernel]
            cores = [_random(xp, (d, d, phys, phys), k) for k, d in enumerate(bonds)]
            proj = _random(xp, (eta, *bonds), 10) if kernel != "env" else None
            terms, _ = parse(eq)
            for b in sizes:
                shapes = _shapes(kernel, b, bonds, phys, eta)
                labels = {
                    c: d
                    for t, s in zip(terms, shapes)
                    for c, d in zip(t, s, strict=True)
                }
                lead = _random(xp, shapes[0], 11)
                omega = _random(xp, shapes[1], 12) if kernel == "env" else None
                args = {
                    "env": (lead, omega, cores),
                    "sketch": (lead, cores, proj),
                    "project": (lead, cores, proj),
                }[kernel]
                operands = (
                    (lead, omega, *cores) if kernel == "env" else (lead, *cores, proj)
                )
                reference = None
                for name, contractor in contractors.items():
                    plan = schedule(eq, shapes, contractor.direct_min)
                    row: dict[str, Any] = {
                        "kernel": kernel,
                        "batch": b,
                        "backend": name,
                        "flops": plan.flops,
                        "steps": describe(plan),
                        "planned_peak_gb": plan.peak * itemsize / GB,
                    }
                    if plan.peak * itemsize > limit_gb * GB:
                        row["status"] = "skipped: planned peak above limit"
                        _write(f, row)
                        logger.info("%s b=%d %s: skipped", kernel, b, name)
                        continue
                    method = getattr(SiteKernels(len(bonds), contractor), kernel)

                    call = partial(_call, device, f"{kernel} {b} {name}", method, args)

                    try:
                        row["measured_peak_gb"] = _measured_peak(device, call) / GB
                        for _ in range(warmups):
                            call()
                        times, out = [], None
                        for _ in range(runs):
                            del out
                            marks = _Marks(device)
                            marks.mark()
                            out = call()
                            marks.mark()
                            times += marks.intervals()
                        if steps:
                            step_times = []
                            for _ in range(runs):
                                marks = _Marks(device)
                                _steps(plan, operands, contractor, device, marks)
                                step_times.append(marks.intervals())
                    except MemoryError as err:  # CuPy's OutOfMemoryError is one
                        row["status"] = f"out of memory: {err}"
                        _write(f, row)
                        logger.info("%s b=%d %s: out of memory", kernel, b, name)
                        continue
                    t = median(times)
                    row |= {
                        "status": "ok",
                        "times_s": times,
                        "median_s": t,
                        "per_unit_s": t / b,
                        "tflops": 8 * plan.flops / t / 1e12,
                    }
                    if reference is None:
                        reference = out
                    else:
                        row["rel_diff"] = float(
                            xp.linalg.norm(out - reference) / xp.linalg.norm(reference)
                        )
                    del out
                    _write(f, row)
                    logger.info(
                        "%s b=%d %s: %.4f s (%.3e s/unit), %.2f TFLOP/s, "
                        "peak %.2f GB (planned %.2f)%s",
                        kernel,
                        b,
                        name,
                        t,
                        t / b,
                        row["tflops"],
                        row["measured_peak_gb"],
                        row["planned_peak_gb"],
                        f", diff {row['rel_diff']:.1e}" if "rel_diff" in row else "",
                    )
                    if not steps:
                        continue
                    for k, (step, step_eq) in enumerate(zip(plan.steps, row["steps"])):
                        st = median(ts[k] for ts in step_times)
                        flops = prod(labels[c] for c in set(step.a) | set(step.b))
                        _write(
                            f,
                            {
                                "kernel": kernel,
                                "batch": b,
                                "backend": name,
                                "step": k,
                                "equation": step_eq,
                                "direct": step.gemm is None,
                                "copied_elements": 0
                                if step.gemm is None
                                else step.gemm.copy_a + step.gemm.copy_b,
                                "flops": flops,
                                "median_s": st,
                                "tflops": 8 * flops / st / 1e12,
                            },
                        )
                        logger.info(
                            "  step %d %s (%s): %.4f s, %.2f TFLOP/s",
                            k,
                            step_eq,
                            "direct" if step.gemm is None else "gemm",
                            st,
                            8 * flops / st / 1e12,
                        )
                del reference, lead, omega, args, operands
                if device == "gpu":
                    xp.get_default_memory_pool().free_all_blocks()


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


class _Capture(logging.Handler):
    """Collect the pass times and out-of-memory splits the sweep logs."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record.getMessage())

    def passes(self, pattern: str) -> list[float]:
        return [
            float(m.group(1))
            for msg in self.records
            if (m := re.search(pattern + r": ([0-9.]+) s", msg))
        ]


@app.command
def sweep(
    directory: Path,
    *,
    backend: str = "auto",
    device: Device = "gpu",
    chi_out: int = 500,
    gpu_memory: str | None = None,
    devices: int = 1,
    repeats: int = 3,
    seed: int = 0,
    save_dir: Path | None = None,
    output: Path = OUT / "sweeps.jsonl",
) -> None:
    """Run ``repeats`` sweeps with one backend.

    Args:
        directory: A stack written by `bench_large` ``generate``.
        backend: The ``backend`` passed to `src`.
        device: ``gpu`` or ``cpu``.
        chi_out: The output bond dimension.
        gpu_memory: GPU budget of each device; detected when omitted.
        devices: The number of GPUs, or of simulated devices on the CPU.
        repeats: Sweeps to run.
        seed: Seed of the sketch, the same for every sweep.
        save_dir: Where to save the output of the last sweep, as
            ``<backend>_g<devices>.npz``.
        output: JSON lines file, appended to.
    """
    sys.path.insert(0, str(HERE))
    from bench_large import _load  # noqa: PLC0415

    xp = _xp(device)
    layers = _load(directory)
    capture = _Capture()
    logging.getLogger("portc").addHandler(capture)
    logging.getLogger("portc").setLevel(logging.DEBUG)
    plans: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        plans.append(make_plan(*args, **kwargs))
        return plans[-1]

    sweep_module.make_plan = spy
    meta = provenance(device, backend)
    output.parent.mkdir(parents=True, exist_ok=True)
    out = None
    with output.open("a") as f:
        for rep in range(repeats):
            if device == "gpu":
                for gpu in range(devices):
                    with xp.cuda.Device(gpu):
                        xp.get_default_memory_pool().free_all_blocks()
            capture.records.clear()
            del out
            start = perf_counter()
            out = src(
                *layers,
                chi_out=chi_out,
                dtype=layers[0][0].dtype,
                seed=seed,
                device=device,
                resources=Resources(gpu_memory, None, None, devices=devices),
                backend=backend,
            )
            seconds = perf_counter() - start
            plan = plans[-1]
            tiers = [s.tier for s in plan.sites]
            row = {
                "backend": backend,
                "device": device,
                "devices": devices,
                "repeat": rep,
                "seconds": seconds,
                "left_to_right_s": capture.passes("Left-to-right sweep"),
                "right_to_left_s": capture.passes("Right-to-left sweep"),
                "oom_splits": sum("Out of memory" in m for m in capture.records),
                "batches": sorted(
                    {(s.env_batch, s.sketch_batch, s.project_batch) for s in plan.sites}
                ),
                "planned_device_peak_gb": plan.device_peak / GB,
                "tiers": {t: tiers.count(t) for t in ("device", "host", "disk")},
                "chi_out": chi_out,
                "stack": str(directory),
                "meta": meta,
            }
            _write(f, row)
            logger.info(
                "%s rep %d: %.1f s, L2R %s, R2L %s, batches %s, planned %.1f GB, "
                "oom splits %d",
                backend,
                rep,
                seconds,
                row["left_to_right_s"],
                row["right_to_left_s"],
                row["batches"],
                row["planned_device_peak_gb"],
                row["oom_splits"],
            )
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez(save_dir / f"{backend}_g{devices}.npz", *out)


@app.command
def distance(
    save_dir: Path,
    *,
    reference: str = "tensordot",
    other: str = "auto",
    devices: int = 1,
    output: Path = OUT / "distances.jsonl",
) -> None:
    """QR distance between the saved outputs of two backends' `sweep`.

    Args:
        save_dir: The ``save_dir`` of both sweeps.
        reference: The backend of the first output.
        other: The backend of the second output.
        devices: The device count of the sweeps to compare.
        output: JSON lines file, appended to.
    """
    sys.path.insert(0, str(HERE))
    from bench_large import _qr_distance  # noqa: PLC0415

    def load(backend: str) -> list[np.ndarray]:
        with np.load(save_dir / f"{backend}_g{devices}.npz") as z:
            return [z[f"arr_{i}"] for i in range(len(z.files))]

    d = _qr_distance(load(reference), load(other))
    logger.info("QR distance %s-%s on %d devices: %.3e", reference, other, devices, d)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as f:
        _write(
            f,
            {
                "devices": devices,
                "reference": reference,
                "other": other,
                "qr_distance": d,
            },
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    app()
