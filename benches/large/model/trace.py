"""Trace one `bench_large` run: per-site time of kernels, collectives and QR.

Port of ``benches/large/jupiter/trace.py`` (branch ``bench/jupiter-gh200``, the
paper's GH200 model) to the kernels that run as `portc._contract` schedules on a
`Backend` instead of opt_einsum:

- the kernels are hooked at `SiteKernels._run`, and their flops are the schedule's
  multiply-adds times 8 for complex dtypes (2 for real ones), as in
  ``bench_backends.py``; the old count was opt_einsum's ``opt_cost`` times 4, the
  same up to steps without a summed index;
- `bench_large._run` takes the backend and returns ``(out, seconds)``; the old
  ``_release``, ``_log_free`` and ``reserve`` are gone;
- records are keyed by rank, taken from the pass and `SiteSource.next` calls;
- ``--device cpu`` times with the host clock instead of CUDA events, to smoke-test
  the hooks and `predict.py` without a GPU (simulated devices).

On the GPU every interval is a pair of CUDA events on the rank's stream. Events do not
synchronize, so the overlap of the sweep is kept; the intervals are read once the run
is over. Labels, per rank, pass and site:

- ``env``, ``sketch``, ``project``, ``first``: the kernels, with their real flops;
- ``gather``, ``scatter``, ``alltoall``, ``allgather_s``, ``allgather_cores``,
  ``allgather_gram``: from the call to the end of the copies, which includes the
  stream waiting for the other ranks;
- ``qr``: `truncated_qr` (rank 0's Householder QR);
- ``cholesky_qr``: `cholesky_qr` on every rank, ``allgather_gram`` included;
- ``span``: the time from one site boundary to the next.

Usage::

    python trace.py STACK --chi-out 2000 --devices 1 --out trace_g1.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(
    0, os.environ.get("BENCH_LARGE_DIR", str(Path(__file__).resolve().parents[1]))
)

import bench_large  # noqa: E402

import portc._group as group_module  # noqa: E402
import portc._kernels as kernels_module  # noqa: E402
import portc._sites as sites_module  # noqa: E402
import portc._sweep as sweep_module  # noqa: E402
from portc import Resources  # noqa: E402
from portc._contract import schedule  # noqa: E402

_local = threading.local()
# Per rank: (pass, site, label, start, end, flops).
_records: dict[int, list[tuple]] = defaultdict(list)
_lock = threading.Lock()
_GPU = True


def _mark() -> object:
    """A point in time on the current stream (GPU) or on the host clock (CPU)."""
    if not _GPU:
        return perf_counter()
    import cupy as cp  # noqa: PLC0415

    event = cp.cuda.Event()
    event.record(cp.cuda.get_current_stream())
    return event


def _elapsed(start: object, end: object) -> float:
    if not _GPU:
        return end - start  # type: ignore[operator]
    import cupy as cp  # noqa: PLC0415

    return cp.cuda.get_elapsed_time(start, end) * 1e-3


def _record(label: str, start: object, end: object, flops: float = 0.0) -> None:
    entry = (
        getattr(_local, "pass_", "?"),
        getattr(_local, "site", -1),
        label,
        start,
        end,
        flops,
    )
    with _lock:
        _records[getattr(_local, "rank", 0)].append(entry)


class _Timed:
    def __init__(self, label: str, flops: float = 0.0) -> None:
        self.label, self.flops = label, flops

    def __enter__(self) -> None:
        self.start = _mark()

    def __exit__(self, *exc: object) -> None:
        _record(self.label, self.start, _mark(), self.flops)


def _install() -> None:
    run = kernels_module.SiteKernels._run

    def traced_run(self, eq, *operands):  # noqa: ANN001, ANN002, ANN202
        names = {
            self.eqs.ltr: "env",
            self.eqs.rtl_m: "sketch",
            self.eqs.rtl_s: "project",
            self.eqs.first: "first",
        }
        shapes = tuple(tuple(op.shape) for op in operands)
        macs = schedule(eq, shapes, self.backend.direct_min).flops
        per_mac = 8 if np.dtype(operands[0].dtype).kind == "c" else 2
        with _Timed(names.get(eq, "kernel"), float(per_mac * macs)):
            return run(self, eq, *operands)

    kernels_module.SiteKernels._run = traced_run

    for name in ("gather", "scatter", "allgather", "alltoall"):
        original = getattr(group_module.DeviceGroup, name)

        def traced(self, *args, _original=original, _name=name, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            label = _name
            if _name == "allgather":
                caller = sys._getframe(1).f_code.co_name  # noqa: SLF001
                labels = {"_upload": "allgather_cores", "gram": "allgather_gram"}
                label = labels.get(caller, "allgather_s")
            with _Timed(label):
                return _original(self, *args, **kwargs)

        setattr(group_module.DeviceGroup, name, traced)

    qr = sweep_module.truncated_qr

    def traced_qr(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        with _Timed("qr"):
            return qr(*args, **kwargs)

    sweep_module.truncated_qr = traced_qr

    cqr = sweep_module.cholesky_qr

    def traced_cqr(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        with _Timed("cholesky_qr"):
            return cqr(*args, **kwargs)

    sweep_module.cholesky_qr = traced_cqr

    for pass_name in ("_left_to_right", "_right_to_left"):
        original = getattr(sweep_module._Sweep, pass_name)

        def traced_pass(self, rank, *args, _original=original, _pass=pass_name, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            _local.rank = rank
            _local.pass_ = _pass.strip("_")
            _local.site = -1
            return _original(self, rank, *args, **kwargs)

        setattr(sweep_module._Sweep, pass_name, traced_pass)

    next_site = sites_module.SiteSource.next

    def traced_next(self, rank=0):  # noqa: ANN001, ANN202
        # The boundary comes first, so that a site owns the upload of its cores.
        _local.rank = rank
        _local.site = getattr(_local, "site", -1) + 1
        mark = _mark()
        _record("boundary", mark, mark)
        return next_site(self, rank)

    sites_module.SiteSource.next = traced_next


def _summarize() -> dict[str, object]:
    """Per rank, pass and site: seconds by label, flops, and the site's span."""
    if _GPU:
        import cupy as cp  # noqa: PLC0415

        for d in range(cp.cuda.runtime.getDeviceCount()):
            with cp.cuda.Device(d):
                cp.cuda.Device(d).synchronize()
    out: dict[str, object] = {}
    for rank, records in sorted(_records.items()):
        boundaries = [r for r in records if r[2] == "boundary"]
        sites: dict[tuple[str, int], dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for pass_, site, label, start, end, flops in records:
            if label == "boundary":
                continue
            sites[pass_, site][label] += _elapsed(start, end)
            if flops:
                sites[pass_, site]["flops"] += flops
        # Span of a site: from its boundary to the next one of this rank.
        for (pass_, site, _, mark, _, _), nxt in zip(boundaries, boundaries[1:]):
            sites[pass_, site]["span"] = _elapsed(mark, nxt[3])
        out[str(rank)] = [
            {"pass": p, "site": s, **values} for (p, s), values in sites.items()
        ]
    return out


def main() -> None:
    """Run the traced sweep and write the run record and the trace as JSON."""
    global _GPU  # noqa: PLW0603
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--chi-out", type=int, default=2000)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--gpu-memory")
    parser.add_argument("--host-memory")
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _GPU = args.device == "gpu"

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("portc").setLevel(logging.DEBUG)
    _install()
    resources = Resources(
        args.gpu_memory, args.host_memory, args.scratch_dir, devices=args.devices
    )
    _, seconds = bench_large._run(
        args.directory,
        args.chi_out,
        resources,
        args.seed,
        device=args.device,
        backend=args.backend,
    )
    record = {
        "gpus": args.devices,
        "seed": args.seed,
        "seconds": seconds,
        "chi_out": args.chi_out,
        "backend": args.backend,
        "device": args.device,
        "trace": _summarize(),
    }
    args.out.write_text(json.dumps(record))
    logging.info("trace written to %s: %.1f s", args.out, seconds)


if __name__ == "__main__":
    main()
