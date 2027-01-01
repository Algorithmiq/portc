"""Time staging the cores of a stack into a page-locked buffer, as `SiteSource` does.

Every site's cores are copied with ``np.copyto`` from their memory maps into one
page-locked buffer, by one thread (as the sweep does) or by several, each copying a
block of rows. No GPU work. Reports GB/s per thread count over ``--sites`` bulk
sites.

Usage::

    python staging.py STACK --threads 1 2 4 8 16 --sites 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cupyx
import numpy as np

sys.path.insert(
    0, os.environ.get("BENCH_LARGE_DIR", str(Path(__file__).resolve().parents[1]))
)
import bench_large


def main() -> None:
    """Time the staging copy for every thread count and print the rates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--sites", type=int, default=20)
    args = parser.parse_args()
    layers = bench_large._load(args.directory)
    sites = [list(cores) for cores in zip(*layers)][1 : 1 + args.sites]
    biggest = max(sum(c.nbytes for c in site) for site in sites)
    buffer = cupyx.empty_pinned(biggest, dtype=np.uint8)
    buffer[:] = 0  # fault the pages in once
    out = {}
    for n in args.threads:
        pool = ThreadPoolExecutor(n)

        def copy(src: np.ndarray, dst: np.ndarray, lo: int, hi: int) -> None:
            np.copyto(dst[lo:hi], src[lo:hi])

        total, start = 0, perf_counter()
        for site in sites:
            offset, futures = 0, []
            for core in site:
                dst = (
                    buffer[offset : offset + core.nbytes]
                    .view(core.dtype)
                    .reshape(core.shape)
                )
                rows = core.shape[0]
                step = -(-rows // n)
                futures += [
                    pool.submit(copy, core, dst, lo, min(lo + step, rows))
                    for lo in range(0, rows, step)
                ]
                offset += core.nbytes
            for f in futures:
                f.result()
            total += offset
        seconds = perf_counter() - start
        pool.shutdown()
        out[n] = {"gb": total / 1e9, "seconds": seconds, "gbs": total / seconds / 1e9}
        print(
            f"threads {n:2d}: {total / 1e9:.1f} GB in {seconds:.2f} s = {total / seconds / 1e9:.2f} GB/s",
            flush=True,
        )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
