"""Measure true 256-core GEMM ceiling and NUMA-interleaved portc speed on EPYC 9755."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import resource
from time import perf_counter

import numpy as np

from portc import Resources, src


def enable_numa_interleave(n_nodes: int = 8) -> int:
    libc = ctypes.CDLL("libc.so.6")
    mask = ctypes.c_ulong((1 << n_nodes) - 1)
    # x86_64 Linux: SYS_set_mempolicy = 238, MPOL_INTERLEAVE = 3
    return int(libc.syscall(238, 3, ctypes.byref(mask), n_nodes + 1))


def bench_gemm(
    dtype: type, flop_mul: float, n: int, reps: int = 3
) -> tuple[float, float]:
    a = np.ones((n, n), dtype=dtype)
    b = np.ones((n, n), dtype=dtype)
    _ = a @ b  # warmup
    times = []
    for _ in range(reps):
        t0 = perf_counter()
        _ = a @ b
        times.append(perf_counter() - t0)
    dt = min(times)
    return flop_mul * (n**3) / dt / 1e12, dt


def make_nvmu(n_sites: int, bond_m: int, bond: int = 4, phys: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    layers = []
    for idx in range(4):
        chi = bond_m if idx == 2 else bond
        scale = 1.0 / np.sqrt(chi * phys)
        train = []
        for j in range(n_sites):
            left = () if j == 0 else (chi,)
            right = () if j == n_sites - 1 else (chi,)
            shape = (*left, *right, phys, phys)
            arr = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale
            train.append(arr)
        layers.append(train)
    return layers


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["gemm", "portc"], required=True)
    p.add_argument("--interleave", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--devices", type=int, default=16)
    p.add_argument("--n-sites", type=int, default=10)
    p.add_argument("--bond-m", type=int, default=1000)
    p.add_argument("--chi-out", type=int, default=500)
    args = p.parse_args()

    if args.interleave:
        rc = enable_numa_interleave(8)
        if rc != 0:
            print(f"WARNING: set_mempolicy failed rc={rc}", flush=True)

    if args.mode == "gemm":
        print(f"=== GEMM [{args.label}] interleave={args.interleave} ===", flush=True)
        for n in (8192, 16384):
            tf, dt = bench_gemm(np.float64, 2.0, n, reps=3)
            print(f"  dgemm({n:5d}): {tf:6.2f} TFLOP/s ({dt:.3f}s)", flush=True)
        for n in (4096, 8192, 12288):
            tf, dt = bench_gemm(np.complex128, 8.0, n, reps=3)
            print(f"  zgemm({n:5d}): {tf:6.2f} TFLOP/s ({dt:.3f}s)", flush=True)
        return

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("portc").setLevel(logging.DEBUG)
    layers = make_nvmu(args.n_sites, args.bond_m)
    t0 = perf_counter()
    _ = src(
        *layers,
        chi_out=args.chi_out,
        dtype=np.complex128,
        seed=0,
        device="cpu",
        resources=Resources(devices=args.devices),
    )
    dt = perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    thr = os.environ.get("FLEXIBLAS_NUM_THREADS")
    print(
        f"PORTC [{args.label}] interleave={args.interleave} dev={args.devices:2d} "
        f"thr={thr:>3s} n={args.n_sites} D3={args.bond_m} chi={args.chi_out}: "
        f"{dt:.2f} s | maxrss={rss:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
