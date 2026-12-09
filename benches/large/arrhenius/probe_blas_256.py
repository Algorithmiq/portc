"""Benchmark FlexiBLAS backends on 256 cores for zgemm, QR, and portc N.V.M.U."""

from __future__ import annotations

import argparse
import os
import resource
from time import perf_counter

import numpy as np

from portc import Resources, src
from portc._group import DeviceGroup
from portc._plan import make_plan, resolve_budgets


def bench_zgemm(n: int = 4096, reps: int = 5) -> float:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    b = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    _ = a @ b  # warmup
    times = []
    for _ in range(reps):
        t0 = perf_counter()
        _ = a @ b
        times.append(perf_counter() - t0)
    flops = 8.0 * n**3
    return flops / min(times) / 1e12


def bench_qr(m: int = 32000, n: int = 2000, reps: int = 2) -> tuple[float, float]:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    _ = np.linalg.qr(a, mode="reduced")  # warmup
    times = []
    for _ in range(reps):
        t0 = perf_counter()
        _ = np.linalg.qr(a, mode="reduced")
        times.append(perf_counter() - t0)
    t_best = min(times)
    # Real flops for complex thin QR: 8 * (2*m*n^2 - 2/3*n^3)
    flops = 8.0 * (2.0 * m * n**2 - (2.0 / 3.0) * n**3)
    return t_best, flops / t_best / 1e12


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


def bench_portc(n_sites: int, bond_m: int, chi_out: int) -> float:
    layers = make_nvmu(n_sites, bond_m)
    t0 = perf_counter()
    _ = src(*layers, chi_out=chi_out, dtype=np.complex128, seed=0, device="cpu")
    return perf_counter() - t0


def show_full_plans() -> None:
    """Print portc make_plan for the flagship n=50, D3=4000, chi=2000 benchmark."""
    n_sites, bond, bond_m, phys, chi_out = 50, 4, 4000, 4, 2000
    shapes_by_site = []
    core_bytes = []
    for j in range(n_sites):
        s_site = []
        b_site = 0
        for idx in range(4):
            d = bond_m if idx == 2 else bond
            left = 1 if j == 0 else d
            right = 1 if j == n_sites - 1 else d
            s_site.append((left, right, phys, phys))
            b_site += left * right * phys * phys * 16
        shapes_by_site.append(tuple(s_site))
        core_bytes.append(b_site)

    group = DeviceGroup("cpu", 1)
    for label, host_mem in [("fat (2700GB)", "2700GB"), ("cpu (680GB)", "680GB")]:
        budgets = resolve_budgets(Resources(host_memory=host_mem), group)
        plan = make_plan(
            shapes_by_site,
            core_bytes,
            chi_out,
            np.dtype("complex128"),
            budgets,
            devices=1,
        )
        tiers = [s.tier for s in plan.sites]
        print(
            f"Plan [{label}]: device_peak={plan.device_peak / 1e9:.1f}GB, "
            f"host_peak={plan.host_peak / 1e9:.1f}GB, disk={plan.disk_bytes / 1e9:.1f}GB, "
            f"tiers={{dev:{tiers.count('device')}, host:{tiers.count('host')}, disk:{tiers.count('disk')}}}"
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default=os.environ.get("FLEXIBLAS", "default"))
    p.add_argument("--n-sites", type=int, default=10)
    p.add_argument("--bond-m", type=int, default=1000)
    p.add_argument("--chi-out", type=int, default=500)
    p.add_argument("--skip-micro", action="store_true")
    p.add_argument("--show-plans", action="store_true")
    args = p.parse_args()

    threads = os.environ.get("FLEXIBLAS_NUM_THREADS") or os.environ.get(
        "OMP_NUM_THREADS"
    )
    print(f"=== backend={args.backend} threads={threads} ===", flush=True)
    if not args.skip_micro:
        gemm_tf = bench_zgemm(4096, reps=5)
        qr_s, qr_tf = bench_qr(32000, 2000, reps=2)
        print(
            f"zgemm(4096)={gemm_tf:.2f} TFLOP/s | qr(32000x2000)={qr_s:.3f}s ({qr_tf:.2f} TFLOP/s)",
            flush=True,
        )
    t_src = bench_portc(args.n_sites, args.bond_m, args.chi_out)
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(
        f"portc N.V.M.U (n={args.n_sites}, D3={args.bond_m}, chi={args.chi_out}, c128): "
        f"{t_src:.2f} s | maxrss={rss_gb:.2f} GB",
        flush=True,
    )
    if args.show_plans:
        show_full_plans()


if __name__ == "__main__":
    main()
