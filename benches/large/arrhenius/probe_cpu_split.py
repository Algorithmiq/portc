"""Measure (devices x BLAS threads = 256) scaling of portc on CPU with AOCL_mt."""

from __future__ import annotations

import argparse
import logging
import os
import resource
from time import perf_counter

import numpy as np

from portc import Resources, src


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
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--n-sites", type=int, default=10)
    p.add_argument("--bond-m", type=int, default=1000)
    p.add_argument("--chi-out", type=int, default=500)
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("portc").setLevel(logging.DEBUG)

    thr = os.environ.get("FLEXIBLAS_NUM_THREADS")
    backend = os.environ.get("FLEXIBLAS")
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
    print(
        f"RESULT backend={backend} devices={args.devices:3d} blas_threads={thr:>3s} "
        f"n={args.n_sites} D3={args.bond_m} chi={args.chi_out}: {dt:.2f} s | maxrss={rss:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
