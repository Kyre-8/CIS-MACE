"""Precompute genuine AO integrals for homogeneous or mixed-size geometry sets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ase import Atoms
import numpy as np

from cismace.cisd import physical_integrals


def one(item):
    from pyscf import lib
    lib.num_threads(1)
    numbers, coordinates = item
    return physical_integrals(Atoms(numbers=numbers, positions=coordinates))


def prepare(dataset, destination, workers):
    with np.load(dataset) as data:
        index, offsets, z, r = (data[key] for key in ("index", "offsets", "Z", "R"))
    basis_sizes = np.add.reduceat(np.where(z > 1, 4, 1), offsets[:-1]).astype(np.int64)
    nocc = (np.add.reduceat(np.where(z > 1, z - 2, 1), offsets[:-1]) // 2).astype(np.int64)
    pairs = basis_sizes * (basis_sizes + 1) // 2
    eri_offsets = np.concatenate(([0], np.cumsum(pairs * (pairs + 1) // 2)))
    lowdin_offsets = np.concatenate(([0], np.cumsum(basis_sizes ** 2)))
    destination.mkdir(parents=True, exist_ok=False)
    eri = np.lib.format.open_memmap(destination / "eri_s8.npy", mode="w+", dtype="float32", shape=(int(eri_offsets[-1]),))
    lowdin = np.lib.format.open_memmap(destination / "lowdin.npy", mode="w+", dtype="float32", shape=(int(lowdin_offsets[-1]),))
    samples = ((z[start:stop], r[start:stop]) for start, stop in zip(offsets[:-1], offsets[1:]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (values, overlap) in enumerate(pool.map(one, samples, chunksize=2)):
            if overlap.shape != (basis_sizes[i], basis_sizes[i]) or values.size != eri_offsets[i+1] - eri_offsets[i]:
                raise ValueError(f"Unexpected AO dimensions for molecule {index[i]}")
            eri[eri_offsets[i]:eri_offsets[i+1]] = values
            lowdin[lowdin_offsets[i]:lowdin_offsets[i+1]] = overlap.ravel()
            if (i + 1) % 1000 == 0:
                print(f"Integrals {i+1}/{len(index)}", flush=True)
    eri.flush()
    lowdin.flush()
    np.save(destination / "basis_sizes.npy", basis_sizes)
    np.save(destination / "nocc.npy", nocc)
    np.save(destination / "eri_offsets.npy", eri_offsets)
    np.save(destination / "lowdin_offsets.npy", lowdin_offsets)
    # Write the index last, so incomplete caches cannot be consumed by training.
    np.save(destination / "index.npy", index)
    print(f"CIS(D) cache ready: {len(index)} geometries; {eri.size} total packed ERIs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.dataset, args.destination, args.workers)
