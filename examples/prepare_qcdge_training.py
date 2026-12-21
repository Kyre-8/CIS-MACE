"""Extract distinct QCDGE molecules and prepare their singlet absorption labels."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from cismace.spectrum import gaussian_absorption, gaussian_fwhm


HARTREE_EV = 27.211386245988
KCAL_MOL_PER_HARTREE = 627.509474
AU2D = 2.541746
ELEMENTS = (1, 6, 7, 8, 9)
K = 10
SIGMA_EV = 0.10
STEP_EV = 0.02


def extract_record(group):
    """Use the vertical-excitation calculation's geometry and transition properties."""
    es = group["excited_state"]
    z = es["labels"][()].reshape(-1)
    r = es["coords"][()]
    if not np.isin(z, ELEMENTS).all() or r.shape != (len(z), 3) or not np.isfinite(r).all():
        return None, "unsupported_structure"
    electrons = int(np.where(z > 1, z - 2, 1).sum())
    nocc = electrons // 2
    nvirt = int(np.where(z > 1, 4, 1).sum()) - nocc
    if electrons % 2 or min(16, nocc) * min(16, nvirt) < K:
        return None, "insufficient_singles"
    states = json.loads(es["Info_of_AllExcitedStates"][0])
    singlets = [state for state in states.values() if state["state_type"].lower() == "singlet"]
    if len(singlets) < K:
        return None, "missing_singlet_roots"
    singlets.sort(key=lambda s: float(s["excitation_e_eV"].split()[0]))
    singlets = singlets[:K]
    roots = np.array([int(s["state"]) for s in singlets])
    energies = np.array([float(s["excitation_e_eV"].split()[0]) for s in singlets])
    strengths = np.array([float(s["oscillator_trength"]) for s in singlets])
    electric = es["transition_electric_DM"][()]
    if electric.ndim != 2 or electric.shape[1] != 5 or roots.min() < 1 or roots.max() > len(electric):
        return None, "invalid_transition_table"
    dipoles = electric[roots - 1, :3]
    reported_f = electric[roots - 1, 4]
    computed_f = (2 / 3) * (energies / HARTREE_EV) * (dipoles ** 2).sum(-1)
    if not (np.isfinite(energies).all() and np.isfinite(strengths).all() and np.isfinite(dipoles).all()
            and np.isfinite(reported_f).all() and np.all(energies > 0) and np.all(strengths >= 0)):
        return None, "invalid_optical_labels"
    if not np.allclose(reported_f, strengths, atol=1e-4, rtol=0) or not np.allclose(computed_f, strengths, atol=3e-4, rtol=0):
        return None, "inconsistent_oscillator_strength"
    ground_dipole = es["dipole"][()].reshape(3)
    ground_energy = float(es["Etot"][0, 0])
    if not np.isfinite(ground_energy) or not np.isfinite(ground_dipole).all():
        return None, "invalid_ground_labels"
    return dict(z=z, r=r, energy=energies, f=strengths, tdm=dipoles, roots=roots,
                mu0=ground_dipole / AU2D, e0_native=ground_energy, oscillator_error=float(np.max(np.abs(computed_f - strengths)))), None


def prepare(source, destination, count=20000, seed=0):
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    records, used_inchi, used_smiles = [], set(), set()
    rejected = Counter()
    subset_path = destination / "A_9_subset.hdf5"
    with h5py.File(source, "r") as original, h5py.File(subset_path, "x") as extracted:
        ids = sorted(original.keys(), key=int)
        extracted.attrs["source"] = source.name
        extracted.attrs["selection_seed"] = seed
        for key in rng.permutation(ids):
            key = str(key)
            group = original[key]
            inchi = group.attrs.get("INCHI_RDKIT")
            smiles = group.attrs.get("SMILES_RDKIT_CAN")
            if not inchi or not smiles or inchi in used_inchi or smiles in used_smiles:
                rejected["duplicate_or_missing_identifier"] += 1
                continue
            try:
                record, reason = extract_record(group)
            except (KeyError, TypeError, ValueError, IndexError, json.JSONDecodeError):
                rejected["malformed_record"] += 1
                continue
            if record is None:
                rejected[reason] += 1
                continue
            original.copy(key, extracted, name=key)
            record.update(index=key, inchi=inchi, smiles=smiles)
            records.append(record)
            used_inchi.add(inchi)
            used_smiles.add(smiles)
            if len(records) % 1000 == 0:
                print(f"Extracted {len(records)}/{count}; rejected {sum(rejected.values())}", flush=True)
            if len(records) == count:
                break
    if len(records) != count:
        raise RuntimeError(f"Only found {len(records)} eligible molecules")

    stack = lambda key: np.asarray([r[key] for r in records])
    atom_counts = np.array([len(r["z"]) for r in records])
    offsets = np.concatenate(([0], np.cumsum(atom_counts)))
    energies = stack("energy").astype(np.float32)
    strengths = stack("f").astype(np.float32)
    tdm = stack("tdm").astype(np.float32)
    names = stack("index")
    order = rng.permutation(count)
    subset = np.empty(count, dtype="U5")
    subset[order[:int(.8 * count)]] = "train"
    subset[order[int(.8 * count):int(.9 * count)]] = "val"
    subset[order[int(.9 * count):]] = "test"
    positions = np.empty(count, dtype=np.int64)
    positions[order] = np.arange(count)
    close = np.diff(energies, axis=-1) < 1e-3
    degenerate = np.zeros((count, K), dtype=bool)
    degenerate[:, :-1] |= close
    degenerate[:, 1:] |= close

    low = min(0.0, float(np.floor(float(energies.min()) - 6 * SIGMA_EV)))
    high = np.ceil(float(energies.max()) + 6 * SIGMA_EV)
    grid = np.arange(low, high + STEP_EV / 2, STEP_EV)
    spectra = np.empty((count, len(grid)), dtype=np.float32)
    for start in range(0, count, 128):
        chunk = slice(start, start + 128)
        spectra[chunk] = gaussian_absorption(grid, energies[chunk], strengths[chunk], SIGMA_EV)
    area = np.trapezoid(spectra, grid, axis=-1)
    np.testing.assert_allclose(area, strengths.sum(-1), atol=1e-7, rtol=1e-5)

    np.savez_compressed(destination / "singlets.npz", index=names, smiles=stack("smiles"), inchi=stack("inchi"),
                        Z=np.concatenate([r["z"] for r in records]), R=np.concatenate([r["r"] for r in records]).astype(np.float32),
                        offsets=offsets, subset=subset, split_pos=positions, e_ev=energies, tdm=tdm, f=strengths,
                        source_state=stack("roots"), mu0=stack("mu0").astype(np.float32), deg_S=degenerate,
                        mu_relaxed=np.full((count, K, 3), np.nan, dtype=np.float32), dcas=np.full((count, K, K, 3), np.nan, dtype=np.float32),
                        dqr=np.full((count, K, K, 3), np.nan, dtype=np.float32), near_pole=np.zeros((count, K, K), dtype=bool),
                        grad=np.full((offsets[-1], K + 1, 3), np.nan, dtype=np.float32), spectra=spectra,
                        energy_grid_ev=grid, sigma_ev=SIGMA_EV, fwhm_ev=gaussian_fwhm(SIGMA_EV))
    np.savez_compressed(destination / "ground_state.npz", index=names,
                        e0_ev=stack("e0_native") * HARTREE_EV / KCAL_MOL_PER_HARTREE,
                        e0_native=stack("e0_native"),
                        ok=np.ones(count, dtype=bool), g0=np.full((offsets[-1], 3), np.nan, dtype=np.float32))
    with (destination / "molecule_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "canonical_smiles", "inchi", "atom_count", "subset"])
        writer.writerows(zip(names, stack("smiles"), stack("inchi"), atom_counts, subset))
    metadata = dict(source=source.name, dataset="QCDGE subset A_9 (QM9)", reference="TD-wB97X-D/6-31G*",
                    reference_url="https://doi.org/10.1038/s41597-024-03788-x", selection_seed=seed,
                    selection="Random entries, unique by both RDKit InChI and canonical SMILES; 10 finite positive singlet roots; supported valence space; oscillator labels consistent with transition dipoles",
                    geometries="excited_state/coords from the vertical excitation calculation", count=count,
                    rejected=dict(rejected), split={k: int((subset == k).sum()) for k in ("train", "val", "test")},
                    atoms_range=[int(atom_counts.min()), int(atom_counts.max())], energy_range_ev=[float(energies.min()), float(energies.max())],
                    sigma_ev=SIGMA_EV, grid_step_ev=STEP_EV, grid_points=len(grid), grid_range_ev=[float(grid[0]), float(grid[-1])],
                    max_oscillator_formula_error=float(stack("oscillator_error").max()),
                    max_spectrum_area_error=float(np.max(np.abs(area - strengths.sum(-1)))),
                    ground_energy_unit="source Etot assumed kcal/mol from molecular total-energy magnitude, converted to eV; original values retained; not a training target in spectrum-only mode",
                    missing_properties="Unavailable excited-state relaxed dipoles, interstate dipoles, and gradients are NaN; zero-weight spectrum-only losses")
    (destination / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.count, args.seed)
