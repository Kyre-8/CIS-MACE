"""Command-line entry points: ``cismace-predict`` and ``cismace-train``."""
import argparse
import json
import sys

import numpy as np


def _jsonable(res):
    return {k: np.asarray(v).tolist() for k, v in res.items()}


def predict_main(argv=None):
    ap = argparse.ArgumentParser(prog="cismace-predict", description="Excited-state properties of molecules in .xyz files (all frames).")
    ap.add_argument("xyz", nargs="+", help="input files (any format ASE reads; every frame is a molecule)")
    ap.add_argument("--model", default="cis-mace-paper-s0", help="name of released weights or a path to a .pt file")
    ap.add_argument("--gradients", nargs="*", default=[], metavar="STATE", help="states for gradients, e.g. S0 S1 T1")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--no-cueq", action="store_true", help="use e3nn even when cuEquivariance is installed")
    ap.add_argument("--singlets-only", action="store_true", help="evaluate only singlet states")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("-o", "--output", default="-", help="output .json or .npz (default: JSON on stdout)")
    a = ap.parse_args(argv)
    from ase.io import read
    from . import load_model, predict
    mols, names = [], []
    for path in a.xyz:
        frames = read(path, index=":")
        mols += frames
        names += [f"{path}:{k}" for k in range(len(frames))]
    model = load_model(a.model, device=a.device, cueq=False if a.no_cueq else "auto")
    res = predict(model, mols, gradients=a.gradients, triplets=False if a.singlets_only else None, batch_size=a.batch_size)
    if a.output.endswith(".npz"):
        arrays = {}
        for name, r in zip(names, res):
            for k, v in r.items():
                arrays[f"{name}/{k}"] = v
        np.savez(a.output, **arrays)
    else:
        text = json.dumps({name: _jsonable(r) for name, r in zip(names, res)}, indent=1)
        if a.output == "-":
            sys.stdout.write(text + "\n")
        else:
            with open(a.output, "w") as f:
                f.write(text + "\n")


def train_main(argv=None):
    from .training.trainer import main
    main(argv)


if __name__ == "__main__":
    predict_main()
