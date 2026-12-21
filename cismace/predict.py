"""Batched prediction for lists of molecules, with gradients by automatic differentiation."""
import contextlib
import re

import numpy as np
import torch

from .graph import graph_from_molecules

HARTREE = 27.211386245988                                                      # eV


@contextlib.contextmanager
def fp32_matmul():
    """Full FP32 matrix products on GPUs (TF32 moves CIS energies by up to ~0.01 eV)."""
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def parse_state(label):
    """"S0" → ("S", 0), "S1" → ("S", 1), "T2" → ("T", 2)."""
    m = re.fullmatch(r"([ST])(\d+)", label)
    if not m or (m.group(1) == "T" and int(m.group(2)) == 0):
        raise ValueError(f"state label {label!r}: use S0, S1, …, T1, T2, …")
    return m.group(1), int(m.group(2))


def oscillator_strength(energy_ev, tdm_au):
    """f = 2/3 ΔE |μ|² in atomic units."""
    return 2.0 / 3.0 * energy_ev / HARTREE * (tdm_au ** 2).sum(-1)


def predict(model, molecules, gradients=(), triplets=None, batch_size=25):
    """Predictions for a list of molecules (``ase.Atoms`` or (atomic numbers, positions in Å) pairs), one dict of numpy arrays
    per molecule. ``gradients`` lists states whose energy gradients are wanted (eV/Å): "S0" gives ∇E_S0, "Sn" and "Tn" give the
    gradients of the excitation energies, ∇(E_n − E_S0); add ∇E_S0 for the gradient of the state's total energy."""
    if triplets is None:
        triplets = getattr(model, "metadata", {}).get("triplets", True)
    cisd = getattr(model, "metadata", {}).get("cisd", False)
    variational = bool(getattr(model, "ci_rank", 0))
    if cisd or variational:
        if triplets or gradients:
            raise ValueError("Post-CIS/variational CI prediction currently supports singlet energies and optical properties")
        from ase import Atoms
        from .cisd import correct_singlet_outputs, physical_integrals
        batch_size = 1  # Different molecules may have different valence dimensions.
    want = [parse_state(s) for s in gradients]
    K = model.n_states
    for kind, n in want:
        if n > K:
            raise ValueError(f"{kind}{n}: the model has {K} states")
        if kind == "T" and not triplets:
            raise ValueError("triplet gradients need triplets=True")
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    results = []
    with fp32_matmul():
        for start in range(0, len(molecules), batch_size):
            g = graph_from_molecules(molecules[start:start + batch_size], model.cutoff, dev, dtype)
            n_atoms = torch.bincount(g.batch, minlength=g.n_mol).tolist()
            if want:
                g.r.requires_grad_(True)
                with torch.enable_grad():
                    out = model(g, triplets=triplets)
                    grads = {}
                    for q, (kind, n) in enumerate(want):
                        e = out["energy_s0_residual"] if n == 0 else out["singlet_energy" if kind == "S" else "triplet_energy"][:, n - 1]
                        grads[f"{kind}{n}"] = torch.autograd.grad(e.sum(), g.r, retain_graph=q < len(want) - 1)[0].detach()
            else:
                with torch.no_grad():
                    if cisd or variational:
                        molecule = molecules[start]
                        if not isinstance(molecule, Atoms):
                            molecule = Atoms(numbers=molecule[0], positions=molecule[1])
                        packed, lowdin = physical_integrals(molecule)
                        integrals = (torch.as_tensor(packed, device=dev, dtype=dtype)[None], torch.as_tensor(lowdin, device=dev, dtype=dtype)[None])
                    if variational:
                        out = model(g, triplets=False, ci_integrals=integrals)
                    else:
                        out = model(g, triplets=triplets, cis_reference=cisd)
                        if cisd:
                            out = correct_singlet_outputs(out, *integrals, model.metadata["cisd_eta_ev"],
                                                         sort_roots=model.metadata.get("cisd_sort_roots", False))
                grads = {}
            out = {k: v.detach() for k, v in out.items()}
            out["oscillator_strength"] = oscillator_strength(out["singlet_energy"], out["transition_dipole"]) if "transition_dipole" in out else None
            bounds = np.cumsum([0] + n_atoms)
            for b in range(g.n_mol):
                res = {k: v[b].cpu().numpy() for k, v in out.items() if v is not None}
                for key, gr in grads.items():
                    res[f"gradient_{key}"] = gr[bounds[b]:bounds[b + 1]].cpu().numpy()
                results.append(res)
    return results

