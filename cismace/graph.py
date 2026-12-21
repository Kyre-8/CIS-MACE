"""Batches of molecules: atoms, coordinates and all intramolecular atom pairs within the cutoff."""
from dataclasses import dataclass

import numpy as np
import torch


def scatter_sum(src, index, n):
    return src.new_zeros((n,) + src.shape[1:]).index_add_(0, index, src)


def scatter_mean(src, index, n):
    count = torch.bincount(index, minlength=n).clamp(min=1).to(src.dtype)
    return scatter_sum(src, index, n) / count.view(-1, *([1] * (src.dim() - 1)))


@dataclass
class Graph:
    """A batch of molecules. ``z`` (atoms,), ``r`` (atoms, 3) in Å, ``i``/``j`` (pairs,) atom indices of the directed
    pairs within the cutoff (i receives from j), ``batch`` (atoms,) molecule of each atom, ``n_mol`` molecules."""
    z: torch.Tensor
    r: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor
    batch: torch.Tensor
    n_mol: int

    def args(self):
        return self.z, self.r, self.i, self.j, self.batch, self.n_mol


def build_graph(z, r, n_atoms, cutoff):
    """Graph of consecutive molecules: ``z`` (atoms,), ``r`` (atoms, 3) and ``n_atoms`` (molecules,), all on one device.
    The pairs are ordered by molecule, then by i, then by j."""
    dev = r.device
    n_atoms = torch.as_tensor(n_atoms, device=dev, dtype=torch.long)
    B, A = len(n_atoms), int(n_atoms.max())
    ar = torch.arange(A, device=dev)
    valid = ar[None] < n_atoms[:, None]                                        # (B, A)
    batch = torch.arange(B, device=dev).repeat_interleave(n_atoms)
    local = torch.full((B, A), -1, dtype=torch.long, device=dev)
    local[valid] = torch.arange(int(n_atoms.sum()), device=dev)
    pairs = valid[:, :, None] & valid[:, None, :] & ~torch.eye(A, dtype=torch.bool, device=dev)
    i = local[:, :, None].expand(B, A, A)[pairs]
    j = local[:, None, :].expand(B, A, A)[pairs]
    keep = (r[j] - r[i]).norm(dim=1) < cutoff
    return Graph(torch.as_tensor(z, device=dev, dtype=torch.long), r, i[keep], j[keep], batch, B)


def graph_from_molecules(molecules, cutoff, device="cpu", dtype=torch.float32):
    """Graph of a list of (atomic numbers, positions in Å) pairs or ``ase.Atoms`` objects."""
    zs, rs = [], []
    for m in molecules:
        if hasattr(m, "get_atomic_numbers"):
            zs.append(np.asarray(m.get_atomic_numbers()))
            rs.append(np.asarray(m.get_positions()))
        else:
            zs.append(np.asarray(m[0]))
            rs.append(np.asarray(m[1]))
    z = torch.as_tensor(np.concatenate(zs), device=device, dtype=torch.long)
    r = torch.as_tensor(np.concatenate(rs), device=device, dtype=dtype)
    return build_graph(z, r, [len(x) for x in zs], cutoff)
