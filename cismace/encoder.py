"""MACE atomic features (scalars and vectors) for the CIS head."""
import numpy as np
import torch
from torch import nn

ELEMENTS = (1, 6, 7, 8, 9)                                                     # H, C, N, O, F


def cueq_available():
    try:
        from mace.modules.wrapper_ops import CuEquivarianceConfig
        return bool(CuEquivarianceConfig(enabled=True, layout="ir_mul", group="O3_e3nn").enabled)
    except Exception:
        return False


class FeatureNorm(nn.Module):
    """LayerNorm of the scalars; the vectors are divided by their RMS norm over channels (rotation invariant), times a
    learned weight per channel. eps is added to the mean square before the root."""

    def __init__(self, channels, eps=1.0):
        super().__init__()
        self.ln = nn.LayerNorm(channels)
        self.v_weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, s, v):
        rms = torch.sqrt((v ** 2).sum(1).mean(-1, keepdim=True) + self.eps)    # (atoms, 1)
        return self.ln(s), v / rms[:, None, :] * self.v_weight


class MACEEncoder(nn.Module):
    """MACE interaction and product blocks (mace-torch 0.3.16) without an energy readout.

    RealAgnosticInteractionBlock first and residual blocks after, max_ell 2, correlation 3, 8 Bessel functions, polynomial
    cutoff envelope of order 5, average number of neighbours 10, hidden irreps C×0e + C×1o, and the last layer keeps its
    vectors. Returns the scalars (atoms, C) and vectors (atoms, 3, C) of the last layer, in x, y, z order, and the scalars
    of all layers (atoms, C × layers).

    cueq=True runs the blocks on NVIDIA cuEquivariance (layout ir_mul), the same model up to the layout of its weights;
    weights are stored in the e3nn layout and converted when the model is built (see ``cismace.pretrained``).
    """

    def __init__(self, channels=128, n_layers=2, cutoff=5.0, max_ell=2, correlation=3, num_bessel=8, avg_num_neighbors=10.0,
                 elements=ELEMENTS, cueq=False):
        super().__init__()
        torch.serialization.add_safe_globals([slice])                         # e3nn 0.4.4 keeps python slices in its constants
        from e3nn import o3
        from mace import modules
        from mace.modules.blocks import RealAgnosticInteractionBlock, RealAgnosticResidualInteractionBlock
        self.settings = dict(channels=channels, n_layers=n_layers, cutoff=cutoff, max_ell=max_ell, correlation=correlation,
                             num_bessel=num_bessel, avg_num_neighbors=avg_num_neighbors, elements=tuple(elements))
        z2idx = torch.full((max(elements) + 1,), -1, dtype=torch.long)
        for k, zz in enumerate(elements):
            z2idx[zz] = k
        self.register_buffer("z2idx", z2idx, persistent=False)
        self.n_el, self.C = len(elements), channels
        cfg = None
        if cueq:
            from mace.modules.wrapper_ops import CuEquivarianceConfig
            cfg = CuEquivarianceConfig(enabled=True, layout="ir_mul", group="O3_e3nn", optimize_all=True, conv_fusion=False)
            if not cfg.enabled:
                raise RuntimeError("cuequivariance is not installed (pip install 'cis-mace[cueq]')")
        self.cueq = bool(cueq)
        self.mace = modules.MACE(r_max=cutoff, num_bessel=num_bessel, num_polynomial_cutoff=5, max_ell=max_ell,
                                 interaction_cls=RealAgnosticResidualInteractionBlock, interaction_cls_first=RealAgnosticInteractionBlock,
                                 num_interactions=n_layers, num_elements=len(elements),
                                 hidden_irreps=o3.Irreps(f"{channels}x0e+{channels}x1o"), MLP_irreps=o3.Irreps("16x0e"),
                                 atomic_energies=np.zeros(len(elements)), avg_num_neighbors=avg_num_neighbors,
                                 atomic_numbers=list(elements), correlation=correlation, gate=torch.nn.functional.silu,
                                 keep_last_layer_irreps=True, cueq_config=cfg)
        self.mace.readouts = nn.ModuleList()                                  # features only
        sh = o3.spherical_harmonics(1, torch.eye(3), normalize=True)          # (axis, component)
        perm = sh.abs().argmax(1)                                             # e3nn's l = 1 order → x, y, z
        self.register_buffer("perm", perm, persistent=False)

    def forward(self, z, r, i, j):
        m = self.mace
        attrs = torch.nn.functional.one_hot(self.z2idx[z], self.n_el).to(r.dtype)
        edge_index = torch.stack([j, i])                                      # sender j, receiver i
        vec = r[i] - r[j]
        lengths = vec.norm(dim=-1, keepdim=True)
        node = m.node_embedding(attrs)
        edge_attrs = m.spherical_harmonics(vec)
        edge_feats, cut = m.radial_embedding(lengths, attrs, edge_index, m.atomic_numbers)
        scalars = []
        for k, (inter, prod) in enumerate(zip(m.interactions, m.products)):
            node, sc = inter(node_attrs=attrs, node_feats=node, edge_attrs=edge_attrs, edge_feats=edge_feats, edge_index=edge_index,
                             cutoff=cut, first_layer=(k == 0))
            node = prod(node_feats=node, sc=sc, node_attrs=attrs)
            scalars.append(node[:, :self.C])                                  # the 0e block comes first in both layouts
        C, n = self.C, len(node)
        if self.cueq:                                                         # vectors stored as (3, C) → (C, 3)
            v = node[:, C:].reshape(n, 3, C).transpose(1, 2)
        else:
            v = node[:, C:].reshape(n, C, 3)
        return node[:, :C], v[:, :, self.perm].transpose(1, 2), torch.cat(scalars, 1)
