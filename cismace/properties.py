"""State properties from the CIS amplitudes: transition dipoles, excited-state dipoles, excited-to-excited transition
dipoles, spin–orbit couplings, and the ground-state dipole."""
import math

import torch
from torch import nn

from .graph import scatter_mean, scatter_sum
from .hamiltonian import MAX_Z

BOHR = 0.52917721                                                              # Å
E_ANGSTROM_TO_DEBYE = 4.80320
ZETA_START = {6: 28.0, 7: 76.0, 8: 151.0, 9: 270.0}                            # cm⁻¹, valence p shell


class GatedEquivariant(nn.Module):
    """(s, v) → (s', v'): vectors mixed linearly and scaled by gates from the scalars and vector norms."""

    def __init__(self, F_in, F_hidden, s_out, v_out, scalar_act=True):
        super().__init__()
        self.Wnorm = nn.Linear(F_in, F_hidden, bias=False)
        self.Wout = nn.Linear(F_in, v_out, bias=False)
        self.mlp = nn.Sequential(nn.Linear(F_in + F_hidden, F_hidden), nn.SiLU(), nn.Linear(F_hidden, s_out + v_out))
        self.s_out = s_out
        self.act = nn.SiLU() if scalar_act else nn.Identity()

    def forward(self, s, v):
        x = self.mlp(torch.cat([s, torch.sqrt((self.Wnorm(v) ** 2).sum(1) + 1e-8)], -1))
        return self.act(x[:, :self.s_out]), x[:, None, self.s_out:] * self.Wout(v)


class GroundStateDipole(nn.Module):
    """μ_S0 = Σ_A (q_A r_A + d_A) with latent charges q_A summing to zero and atomic dipoles d_A (output × dipole_scale = Debye)."""

    def __init__(self, F):
        super().__init__()
        self.b1 = GatedEquivariant(F, F, F // 2, F // 2)
        self.b2 = GatedEquivariant(F // 2, F // 2, 1, 1, scalar_act=False)

    def forward(self, s, v, r, batch, n_mol):
        q, d = self.b2(*self.b1(s, v))
        q = q - scatter_mean(q, batch, n_mol)[batch]
        r = r - scatter_mean(r, batch, n_mol)[batch]
        return scatter_sum(q[:, None, :] * r[:, :, None] + d, batch, n_mol)[:, :, 0]


def dipole_operator(rc, ell, put):
    """Dipole matrix on the basis (mol, N, N, 3), e·Å about the geometric centre: atom positions on the diagonal and a learned
    s–p length ℓ_A on each heavy atom, nothing between atoms."""
    eye = torch.eye(3, device=rc.device, dtype=rc.dtype)
    don = rc.new_zeros(len(rc), 4, 4, 3)
    don[:, 0, 0] = rc
    don[:, 0, 1:] = ell[:, :, None] * eye
    don[:, 1:, 0] = ell[:, :, None] * eye
    don[:, 1:, 1:] = eye[None, :, :, None] * rc[:, None, None, :]
    return put(put.on, don)


class StateDipoles(nn.Module):
    """CIS (unrelaxed) dipoles with three learned overall gains (transition, excited-state change, excited-to-excited):
    μ_0n = √2 Σ_ia Y_ia,n d_ia; Δμ_n and μ_nm = Σ_iab Y_ia,n Y_ib,m d_ab − Σ_ija Y_ia,n Y_ja,m d_ij with the charge of the electron."""

    def __init__(self):
        super().__init__()
        self.log_gain = nn.Parameter(torch.zeros(3))

    def blocks(self, dm, Co, Cv):
        dC = torch.einsum("bmnc,bna->bmac", dm, Cv)
        d_ov = torch.einsum("bmi,bmac->biac", Co, dC)
        d_vv = torch.einsum("bma,bmdc->badc", Cv, dC)
        d_oo = torch.einsum("bmi,bmnc,bnj->bijc", Co, dm, Co)
        return d_ov, d_vv, d_oo

    def transition(self, Y, d_ov):
        """S0 → Sn transition dipoles (mol, K, 3) in atomic units (e·bohr)."""
        g = self.log_gain.exp()
        return g[0] * 2 ** 0.5 * torch.einsum("biak,biac->bkc", Y, d_ov) / BOHR

    def state_matrix(self, Y, d_vv, d_oo):
        """(mol, K, K, 3) in Debye: Δμ_n on the diagonal (add the ground-state dipole), μ_nm off it."""
        g = self.log_gain.exp()
        K = Y.shape[-1]
        X = torch.einsum("biam,bidn,badc->bmnc", Y, Y, d_vv) - torch.einsum("biam,bjan,bijc->bmnc", Y, Y, d_oo)
        diag = torch.eye(K, device=Y.device, dtype=Y.dtype)[None, :, :, None]
        return -E_ANGSTROM_TO_DEBYE * X * (diag * g[1] + (1 - diag) * g[2])


class SpinOrbit(nn.Module):
    """Spin–orbit couplings (cm⁻¹, Cartesian components of the reduced vector) between S0, the singlets and the triplets.

    One-centre operator on the valence p shell of the heavy atoms, h^k_pq = Σ_A ζ_A (c_p^A × c_q^A)_k, plus a three-centre term
    h3^k_pq = Σ_{A≠B} (c_p^A · c_q^B) Ω_AB,k with Ω_AB = Σ_C κ_C w(r_CA) w(r_CB) (r̂_CA × r̂_CB) over the bonded heavy neighbours A, B of
    each heavy atom C (w a cosine cut-off at 1.9 Å). S0–Tm = g₀ Σ_ia Y^T_ia,m h_ia;
    Sn–Tm = g₁ (Σ_iab Y_ia,n Y^T_ib,m h_ab − c_oo Σ_ija Y_ia,n Y^T_ja,m h_ji)."""

    cutoff3 = 1.9                                                              # Å

    def __init__(self):
        super().__init__()
        zeta, kappa = torch.ones(MAX_Z), torch.zeros(MAX_Z)
        for Z, val in ZETA_START.items():
            zeta[Z], kappa[Z] = val, 0.01 * val
        self.log_zeta = nn.Parameter(zeta.log())
        self.log_gain = nn.Parameter(torch.zeros(2))                           # S0–T and Sn–Tm
        self.c_oo = nn.Parameter(torch.tensor(1.0))
        self.kappa = nn.Parameter(kappa)

    def three_centre(self, z, batch, r, i, j, po, pv, heavy, n_mol):
        dev = z.device
        hpos = torch.full((len(z),), -1, dtype=torch.long, device=dev)
        hpos[heavy] = torch.arange(int(heavy.sum()), device=dev)
        d = r[j] - r[i]
        dist = d.norm(dim=1)
        keep = heavy[i] & heavy[j] & (dist < self.cutoff3)
        src, dst, dv, dd = i[keep], j[keep], d[keep], dist[keep]
        order = torch.argsort(src, stable=True)
        src, dst, dv, dd = src[order], dst[order], dv[order], dd[order]
        mo, mv = po.shape[2], pv.shape[2]
        if len(src) == 0:
            zeros = lambda a, b: po.new_zeros(n_mol, 3, a, b)
            return zeros(mo, mv), zeros(mo, mo), zeros(mv, mv)
        counts = torch.bincount(src, minlength=len(z))
        start = torch.cumsum(counts, 0) - counts
        n_e = counts[src]                                                      # bonds of each bond's centre
        e1 = torch.repeat_interleave(torch.arange(len(src), device=dev), n_e)
        e2 = start[src][e1] + torch.arange(len(e1), device=dev) - torch.repeat_interleave(torch.cumsum(n_e, 0) - n_e, n_e)
        m = e1 != e2
        e1, e2 = e1[m], e2[m]
        C, A, B = src[e1], dst[e1], dst[e2]
        w = lambda x: 0.5 * (torch.cos(math.pi * x / self.cutoff3) + 1)
        u1, u2 = dv[e1] / dd[e1, None], dv[e2] / dd[e2, None]
        omega = (self.kappa[z[C]] * w(dd[e1]) * w(dd[e2]))[:, None] * torch.linalg.cross(u1, u2, dim=1)
        pa, pb, mol = hpos[A], hpos[B], batch[C]
        to_mol = lambda t: t.new_zeros(n_mol, *t.shape[1:]).index_add_(0, mol, t)
        blk = lambda x, y: to_mol(omega[:, :, None, None] * torch.einsum("tai,taj->tij", x[pa], y[pb])[:, None])
        return blk(po, pv), blk(po, po), blk(pv, pv)

    def forward(self, z, batch, idx, Co, Cv, n_mol, Y, Yt, r, i, j):
        """S0–T (mol, K, 3) and S–T (mol, K singlets, K triplets, 3)."""
        heavy = z > 1
        at, rows = batch[heavy], idx[heavy]
        po, pv = Co[at[:, None], rows[:, 1:]], Cv[at[:, None], rows[:, 1:]]   # (heavy, 3, mo), (heavy, 3, mv)
        zeta = self.log_zeta[z[heavy]].exp()[:, None, None, None]

        def cross(a, b):
            return zeta * torch.linalg.cross(a[:, :, :, None].expand(-1, -1, -1, b.shape[2]), b[:, :, None, :].expand(-1, -1, a.shape[2], -1), dim=1)

        to_mol = lambda t: t.new_zeros(n_mol, *t.shape[1:]).index_add_(0, at, t)
        h_ov, h_oo, h_vv = to_mol(cross(po, pv)), to_mol(cross(po, po)), to_mol(cross(pv, pv))
        t_ov, t_oo, t_vv = self.three_centre(z, batch, r, i, j, po, pv, heavy, n_mol)
        h_ov, h_oo, h_vv = h_ov + t_ov, h_oo + t_oo, h_vv + t_vv
        g = self.log_gain.exp()
        soc0 = g[0] * torch.einsum("xiam,xkia->xmk", Yt, h_ov)
        soc = g[1] * (torch.einsum("xian,xibm,xkab->xnmk", Y, Yt, h_vv) - self.c_oo * torch.einsum("xian,xjam,xkji->xnmk", Y, Yt, h_oo))
        return soc0, soc
