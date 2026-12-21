"""Effective Fock matrix, two-electron integrals and singlet/triplet CIS in a fixed active space.

Minimal valence basis: an s function and three p functions on every heavy atom (C, N, O, F) and an s function on every
hydrogen. All matrices are built from equivariant blocks, so orbitals and states rotate with the molecule.
Energies inside the head are in head units (eV = head units × energy_scale; the CIS matrix also gets energy_shift).
"""
import math

import torch
from torch import nn

from .graph import scatter_sum
from .linalg import BroadenedEigh, SymInvSqrt

# STO-3G valence exponents (bohr⁻²) of H 1s and the 2sp shell of C, N, O, F; Hoffmann's valence ionisation energies (eV), s and p
STO3G_EXPONENTS = {1: (3.42525091, 0.62391373, 0.16885540), 6: (2.9412494, 0.6834831, 0.2222899), 7: (3.7804559, 0.8784966, 0.2857144),
                   8: (5.0331513, 1.1695961, 0.3803890), 9: (6.4648032, 1.5022812, 0.4885885)}
STO3G_S_H = (0.15432897, 0.53532814, 0.44463454)
STO3G_S_2SP = (-0.09996723, 0.39951283, 0.70011547)
STO3G_P_2SP = (0.15591627, 0.60768372, 0.39195739)
VSIP = {1: (-13.6, -13.6), 6: (-21.4, -11.4), 7: (-26.0, -13.4), 8: (-32.3, -14.8), 9: (-40.0, -18.1)}
WOLFSBERG_HELMHOLZ_K = 1.75
BOHR = 0.52917721                                                              # Å
# initial one-centre exchange parameters h_sp, h_pp (MNDO, eV) × 0.37
ONSITE_START = {6: (2.43, 0.62), 7: (3.14, 0.70), 8: (3.94, 0.77), 9: (4.83, 0.90)}
MAX_Z = 10


def split_sizes(x, sizes):
    return torch.split(x, sizes, dim=-1)


def basis_index(z, batch, n_mol):
    """Row of each atom's basis functions in its molecule's matrix: index (atoms, 4), valid (atoms, 4), size (mol,)."""
    nfun = torch.where(z > 1, 4, 1)
    before = torch.cumsum(nfun, 0) - nfun
    counts = torch.bincount(batch, minlength=n_mol)
    first = torch.cumsum(counts, 0) - counts
    start = before - before[first][batch]
    ar = torch.arange(4, device=z.device)
    return start[:, None] + ar, ar[None] < nfun[:, None], scatter_sum(nfun, batch, n_mol)


class BlockScatter:
    """Puts per-atom (on-site) and per-pair 4 × 4 blocks into padded per-molecule N × N matrices."""

    def __init__(self, z, batch, n_mol, i, j):
        self.idx, self.valid, self.size = basis_index(z, batch, n_mol)
        self.N, self.n_mol = int(self.size.max()), n_mol
        idx, valid = self.idx, self.valid
        self.on = (batch[:, None, None].expand(-1, 4, 4), idx[:, :, None].expand(-1, 4, 4), idx[:, None, :].expand(-1, 4, 4),
                   valid[:, :, None] & valid[:, None, :])
        self.off = (batch[i][:, None, None].expand(-1, 4, 4), idx[i][:, :, None].expand(-1, 4, 4), idx[j][:, None, :].expand(-1, 4, 4),
                    valid[i][:, :, None] & valid[j][:, None, :])

    def __call__(self, blocks, values):
        mol, rows, cols, mask = blocks
        N = self.N
        out = values.new_zeros((self.n_mol * N * N,) + values.shape[mask.dim():])
        flat = (mol * N + rows) * N + cols
        return out.index_add_(0, flat[mask], values[mask]).view(self.n_mol, N, N, *values.shape[mask.dim():])


class EffectiveFock(nn.Module):
    """F = c F_EHT + ΔF (head units). ΔF has on-site blocks (ss, sp, pp = a I + V diag(b) Vᵀ) from the atom's features and pair
    blocks (ss, sp, ps, pp) from the two atoms' features and the distance, built from r̂ and the atoms' vector features.
    F_EHT is the extended Hückel matrix (Wolfsberg–Helmholz, STO-3G valence overlaps) on the Löwdin-orthonormalised basis."""

    def __init__(self, F, n_rbf, k=8, eht_scale=0.25, pad=100.0):
        super().__init__()
        self.k, self.pad = k, pad
        m = 2 * k + 1                                                         # pair vectors: r̂, V_a, V_b
        self.onsite_sizes = [1, k, 1, k]                                      # ss, sp, pp (identity), pp (V diag Vᵀ)
        self.pair_sizes = [1, m, m, 1, m, m, k]                               # ss, sp, ps, pp: I, E r̂ᵀ, r̂ Eᵀ, V_a V_bᵀ
        self.vec = nn.Linear(F, k, bias=False)
        self.onsite = nn.Sequential(nn.Linear(F, F), nn.SiLU(), nn.Linear(F, sum(self.onsite_sizes)))
        self.pair = nn.Sequential(nn.Linear(2 * F + n_rbf, F), nn.SiLU(), nn.Linear(F, sum(self.pair_sizes)))
        self.log_c_eht = nn.Parameter(torch.tensor(math.log(eht_scale)))
        nan = float("nan")
        exps, cs, cp, vs = torch.full((MAX_Z, 3), nan), torch.full((MAX_Z, 3), nan), torch.zeros(MAX_Z, 3), torch.full((MAX_Z, 2), nan)
        for Z, a in STO3G_EXPONENTS.items():
            exps[Z], vs[Z] = torch.tensor(a), torch.tensor(VSIP[Z])
            cs[Z] = torch.tensor(STO3G_S_H if Z == 1 else STO3G_S_2SP)
            if Z > 1:
                cp[Z] = torch.tensor(STO3G_P_2SP)
        for name, x in (("sto_a", exps), ("sto_s", cs), ("sto_p", cp), ("vsip", vs)):
            self.register_buffer(name, x, persistent=False)

    def learned(self, s, v, i, j, rbf, fcut, unit, put):
        eye = torch.eye(3, device=s.device, dtype=s.dtype)
        V = self.vec(v)                                                       # (atoms, 3, k)
        h_ss, h_sp, h_pI, h_pV = split_sizes(self.onsite(s), self.onsite_sizes)
        Hon = s.new_zeros(len(s), 4, 4)
        Hon[:, 0, 0] = h_ss[:, 0]
        Hon[:, 0, 1:] = torch.einsum("aik,ak->ai", V, h_sp)
        Hon[:, 1:, 1:] = h_pI[:, :, None] * eye + torch.einsum("aik,ajk,ak->aij", V, V, h_pV)
        E = torch.cat([unit[:, :, None], V[i], V[j]], -1)                     # (pairs, 3, 2k+1)
        c = self.pair(torch.cat([s[i], s[j], rbf], -1)) * fcut[:, None]
        o_ss, o_sp, o_ps, o_pI, o_Er, o_rE, o_VV = split_sizes(c, self.pair_sizes)
        Hoff = s.new_zeros(len(i), 4, 4)
        Hoff[:, 0, 0] = o_ss[:, 0]
        Hoff[:, 0, 1:] = torch.einsum("eim,em->ei", E, o_sp)
        Hoff[:, 1:, 0] = torch.einsum("eim,em->ei", E, o_ps)
        Hoff[:, 1:, 1:] = (o_pI[:, :, None] * eye + torch.einsum("eim,ej,em->eij", E, unit, o_Er)
                           + torch.einsum("ei,ejm,em->eij", unit, E, o_rE) + torch.einsum("eik,ejk,ek->eij", V[i], V[j], o_VV))
        H = put(put.on, Hon) + put(put.off, Hoff)
        return H + H.transpose(1, 2)

    def valence_overlap(self, z, r, i, j, put):
        """STO-3G valence AO overlap used for the model's Löwdin basis."""
        a, b = self.sto_a[z[i]][:, :, None], self.sto_a[z[j]][:, None, :]   # (pairs, 3, 3) primitive exponents
        p = a + b
        R = (r[i] - r[j]) / BOHR
        S0 = (torch.exp(-a * b / p * (R ** 2).sum(-1)[:, None, None]) * (math.pi / p) ** 1.5
              * (2 * a / math.pi) ** 0.75 * (2 * b / math.pi) ** 0.75)
        PA, PB = -(b / p)[..., None] * R[:, None, None], (a / p)[..., None] * R[:, None, None]
        ai, ap = self.sto_s[z[i]][:, :, None], self.sto_p[z[i]][:, :, None]
        bj, bp = self.sto_s[z[j]][:, None, :], self.sto_p[z[j]][:, None, :]
        Sb = S0.new_zeros(len(i), 4, 4)
        Sb[:, 0, 0] = (ai * bj * S0).sum((1, 2))
        Sb[:, 0, 1:] = ((ai * bp * S0 * 2 * b.sqrt())[..., None] * PB).sum((1, 2))
        Sb[:, 1:, 0] = ((ap * bj * S0 * 2 * a.sqrt())[..., None] * PA).sum((1, 2))
        eye = torch.eye(3, device=r.device, dtype=r.dtype)
        pp = (eye[None, None, None] / (2 * p)[..., None, None] + PA[..., :, None] * PB[..., None, :])
        Sb[:, 1:, 1:] = ((ap * bp * S0 * 4 * (a * b).sqrt())[..., None, None] * pp).sum((1, 2))
        N = put.N
        S = put(put.off, Sb) + torch.eye(N, device=r.device, dtype=r.dtype)
        return (S + S.transpose(1, 2)) / 2

    def eht(self, z, r, i, j, batch, put):
        """Extended Hückel matrix on the Löwdin-orthonormalised basis (eV)."""
        S = self.valence_overlap(z, r, i, j, put)
        N = put.N
        h = S.new_zeros(put.n_mol, N)
        valid, idx = put.valid, put.idx
        rows = batch[:, None].expand(-1, 4)[valid]
        h[rows, idx[valid]] = self.vsip[z][:, [0, 1, 1, 1]][valid]
        H = WOLFSBERG_HELMHOLZ_K * (S - torch.diag_embed(torch.ones_like(h))) * (h[:, :, None] + h[:, None]) / 2 + torch.diag_embed(h)
        Q = SymInvSqrt.apply(S)
        return Q @ H @ Q

    def forward(self, s, v, z, r, i, j, batch, rbf, fcut, unit, put):
        F = self.learned(s, v, i, j, rbf, fcut, unit, put)
        padded = (torch.arange(put.N, device=s.device)[None] >= put.size[:, None]).to(s.dtype)
        F = F + torch.diag_embed(self.pad * padded)                           # padding rows lie far above every orbital
        return F + self.log_c_eht.exp() * self.eht(z, r, i, j, batch, put)


class TwoElectronIntegrals(nn.Module):
    """(pq|rs) = Σ_AB q^A_pq Γ_AB q^B_rs with Löwdin transition charges q^A_pq and Γ_AB = g / √(R_AB² + ā²) + learned atom and pair
    terms (separately for the Coulomb-type and exchange-type integrals), plus a learned one-centre part on the heavy atoms that
    the monopole term cannot hold. The atom MLP also gives the s–p dipole length used by the state dipoles."""

    def __init__(self, F, n_rbf):
        super().__init__()
        self.atom = nn.Sequential(nn.Linear(F, F), nn.SiLU(), nn.Linear(F, 4))          # s–p length, size, Γ^J_AA, Γ^K_AA
        self.pair = nn.Sequential(nn.Linear(2 * F + n_rbf, F), nn.SiLU(), nn.Linear(F, 2))   # Γ^J_AB, Γ^K_AB
        self.log_gamma = nn.Parameter(torch.full((2,), math.log(5.0)))                  # g of J and K
        start = torch.ones(MAX_Z, 2)
        for Z, h in ONSITE_START.items():
            start[Z] = 0.37 * torch.tensor(h)
        self.log_onsite = nn.Parameter(start.log())                                    # h_sp, h_pp per element

    def onsite(self, z, batch, idx, Co, Cv, n_mol, window):
        """One-centre part of (ia|jb) and (ij|ab), each (mol, ov, ov): with s_p and c_p the s and p coefficients of orbital p on an atom,
        (pq|rs) = h_pp [(c_p·c_r)(c_q·c_s) + (c_p·c_s)(c_q·c_r)] + h_sp (s_p c_q + s_q c_p)·(s_r c_s + s_s c_r)."""
        mo, mv = window
        heavy = z > 1
        at, rows = batch[heavy], idx[heavy]
        so, sv = Co[at, rows[:, 0]], Cv[at, rows[:, 0]]
        po, pv = Co[at[:, None], rows[:, 1:]], Cv[at[:, None], rows[:, 1:]]
        hs, hp = self.log_onsite[z[heavy]].exp().unbind(1)
        oo, vv, ov = po.transpose(1, 2) @ po, pv.transpose(1, 2) @ pv, po.transpose(1, 2) @ pv
        d_ov = torch.einsum("hi,hka->hiak", so, pv) + torch.einsum("ha,hki->hiak", sv, po)
        d_oo, d_vv = torch.einsum("hi,hkj->hijk", so, po), torch.einsum("ha,hkb->habk", sv, pv)
        d_oo, d_vv = d_oo + d_oo.transpose(1, 2), d_vv + d_vv.transpose(1, 2)
        swap = torch.einsum("hib,hja->hiajb", ov, ov)
        ia_jb = torch.einsum("h,hiajb->hiajb", hp, torch.einsum("hij,hab->hiajb", oo, vv) + swap) + torch.einsum("h,hiak,hjbk->hiajb", hs, d_ov, d_ov)
        ij_ab = torch.einsum("h,hiajb->hiajb", hp, torch.einsum("hia,hjb->hiajb", ov, ov) + swap) + torch.einsum("h,hijk,habk->hiajb", hs, d_oo, d_vv)
        to_mol = lambda x: x.new_zeros(n_mol, mo * mv, mo * mv).index_add_(0, at, x.reshape(-1, mo * mv, mo * mv))
        return to_mol(ia_jb), to_mol(ij_ab)


class CISHead(nn.Module):
    """Orbitals of the effective Fock matrix and singlet/triplet CIS over `window` = (occupied, virtual) orbitals around the gap:
    A^S_ia,jb = δ_ij δ_ab (ε_a − ε_i) + 2(ia|jb) − (ij|ab) + C δ, A^T without the exchange term. Returns the head-unit energies of the
    K lowest singlets and triplets, their amplitudes Y (mol, occ, virt, K) and the orbitals of the window."""

    def __init__(self, F, n_states, n_rbf, window=(16, 16), eig_eps=1e-3, pad=100.0, eht_scale=0.25, electronic_backend="torch"):
        super().__init__()
        self.K, self.window, self.eps, self.pad = n_states, tuple(window), eig_eps, pad
        if electronic_backend not in ("torch", "gradscf"):
            raise ValueError(f"Unknown electronic backend: {electronic_backend}")
        self.electronic_backend = electronic_backend
        self.integrals = TwoElectronIntegrals(F, n_rbf)                       # (built before the Fock blocks: the order of random initialisation)
        self.offset = nn.Parameter(torch.tensor(-1.0))                        # the constant C of the CIS matrix (head units)
        self.fock = EffectiveFock(F, n_rbf, eht_scale=eht_scale, pad=pad)

    def _eigh(self, matrix, valid, nroots=None):
        if self.electronic_backend == "gradscf":
            from .gradscf_backend import eigh
            return eigh(matrix, valid, self.eps, nroots)
        return BroadenedEigh.apply(matrix, self.eps)

    def forward(self, s, v, z, r, i, j, batch, n_mol, rbf, fcut, unit, triplets=True, orbitals_only=False):
        K, (mo, mv) = self.K, self.window
        dev = s.device
        put = BlockScatter(z, batch, n_mol, i, j)
        N, idx, valid, size = put.N, put.idx, put.valid, put.size
        count = torch.bincount(batch, minlength=n_mol)
        pos = torch.arange(len(s), device=dev) - (torch.cumsum(count, 0) - count)[batch]   # place of the atom in its molecule
        atoms = int(count.max())
        on = self.integrals.atom(s)
        Fm = self.fock(s, v, z, r, i, j, batch, rbf, fcut, unit, put)
        eps, C = self._eigh(Fm, torch.arange(N, device=dev)[None] < size[:, None])
        nocc = scatter_sum(torch.where(z > 1, z - 2, torch.ones_like(z)), batch, n_mol) // 2
        if orbitals_only:
            return dict(C=C, eps=eps, nocc=nocc, ell=0.5 * nn.functional.softplus(on[:, :1]), put=put)
        io = nocc[:, None] - 1 - torch.arange(mo, device=dev)                  # HOMO, HOMO−1, …
        iv = nocc[:, None] + torch.arange(mv, device=dev)                      # LUMO, LUMO+1, …
        exists = ((io >= 0)[:, :, None] & (iv < size[:, None])[:, None]).reshape(n_mol, mo * mv).to(s.dtype)
        io, iv = io.clamp(min=0), iv.clamp(max=N - 1)
        Co, Cv = C.gather(2, io[:, None].expand(-1, N, -1)), C.gather(2, iv[:, None].expand(-1, N, -1))
        # Löwdin transition charges q^A_pq, flattened over the orbital pair
        share = s.new_zeros(n_mol, N, atoms)
        share[batch[:, None].expand(-1, 4)[valid], idx[valid], pos[:, None].expand(-1, 4)[valid]] = 1.0
        q = lambda a, b: torch.einsum("bmi,bmj,bmA->bAij", a, b, share).reshape(n_mol, atoms, -1)
        rm, am = s.new_zeros(n_mol, atoms, 3), s.new_ones(n_mol, atoms)
        rm[batch, pos] = r
        am[batch, pos] = 0.5 + nn.functional.softplus(on[:, 1])
        base = 1 / torch.sqrt(((rm[:, :, None] - rm[:, None]) ** 2).sum(-1) + ((am[:, :, None] + am[:, None]) / 2) ** 2)
        G = s.new_zeros(n_mol, atoms, atoms, 2)
        G[batch[i], pos[i], pos[j]] = self.integrals.pair(torch.cat([s[i], s[j], rbf], -1)) * fcut[:, None]
        G[batch, pos, pos] = on[:, 2:4]
        G = G + G.transpose(1, 2)
        g = self.integrals.log_gamma.exp()
        Mx, Mc = g[1] * base + G[..., 1], g[0] * base + G[..., 0]
        qov = q(Co, Cv)
        gap = (eps.gather(1, iv)[:, None] - eps.gather(1, io)[:, :, None]).reshape(n_mol, mo * mv)
        exchange = qov.transpose(1, 2) @ Mx @ qov                               # (ia|jb)
        coulomb = q(Co, Co).transpose(1, 2) @ Mc @ q(Cv, Cv)                    # (ij|ab) as (mol, ij, ab)
        coulomb = coulomb.view(n_mol, mo, mo, mv, mv).permute(0, 1, 3, 2, 4).reshape(n_mol, mo * mv, mo * mv)
        ia_jb, ij_ab = self.integrals.onsite(z, batch, idx, Co, Cv, n_mol, self.window)
        exchange, coulomb = exchange + ia_jb, coulomb + ij_ab
        # δ_ij F_ab − δ_ab F_ij over the off-diagonal Fock elements inside the window: zero in value (the orbitals diagonalise F), it makes
        # A invariant to rotations among the window's orbitals so that this part of the gradient reaches F without 1/(ε_i − ε_j)
        off = lambda X: X - torch.diag_embed(torch.diagonal(X, dim1=1, dim2=2))
        Foo, Fvv = off(Co.transpose(1, 2) @ Fm @ Co), off(Cv.transpose(1, 2) @ Fm @ Cv)
        T = (torch.eye(mo, device=dev, dtype=s.dtype)[None, :, None, :, None] * Fvv[:, None, :, None, :]
             - Foo[:, :, None, :, None] * torch.eye(mv, device=dev, dtype=s.dtype)[None, None, :, None, :]).reshape(n_mol, mo * mv, mo * mv)
        fock = T - T.detach()
        mask = exists[:, None] * exists[:, :, None]
        lift = torch.diag_embed(self.pad * (1 - exists))                       # configurations outside the molecule's orbitals
        A = (torch.diag_embed(gap) + fock + 2 * exchange - coulomb) * mask
        L, Y = self._eigh(A + lift, exists.bool(), K)
        out = dict(energy=L[:, :K] + self.offset, Y=Y[:, :, :K].reshape(n_mol, mo, mv, K), Co=Co, Cv=Cv, C=C, eps=eps, nocc=nocc,
                   ell=0.5 * nn.functional.softplus(on[:, :1]), put=put)
        if triplets:
            At = (torch.diag_embed(gap) + fock - coulomb) * mask
            Lt, Yt = self._eigh(At + lift, exists.bool(), K)
            out.update(triplet_energy=Lt[:, :K] + self.offset, Yt=Yt[:, :, :K].reshape(n_mol, mo, mv, K))
        return out
