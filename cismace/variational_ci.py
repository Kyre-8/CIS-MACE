"""Spin-adapted, variational truncated CI for MACE orbitals.

The Hamiltonian uses real spatial MO integrals in chemists' notation and
orthonormal spin orbitals. Determinants are truncated by total excitation rank
from the closed-shell reference, then projected onto the exact S=0 subspace.
"""
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch

from .linalg import BroadenedEigh
from .predict import HARTREE


def effective_one_electron(orbital, eri, nocc):
    """Construct h such that the supplied canonical Fock eigenvalues give F.

    In an active subspace this is the frozen-core effective h, since the full
    reference Fock already contains the frozen occupied contribution.
    All energies and integrals use the same units.
    """
    occupied = torch.arange(nocc, device=orbital.device)
    coulomb = eri[..., :, :, occupied, occupied].sum(-1)
    exchange = eri[..., :, occupied, occupied, :].sum(-2)
    return torch.diag_embed(orbital) - 2 * coulomb + exchange


def _annihilate(bits, index):
    return bits ^ (1 << index), -1 if (bits & ((1 << index) - 1)).bit_count() % 2 else 1


def _create(bits, index):
    return bits | (1 << index), -1 if (bits & ((1 << index) - 1)).bit_count() % 2 else 1


def _spin_strings(nocc, nvir, rank):
    reference = (1 << nocc) - 1
    result = []
    for r in range(rank + 1):
        sector = []
        for holes in combinations(range(nocc), r):
            occupied = reference - sum(1 << i for i in holes)
            for particles in combinations(range(nocc, nocc + nvir), r):
                sector.append(occupied + sum(1 << i for i in particles))
        result.append(sector)
    return result


def _interleave(alpha, beta, n):
    return sum(((alpha >> p) & 1) << (2 * p) | ((beta >> p) & 1) << (2 * p + 1) for p in range(n))


@lru_cache(maxsize=None)
def _spin_singlets(nsingle):
    """Singlet coefficients for an ordered list of singly occupied sites.

    At M_s=0, S^2 has diagonal n_single/2 and off-diagonal 1 for a single
    opposite-spin swap. Interleaved spin orbitals make the local spin flips
    have positive phases. The nullspace is the exact singlet space.
    """
    patterns = list(combinations(range(nsingle), nsingle // 2))
    masks = [sum(1 << i for i in p) for p in patterns]
    s2 = np.eye(len(masks)) * (nsingle / 2)
    for i, a in enumerate(masks):
        for j, b in enumerate(masks):
            if (a ^ b).bit_count() == 2:
                s2[i, j] = 1
    eigenvalues, vectors = np.linalg.eigh(s2)
    return masks, vectors[:, np.abs(eigenvalues) < 1e-10]


def _singlet_projection(determinants, n):
    groups = {}
    for row, bits in enumerate(determinants):
        doubles, singles, alpha = 0, [], 0
        for p in range(n):
            occupation = (bits >> (2 * p)) & 3
            if occupation == 3:
                doubles |= 1 << p
            elif occupation:
                if occupation == 1:
                    alpha |= 1 << len(singles)
                singles.append(p)
        groups.setdefault((doubles, tuple(singles)), {})[alpha] = row
    row_idx, col_idx, values = [], [], []
    ncsf = 0
    for (_, singles), rows in groups.items():
        masks, vectors = _spin_singlets(len(singles))
        for i, mask in enumerate(masks):
            for j, value in enumerate(vectors[i]):
                if abs(value) > 1e-14:
                    row_idx.append(rows[mask]); col_idx.append(ncsf + j); values.append(value)
        ncsf += vectors.shape[1]
    return np.array([row_idx, col_idx], dtype=np.int64), np.array(values), ncsf


@lru_cache(maxsize=16)
def determinant_space(nocc, nvir, rank):
    """Complete M_s=0 reference/singles/doubles[/triples] determinant space."""
    n = nocc + nvir
    strings = _spin_strings(nocc, nvir, rank)
    determinants = tuple(sorted(_interleave(a, b, n) for ra in range(rank + 1)
                                for rb in range(rank + 1 - ra)
                                for a in strings[ra] for b in strings[rb]))
    return determinants


@lru_cache(maxsize=8)
def _dense_plan(nocc, nvir, rank):
    """Slater–Condon connections for small complete truncated spaces."""
    n = nocc + nvir
    dets = determinant_space(nocc, nvir, rank)
    lookup = {d: k for k, d in enumerate(dets)}
    occupations, singles, doubles = [], [], []
    for col, bits in enumerate(dets):
        occ = tuple(p for p in range(2 * n) if (bits >> p) & 1)
        vir = tuple(p for p in range(2 * n) if not (bits >> p) & 1)
        occupations.append(occ)
        for i in occ:
            removed, s1 = _annihilate(bits, i)
            for a in vir:
                if (a-i) % 2:
                    continue
                new, s2 = _create(removed, a)
                row = lookup.get(new, -1)
                if row > col:
                    singles.append((row, col, a, i, s1*s2, *(p for p in occ if p != i)))
        for i, j in combinations(occ, 2):
            r1, s1 = _annihilate(bits, i)
            r2, s2 = _annihilate(r1, j)
            for a, b in combinations(vir, 2):
                if (a % 2 + b % 2) != (i % 2 + j % 2):
                    continue
                r3, s3 = _create(r2, b)
                new, s4 = _create(r3, a)
                row = lookup.get(new, -1)
                if row > col:
                    doubles.append((row, col, a, b, i, j, s1*s2*s3*s4))
    indices, coefficients, ncsf = _singlet_projection(dets, n)
    return (np.array(occupations), np.array(singles, dtype=np.int64).reshape(-1, 4 + 2*nocc),
            np.array(doubles, dtype=np.int64).reshape(-1, 7), indices, coefficients, ncsf)


@lru_cache(maxsize=16)
def _device_plan(nocc, nvir, rank, device, dtype):
    occ, single, double, indices, coefficients, ncsf = _dense_plan(nocc, nvir, rank)
    projection = torch.sparse_coo_tensor(torch.as_tensor(indices, device=device), torch.as_tensor(coefficients, device=device, dtype=dtype),
                                         (len(occ), ncsf)).to_dense()
    return (torch.as_tensor(occ, device=device), torch.as_tensor(single, device=device),
            torch.as_tensor(double, device=device), projection)


def _determinant_hamiltonian(h, eri, dipole, nocc, rank):
    n = h.shape[-1]
    occ, single, double, u = _device_plan(nocc, n-nocc, rank, h.device, h.dtype)
    p, q = occ[:, :, None], occ[:, None, :]
    ps, qs = p // 2, q // 2
    diagonal = h[:, occ//2, occ//2].sum(-1)
    diagonal += 0.5 * (eri[:, ps, ps, qs, qs] - (p % 2 == q % 2) * eri[:, ps, qs, qs, ps]).sum((-1, -2))
    matrix = torch.diag_embed(diagonal)
    mu_diagonal = dipole[:, occ//2, occ//2, :].sum(-2)
    row, col, a, i, phase = single[:, :5].T
    common = single[:, 5:]
    aa, ii, jj = a//2, i//2, common//2
    value = h[:, aa, ii] + (eri[:, aa[:, None], ii[:, None], jj, jj]
                             - (a[:, None] % 2 == common % 2) * eri[:, aa[:, None], jj, jj, ii[:, None]]).sum(-1)
    value = value * phase
    matrix[:, row, col] = value
    matrix[:, col, row] = value
    one = dipole[:, aa, ii] * phase[None, :, None]
    row, col, a, b, i, j, phase = double.T
    aa, bb, ii, jj = a//2, b//2, i//2, j//2
    value = ((a % 2 == i % 2) * (b % 2 == j % 2) * eri[:, aa, ii, bb, jj]
             - (a % 2 == j % 2) * (b % 2 == i % 2) * eri[:, aa, jj, bb, ii]) * phase
    matrix[:, row, col] = value
    matrix[:, col, row] = value
    return matrix, mu_diagonal, single[:, :2], one, u


def dense_ci_matrices(h, eri, dipole, nocc, rank):
    """Small reference construction of both explicit singlet CSF matrices."""
    matrix, diagonal, links, one, u = _determinant_hamiltonian(h, eri, dipole, nocc, rank)
    row, col = links.T
    mu = torch.diag_embed(diagonal.transpose(1, 2)).permute(0, 2, 3, 1).contiguous()
    mu[:, row, col] = one
    mu[:, col, row] = one
    return u.T @ matrix @ u, torch.einsum('di,bdex,ej->bijx', u, mu, u)


def solve_variational_ci(h, eri, dipole, nocc, rank, nstates, eig_eps):
    """11 singlet roots for 10 transitions from the correlated CI ground state."""
    matrix, diagonal, links, one, u = _determinant_hamiltonian(h, eri, dipole, nocc, rank)
    # Remove the common closed-shell reference energy prior to diagonalization.
    matrix = matrix - torch.diag_embed(matrix[:, 0, :1].expand(-1, matrix.shape[-1]))
    matrix = u.T @ matrix @ u
    matrix = (matrix + matrix.transpose(-1, -2)) * 0.5
    if matrix.shape[-1] < nstates + 1:
        raise ValueError('CI space contains fewer singlets than requested roots')
    values, vectors = BroadenedEigh.apply(matrix, eig_eps)
    amplitudes = u @ vectors[:, :, :nstates+1]
    ground, excited = amplitudes[:, :, 0], amplitudes[:, :, 1:]
    row, col = links.T
    transition = torch.einsum('bi,bik,bix->bkx', ground, excited, diagonal)
    pair = ground[:, row, None] * excited[:, col] + ground[:, col, None] * excited[:, row]
    transition += torch.einsum('bik,bix->bkx', pair, one)
    return values[:, 1:nstates+1] - values[:, :1], transition


def active_integrals(head, packed, lowdin, dipole, active, scale):
    """Transform the physical AO ERIs into common MACE active orbitals.

    The inactive occupied orbitals are doubly occupied and their Fock
    contribution is included in the effective active one-electron operator.
    """
    from .cisd import transform_eri

    nocc, n = int(head['nocc'][0]), int(head['put'].size[0])
    if not torch.all(head['nocc'] == nocc) or not torch.all(head['put'].size == n):
        raise ValueError('Variational CI requires homogeneous valence dimensions per batch')
    no, nv = active
    if no > nocc or nv > n-nocc:
        raise ValueError('Requested active space exceeds the available occupied/virtual orbitals')
    selection = slice(nocc-no, nocc+nv)
    c = head['C'][:, :n, selection]
    c_ao = lowdin.to(c.dtype) @ c
    g = transform_eri(packed.to(c.dtype), c_ao) * (HARTREE / scale)
    h = effective_one_electron(head['eps'][:, selection], g, no)
    mu = torch.einsum('bpi,bpqx,bqj->bijx', c, dipole[:, :n, :n], c)
    return h, g, mu
