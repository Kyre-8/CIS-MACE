"""Differentiable singlet CIS(D)-type correction in the learned MACE valence orbitals."""

from pathlib import Path

import numpy as np
import torch

from .predict import HARTREE


def mace_valence_basis(atoms):
    from pyscf import gto
    from .hamiltonian import STO3G_EXPONENTS, STO3G_S_H, STO3G_S_2SP, STO3G_P_2SP

    basis = {}
    for symbol, number in zip(atoms.get_chemical_symbols(), atoms.get_atomic_numbers()):
        exponents = STO3G_EXPONENTS[number]
        s_coeff = STO3G_S_H if number == 1 else STO3G_S_2SP
        shells = [[0, *[[a, c] for a, c in zip(exponents, s_coeff)]]]
        if number != 1:
            shells.append([1, *[[a, c] for a, c in zip(exponents, STO3G_P_2SP)]])
        basis[symbol] = shells
    return gto.M(atom=list(zip(atoms.get_chemical_symbols(), atoms.positions)), basis=basis,
                 unit="Angstrom", charge=0, spin=0, cart=False, verbose=0)


def physical_integrals(atoms):
    """Return packed AO ERIs (Hartree) and the physical overlap inverse square root."""
    mol = mace_valence_basis(atoms)
    overlap = mol.intor_symmetric("int1e_ovlp")
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    if eigenvalues.min() <= 1e-8:
        raise ValueError("Singular physical valence AO overlap")
    lowdin = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    return mol.intor("int2e", aosym="s8").astype(np.float32), lowdin.astype(np.float32)


class IntegralCache:
    """Read an immutable geometry-aligned integral cache in batches."""

    def __init__(self, directory, names, device):
        directory = Path(directory)
        if not np.array_equal(np.load(directory / "index.npy"), names):
            raise ValueError("CIS(D) integral cache and geometry indices differ")
        self.eri = np.load(directory / "eri_s8.npy", mmap_mode="r")
        self.lowdin = np.load(directory / "lowdin.npy", mmap_mode="r")
        self.ragged = self.eri.ndim == 1
        if self.ragged:
            self.basis_sizes = np.load(directory / "basis_sizes.npy")
            self.nocc = np.load(directory / "nocc.npy")
            self.eri_offsets = np.load(directory / "eri_offsets.npy")
            self.lowdin_offsets = np.load(directory / "lowdin_offsets.npy")
            if len(self.basis_sizes) != len(names) or len(self.nocc) != len(names) or self.eri_offsets[-1] != self.eri.size or self.lowdin_offsets[-1] != self.lowdin.size:
                raise ValueError("Ragged CIS(D) integral cache is incomplete")
        elif len(self.eri) != len(names) or len(self.lowdin) != len(names):
            raise ValueError("CIS(D) integral cache is incomplete")
        self.device = device

    def gather(self, mol):
        idx = mol.detach().cpu().numpy()
        if self.ragged:
            n = int(self.basis_sizes[idx[0]])
            if not np.all(self.basis_sizes[idx] == n):
                raise ValueError("A gathered integral group must have equal basis size")
            packed = np.stack([self.eri[self.eri_offsets[i]:self.eri_offsets[i+1]] for i in idx])
            lowdin = np.stack([self.lowdin[self.lowdin_offsets[i]:self.lowdin_offsets[i+1]].reshape(n, n) for i in idx])
        else:
            packed, lowdin = self.eri[idx], self.lowdin[idx]
        return torch.from_numpy(packed).to(self.device), torch.from_numpy(lowdin).to(self.device)

    def groups(self, mol):
        """Return position indices grouped by equal valence and occupied dimensions."""
        if not self.ragged:
            return [torch.arange(len(mol), device=mol.device)]
        idx = mol.detach().cpu().numpy()
        dimensions = np.column_stack((self.basis_sizes[idx], self.nocc[idx]))
        return [torch.as_tensor(np.flatnonzero(np.all(dimensions == pair, axis=1)), device=mol.device)
                for pair in np.unique(dimensions, axis=0)]


def restore_eri(packed, n):
    """PySCF eightfold-symmetric packed AO ERIs to (batch,n,n,n,n)."""
    pair = torch.arange(n, device=packed.device)
    hi = torch.maximum(pair[:, None], pair[None, :])
    lo = torch.minimum(pair[:, None], pair[None, :])
    pair = hi * (hi + 1) // 2 + lo
    hi = torch.maximum(pair[:, :, None, None], pair[None, None, :, :])
    lo = torch.minimum(pair[:, :, None, None], pair[None, None, :, :])
    return packed[:, hi * (hi + 1) // 2 + lo]


def transform_eri(packed, coefficients):
    eri = restore_eri(packed, coefficients.shape[1])
    eri = torch.einsum("mpqrs,mpi->miqrs", eri, coefficients)
    eri = torch.einsum("miqrs,mqj->mijrs", eri, coefficients)
    eri = torch.einsum("mijrs,mra->mijas", eri, coefficients)
    return torch.einsum("mijas,msb->mijab", eri, coefficients)


def inverse_denominator(denominator, eta):
    """Real part of the level-shifted reciprocal; eta is in Hartree."""
    if eta == 0:
        return denominator.reciprocal()
    return denominator / (denominator.square() + eta ** 2)


def antisymmetrize(direct, exchange, spins):
    p, q, r, s = spins
    if p == r and q == s:
        return direct - exchange if p == s and q == r else direct
    return -exchange if p == s and q == r else None


def singlet_doubles(eo, ev, ovov, ooov, ovvv, energy, amplitude, eta=0.0):
    """Batched direct and indirect singlet CIS(D) corrections in Hartree.

    Orbital and excitation energies are in Hartree; amplitude shape is (batch,occ,virt,states).
    The two spin orientations are identical for a singlet and are summed analytically.
    """
    gaps = ev[:, None, :] - eo[:, :, None]
    denominator = gaps[:, :, None, :, None] + gaps[:, None, :, None, :]
    inv = inverse_denominator(denominator, eta)
    direct = ovov.permute(0, 1, 3, 2, 4)
    exchange = direct.transpose(-1, -2)
    gs = (direct - exchange, direct, -exchange)
    ts = tuple(-g * inv for g in gs)
    occ = -0.5 * sum(torch.einsum("mijab,mikab->mjk", g, t) for g, t in zip(gs, ts))
    virt = -0.5 * sum(torch.einsum("mijab,mijac->mbc", g, t) for g, t in zip(gs, ts))
    b = amplitude / np.sqrt(2.0)
    w = torch.einsum("mijab,mjbs->mias", gs[0] + gs[1], b)
    q = torch.einsum("mijab,mjbs->mias", ts[0] + ts[1], b)
    indirect = 2 * (torch.einsum("mjk,mjas,mkas->ms", occ, b, b)
                    + torch.einsum("mbc,mibs,mics->ms", virt, b, b) + (w * q).sum((1, 2)))

    vvvo_d = ovvv.permute(0, 3, 2, 4, 1)
    vvvo_x = ovvv.permute(0, 2, 3, 4, 1)
    ovoo_d = ooov.permute(0, 1, 4, 2, 3)
    ovoo_x = ovoo_d.transpose(-1, -2)
    shifted_inv = inverse_denominator(denominator[:, None] - energy[:, :, None, None, None, None], eta)
    direct_energy = torch.zeros_like(energy)
    for si, sj, sa, sb in ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 1, 0)):
        u = torch.zeros_like(shifted_inv)
        g = antisymmetrize(vvvo_d, vvvo_x, (sa, sb, si, sj))
        if g is not None:
            u = u + torch.einsum("mabcj,mics->msijab", g, b)
        g = antisymmetrize(vvvo_d, vvvo_x, (sa, sb, sj, si))
        if g is not None:
            u = u - torch.einsum("mabci,mjcs->msijab", g, b)
        g = antisymmetrize(ovoo_d, ovoo_x, (sb, sa, si, sj))
        if g is not None:
            u = u + torch.einsum("mkaij,mkbs->msijab", g, b)
        g = antisymmetrize(ovoo_d, ovoo_x, (sa, sb, si, sj))
        if g is not None:
            u = u - torch.einsum("mkbij,mkas->msijab", g, b)
        direct_energy = direct_energy - 0.5 * (u.square() * shifted_inv).sum((2, 3, 4, 5))
    return direct_energy, indirect


def singlet_correction(out, packed, lowdin, eta_ev, electronic_backend="torch"):
    """Full valence doubles correction; zero-extend the active-window CIS amplitudes."""
    n = int(out["cis_basis_size"][0])
    occ = int(out["cis_nocc"][0])
    if not torch.all(out["cis_basis_size"] == n) or not torch.all(out["cis_nocc"] == occ):
        raise ValueError("The batched CIS(D) correction requires homogeneous valence dimensions")
    if electronic_backend == "gradscf":
        from .gradscf_backend import doubles
        coefficients = lowdin @ out["cis_orbitals_lowdin"][:, :n, :n]
        orbital = out["cis_orbital_energies_ev"][:, :n] / HARTREE
        amplitude = out["cis_singlet_amplitudes"][:, :occ, :n - occ]
        amplitude = torch.nn.functional.pad(amplitude, (0, 0, 0, n - occ - amplitude.shape[2], 0, occ - amplitude.shape[1]))
        # The original active window stores HOMO first; GradSCF uses ascending occupied orbitals.
        amplitude = amplitude.flip(1).permute(0, 3, 1, 2)
        return doubles(coefficients, orbital, out["singlet_energy"] / HARTREE, amplitude, packed,
                       occ, eta_ev / HARTREE) * HARTREE
    order = torch.cat((torch.arange(occ - 1, -1, -1, device=packed.device), torch.arange(occ, n, device=packed.device)))
    coefficients = lowdin @ out["cis_orbitals_lowdin"][:, :n, :n].index_select(-1, order)
    orbital = out["cis_orbital_energies_ev"][:, :n].index_select(-1, order) / HARTREE
    amplitude = out["cis_singlet_amplitudes"][:, :occ, :n - occ]
    amplitude = torch.nn.functional.pad(amplitude, (0, 0, 0, n - occ - amplitude.shape[2], 0, occ - amplitude.shape[1]))
    eri = transform_eri(packed, coefficients)
    energy = out["singlet_energy"]
    direct, indirect = singlet_doubles(orbital[:, :occ], orbital[:, occ:], eri[:, :occ, occ:, :occ, occ:],
                                        eri[:, :occ, :occ, :occ, occ:], eri[:, :occ, occ:, occ:, occ:],
                                        energy / HARTREE, amplitude, eta=eta_ev / HARTREE)
    return (direct + indirect) * HARTREE


def sort_singlet_outputs(out):
    """Rank by corrected energy while retaining the original CIS root correspondence."""
    order = out["singlet_energy"].argsort(dim=1, stable=True)
    out["cis_root_index"] = order + 1
    for key in ("singlet_energy", "cis_energy", "cisd_correction"):
        if key in out:
            out[key] = out[key].gather(1, order)
    for key in ("transition_dipole", "singlet_dipole"):
        if key in out:
            out[key] = out[key].gather(1, order[..., None].expand_as(out[key]))
    if "singlet_interstate_dipole" in out:
        matrix = out["singlet_interstate_dipole"]
        matrix = matrix.gather(1, order[:, :, None, None].expand_as(matrix))
        out["singlet_interstate_dipole"] = matrix.gather(2, order[:, None, :, None].expand_as(matrix))
    if "cis_singlet_amplitudes" in out:
        amplitude = out["cis_singlet_amplitudes"]
        out["cis_singlet_amplitudes"] = amplitude.gather(3, order[:, None, None, :].expand_as(amplitude))
    return out


def apply_correction(out, correction, weight=1.0, sort_roots=False):
    energy = out["singlet_energy"]
    out["cis_energy"] = energy
    out["cisd_correction"] = correction
    out["singlet_energy"] = energy + weight * correction
    return sort_singlet_outputs(out) if sort_roots else out


def correct_singlet_outputs(out, packed, lowdin, eta_ev, weight=1.0, sort_roots=False, electronic_backend="torch"):
    """Apply a correction for one homogeneous group; optionally sort the resulting state labels."""
    correction = singlet_correction(out, packed, lowdin, eta_ev, electronic_backend)
    return apply_correction(out, correction, weight, sort_roots)


def correct_cached_outputs(out, cache, mol, eta_ev, weight=1.0, sort_roots=False, electronic_backend="torch"):
    """Compute homogeneous correction groups within an arbitrary molecular batch."""
    groups = cache.groups(mol)
    chunks = []
    keys = ("cis_basis_size", "cis_nocc", "cis_orbitals_lowdin", "cis_orbital_energies_ev", "cis_singlet_amplitudes", "singlet_energy")
    for positions in groups:
        group = {key: out[key].index_select(0, positions) for key in keys}
        packed, lowdin = cache.gather(mol.index_select(0, positions))
        chunks.append(singlet_correction(group, packed, lowdin, eta_ev, electronic_backend))
    correction = torch.cat(chunks).index_select(0, torch.cat(groups).argsort())
    out = apply_correction(out, correction, weight, sort_roots)
    # Only fixed-size state data are kept in training/validation batches of mixed sizes.
    for key in keys[:-1]:
        out.pop(key)
    out.pop("cis_occupied_ao", None)
    out.pop("cis_virtual_ao", None)
    return out
