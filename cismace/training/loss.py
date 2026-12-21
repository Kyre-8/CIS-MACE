"""The training loss of the paper.

Every term is a normalised squared error (normalisation constants from the training molecules, ``TrainingData.scales``).
The sign of each eigenvector is free, so the transition dipoles, the excited-to-excited transition dipoles and the spin–orbit
couplings are compared under the best choice of the 2^K singlet and 2^K triplet signs per molecule, chosen jointly
(the Sn–Tm couplings depend on both) by evaluating all 2^(2K) choices as a matrix product (Ising form).
"""
import itertools
from dataclasses import dataclass

import torch

from ..predict import oscillator_strength
from ..spectrum import gaussian_spectrum_squared_error


@dataclass
class LossWeights:
    energy: float = 10.0
    transition_dipole: float = 1.0
    oscillator_strength: float = 1.0
    excited_state_dipole: float = 1.0
    interstate_dipole: float = 0.1
    ground_dipole: float = 1.0
    triplet_energy: float = 1.0
    triplet_dipole: float = 1.0
    triplet_interstate_dipole: float = 0.1
    soc_s0_t: float = 1.0
    soc_s_t: float = 1.0
    gradient: float = 1.0
    triplet_gradient: float = 1.0
    s0_energy: float = 1.0
    s0_gradient: float = 1.0


class PaperLoss:
    def __init__(self, data, weights: LossWeights, scales, gradient_states=3, spectrum_only=False,
                 spectrum_objective="energy_dipole", spectrum_sigma_ev=0.10):
        self.d, self.w, self.c = data, weights, scales
        self.triplets_enabled = data.triplets_enabled
        self.spectrum_only = spectrum_only
        self.spectrum_objective = spectrum_objective
        self.spectrum_sigma_ev = spectrum_sigma_ev
        if spectrum_objective not in ("energy_dipole", "energy_oscillator", "curve"):
            raise ValueError(f"Unknown spectrum objective: {spectrum_objective}")
        K = self.K = data.K
        self.KG = gradient_states
        dev = data.device
        self.pa, self.pb = torch.triu_indices(K, K, 1, device=dev)
        self.signs = torch.tensor(list(itertools.product([0, 1], repeat=K)), device=dev)          # (2^K, K), 1 = flip
        self.pair_flip = self.signs[:, self.pa] ^ self.signs[:, self.pb]
        self.S_pm = 1.0 - 2.0 * self.signs.float()

    def spectrum_state_loss(self, out, mol):
        """Select the singlet energy/dipole, energy/oscillator or direct spectrum objective."""
        d, w, c = self.d, self.w, self.c
        predicted_energy = out["singlet_energy"]
        predicted_f = oscillator_strength(predicted_energy, out["transition_dipole"])
        if self.spectrum_objective == "curve":
            error = gaussian_spectrum_squared_error(predicted_energy, predicted_f, d.E[mol], d.F[mol], self.spectrum_sigma_ev)
            return error.mean() / c["spectrum_l2"]
        energy = ((predicted_energy - d.E[mol]) / c["energy_scale"]) ** 2
        if self.spectrum_objective == "energy_oscillator":
            intensity = ((predicted_f - d.F[mol]) / c["oscillator_strength"]) ** 2
            return (w.energy * energy + w.oscillator_strength * intensity).mean()
        predicted, target = out["transition_dipole"], d.mu[mol]
        plus = (predicted - target).square().sum(-1)
        minus = (predicted + target).square().sum(-1)
        dipole = torch.minimum(plus, minus) * d.own[mol] / c["transition"] ** 2
        return (w.energy * energy + w.transition_dipole * dipole).mean()

    # --- singlets -------------------------------------------------------------------------------------------------
    def singlet_table(self, out, mol):
        """Per-state costs and the table of the 2^K sign choices (n, 2^K) of the transition and excited-to-excited dipoles."""
        d, w, c, K = self.d, self.w, self.c, self.K
        E, M, P, G = out["singlet_energy"], out["transition_dipole"], out["singlet_dipole"], out["ground_dipole"]
        X = out["singlet_interstate_dipole"][:, self.pa, self.pb]
        cE = ((E - d.E[mol]) / c["energy_scale"]) ** 2
        cM = torch.stack([((M - s * d.mu[mol]) ** 2).sum(-1) for s in (1, -1)], -1) / c["transition"] ** 2    # (n, K, 2)
        cP = ((P - d.P[mol]) ** 2).sum(-1) / c["dipole"] ** 2 * d.P_ok[mol][:, None]
        Xr = d.X[mol][:, self.pa, self.pb]
        own = d.own[mol]
        w_pair = own[:, self.pa] * own[:, self.pb] * (~d.pole[mol][:, self.pa, self.pb]).float() * d.X_ok[mol][:, None]
        cX = torch.stack([((X - s * Xr) ** 2).sum(-1) for s in (1, -1)], -1) / c["pair"] ** 2
        n = len(mol)
        tot = w.transition_dipole * (own[..., None] * cM).gather(2, self.signs.T[None].expand(n, K, -1)).sum(1)
        tot = tot + w.interstate_dipole * (w_pair[..., None] * cX).gather(2, self.pair_flip.T[None].expand(n, len(self.pa), -1)).sum(1) / max(len(self.pa), 1) * K
        return dict(cE=cE, cM=cM, cP=cP, cX=cX, w_pair=w_pair, own=own, G=G, tot=tot)

    def singlet_terms(self, t, mol, pick):
        """State term (energies, transition and excited-state dipoles), pair term and ground-dipole term for the chosen signs."""
        d, w, c, K = self.d, self.w, self.c, self.K
        chosen = self.signs[pick]
        m_state = t["cM"].gather(2, chosen[..., None])[..., 0]
        per_state = (w.energy * t["cE"] + t["own"] * (w.transition_dipole * m_state + w.excited_state_dipole * t["cP"])).sum(1)
        state = per_state.mean() / K
        flip = self.pair_flip[pick]
        x_num, x_den = (t["w_pair"] * t["cX"].gather(2, flip[..., None])[..., 0]).sum(1), t["w_pair"].sum(1)
        pair = ((x_num / x_den.clamp(min=1)) * d.X_ok[mol]).sum() / d.X_ok[mol].sum().clamp(min=1)
        ground = (((t["G"] - d.G[mol]) ** 2).sum(-1) * d.G_ok[mol]).sum() / d.G_ok[mol].sum().clamp(min=1) / c["dipole"] ** 2
        return state, pair, ground

    # --- triplets -------------------------------------------------------------------------------------------------
    def triplet_table(self, out, mol):
        """Triplet sign table (n, 2^K) (S0–T couplings and triplet pairs), the Sn–Tm coupling costs with + and − relative sign (n, S, T),
        and the weight of each Sn–Tm pair in the joint choice."""
        d, w, c, K = self.d, self.w, self.c, self.K
        n = len(mol)
        s0, r0 = out["soc_s0_t"], d.soc0[mol]
        c0 = torch.stack([((s0 - s * r0) ** 2).sum(-1) for s in (1, -1)], -1) / c["soc_s0_t"] ** 2
        c0 = c0 * d.ownT[mol][..., None]
        tot = w.soc_s0_t * c0.gather(2, self.signs.T[None].expand(n, K, -1)).sum(1)
        if len(self.pa):
            Xt = out["triplet_interstate_dipole"][:, self.pa, self.pb]
            Xr = d.TX[mol][:, self.pa, self.pb]
            cX = torch.stack([((Xt - s * Xr) ** 2).sum(-1) for s in (1, -1)], -1) / c["triplet_pair"] ** 2
            wX = (~d.poleT[mol][:, self.pa, self.pb]).float() * d.TX_ok[mol][:, None] * d.ownT[mol][:, self.pa] * d.ownT[mol][:, self.pb]
            tot = tot + w.triplet_interstate_dipole * (wX[..., None] * cX).gather(2, self.pair_flip.T[None].expand(n, len(self.pa), -1)).sum(1) / len(self.pa) * K
        st, rs = out["soc_s_t"], d.soc[mol]
        cp, cm = ((st - rs) ** 2).sum(-1) / c["soc_s_t"] ** 2, ((st + rs) ** 2).sum(-1) / c["soc_s_t"] ** 2
        wst = d.sig_ok[mol][:, :, None].expand(-1, -1, K) * (d.own[mol][:, :, None] * d.ownT[mol][:, None, :])
        return tot, cp, cm, wst

    @torch.no_grad()
    def joint_signs(self, tS, tT, cp, cm, wst, tok):
        """(iS, iT) minimising tS[i] + tok (tT[j] + w_soc/K Σ_nm w c_nm(s_n t_m)) over all 2^K × 2^K choices."""
        Wm = 0.5 * self.w.soc_s_t / self.K * wst * (cp - cm)
        cross = torch.einsum("nab,ia,jb->nij", Wm, self.S_pm, self.S_pm)
        J = tS[:, :, None] + tok[:, None, None] * (tT[:, None, :] + cross)
        flat = J.flatten(1).argmin(1)
        return flat // len(self.S_pm), flat % len(self.S_pm)

    def triplet_energy_term(self, out, mol):
        T = out["triplet_energy"]
        cT = ((T - self.d.T[mol]) / self.c["energy_scale"]) ** 2
        ok = (self.d.T[mol] > 0).to(cT.dtype)
        return (ok * cT).sum() / ok[:, 0].sum().clamp(min=1)

    def triplet_terms(self, out, mol, iS, iT, tables):
        d, w, K = self.d, self.w, self.K
        cP = ((out["triplet_dipole"] - d.TP[mol]) ** 2).sum(-1) / self.c["dipole"] ** 2 * d.TP_ok[mol][:, None]
        cP = cP * d.ownT[mol]
        tot, cp, cm, wst = tables
        best = tot.gather(1, iT[:, None])[:, 0]
        sigma = self.S_pm[iS][:, :, None] * self.S_pm[iT][:, None, :]
        cS = torch.where(wst > 0, torch.where(sigma > 0, cp, cm), torch.minimum(cp, cm))
        cS = cS * (d.own[mol][:, :, None] * d.ownT[mol][:, None, :])
        per = (w.triplet_dipole * cP.sum(1) + best + w.soc_s_t * cS.sum((1, 2)) / K) / K
        ok = d.T_ok[mol]
        return (ok * per).sum() / ok.sum().clamp(min=1)

    # --- gradients and S0 -----------------------------------------------------------------------------------------
    def gradient_term(self, g, mol):
        d = self.d
        ai = d.atom_index(mol)
        ng = g.shape[1]
        d2 = (g - d.grad[ai][:, :ng]) ** 2 * d.grad_mask[ai][:, :ng]
        return d2.mean() / self.c["gradient"] ** 2

    def triplet_gradient_term(self, gT, mol):
        d = self.d
        ai = d.atom_index(mol)
        ng = gT.shape[1]
        wm = d.gradT_ok[ai][:, None] * d.ownT_atoms[ai][:, :ng]
        return (wm[..., None] * (gT - d.gradT[ai][:, :ng]) ** 2).sum() / (wm.sum().clamp(min=1) * 3) / self.c["triplet_gradient"] ** 2

    def s0_terms(self, e0, g0, mol):
        d, c = self.d, self.c
        ai = d.atom_index(mol)
        we, wa = d.E0_ok[mol], d.G0_ok[ai]
        le = (we * ((e0 - d.E0[mol]) / c["s0_energy"]) ** 2).sum() / we.sum().clamp(min=1)
        lg = (wa[:, None] * (g0 - d.G0[ai]) ** 2).sum() / (wa.sum().clamp(min=1) * 3) / c["s0_gradient"] ** 2
        return self.w.s0_energy * le + self.w.s0_gradient * lg

    # --- totals ---------------------------------------------------------------------------------------------------
    def training_loss(self, out, grads, mol):
        """Loss of one training batch. ``grads``: excitation-energy gradients of S1..S_G and T1..T_G and the S0 gradient."""
        if self.spectrum_only:
            state = self.spectrum_state_loss(out, mol)
            zero = state.detach().new_zeros(())
            return state, dict(state=state.detach(), pair=zero, ground=zero)
        w, K = self.w, self.K
        t = self.singlet_table(out, mol)
        if self.triplets_enabled:
            tables = self.triplet_table(out, mol)
            tot, cp, cm, wst = tables
            iS, iT = self.joint_signs(t["tot"].detach(), tot.detach(), cp.detach(), cm.detach(), wst, self.d.T_ok[mol])
        else:
            iS = t["tot"].detach().argmin(1)
        state, pair, ground = self.singlet_terms(t, mol, iS)
        total = state + w.interstate_dipole * pair + w.ground_dipole * ground
        total = total + w.gradient * self.gradient_term(grads["S"], mol)
        total = total + self.s0_terms(out["energy_s0_residual"], grads["S0"], mol)
        if self.triplets_enabled:
            total = total + w.triplet_energy * w.energy * self.triplet_energy_term(out, mol) / K
            total = total + self.triplet_terms(out, mol, iS, iT, tables)
            total = total + w.triplet_gradient * self.triplet_gradient_term(grads["T"], mol)
        return total, dict(state=state.detach(), pair=pair.detach(), ground=ground.detach())

    def validation_parts(self, out, grads, mol):
        """Per-batch validation terms (weighted by the batch size outside): triplet terms (joint signs), gradients, S0."""
        if self.spectrum_only:
            return {}
        w, K = self.w, self.K
        parts = dict(grad=float(self.gradient_term(grads["S"], mol)),
                     s0=float(self.s0_terms(out["energy_s0_residual"], grads["S0"], mol)))
        if not self.triplets_enabled:
            return parts
        t = self.singlet_table(out, mol)
        tables = self.triplet_table(out, mol)
        iS, iT = self.joint_signs(t["tot"], tables[0], tables[1], tables[2], tables[3], self.d.T_ok[mol])
        trip = w.triplet_energy * w.energy * self.triplet_energy_term(out, mol) / K + self.triplet_terms(out, mol, iS, iT, tables)
        parts.update(trip=float(trip), tgrad=float(self.triplet_gradient_term(grads["T"], mol)))
        return parts

    def validation_state(self, out, mol):
        """State term of the whole validation set, with the singlet signs chosen on the singlet terms alone."""
        if self.spectrum_only:
            state = self.spectrum_state_loss(out, mol)
            zero = state.new_zeros(())
            return state, zero, zero
        t = self.singlet_table(out, mol)
        pick = t["tot"].min(1)[1]
        return self.singlet_terms(t, mol, pick)
