"""Training data: four .npz files with the same molecules in the same order (keys in docs/data_format.md)."""
import numpy as np
import torch

from ..graph import build_graph
from ..predict import oscillator_strength
from ..spectrum import gaussian_spectrum_inner

AU2D = 2.541746                                                                # e·bohr → Debye
HA_BOHR = 27.211386 / 0.52917721                                               # Ha/bohr → eV/Å
S0_ELEMENTS = (1, 6, 7, 8, 9)


class TrainingData:
    """Molecules and labels on one device.

    singlets: Z, R (Å), offsets, subset ("train"/"val"/"test"/"extra"), split_pos, e_ev, tdm, mu0, dcas, dqr, near_pole, mu_relaxed, grad, deg_S
    triplets: e_T, mu0_T, dcas_T, dqr_T, pole_T, soc_st, sig_ok, deg_T, label_ok_T
    triplet_gradients: grad_T, has;  ground_state: e0_ev, g0, ok.  Every file has ``index`` (molecule names, checked for the same order).
    """

    def __init__(self, singlets, triplets, triplet_gradients, ground_state, device, n_states=10, n_train=None, limit=0,
                 cutoff=5.0, excited_dipole_scale=0.65, triplets_enabled=True):
        K = self.K = n_states
        self.device, self.cutoff = device, cutoff
        self.triplets_enabled = bool(triplets_enabled)
        z = np.load(singlets)
        self.names = np.asarray(z["index"])
        offsets = z["offsets"]
        self.offsets = torch.as_tensor(offsets[:-1], device=device)
        self.n_atoms = torch.as_tensor(np.diff(offsets), device=device)
        self.Z = torch.as_tensor(z["Z"].astype(np.int64), device=device)
        self.R = torch.as_tensor(z["R"], dtype=torch.float32, device=device)
        self.split = {}
        for name in ("train", "val", "test"):
            rows = np.nonzero(z["subset"] == name)[0]
            rows = rows[np.argsort(z["split_pos"][rows], kind="stable")]
            self.split[name] = torch.as_tensor(rows[:limit] if limit else rows, device=device)
        # normalisation constants and element references come from these; rows of subset "extra" (e.g. off-equilibrium structures)
        # join the training molecules afterwards
        self.scale_idx = self.split["train"][:n_train] if n_train else self.split["train"]
        extra = np.nonzero(z["subset"] == "extra")[0]
        extra = extra[:limit] if limit else extra
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
        self.f32 = f32
        e_ev = np.asarray(z["e_ev"])
        if not np.isfinite(e_ev[:, :K]).all():
            raise ValueError("every molecule needs singlet energies S1..SK")
        self.E = f32(e_ev[:, :K])
        self.mu = f32(z["tdm"][:, :K])
        self.F = f32(z["f"][:, :K]) if "f" in z.files else oscillator_strength(self.E, self.mu)
        P_rel, G = f32(z["mu_relaxed"][:, :K] * AU2D), f32(z["mu0"] * AU2D)
        X = f32(z["dqr"][:, :K, :K] * AU2D)
        X_cis = f32(z["dcas"][:, :K, :K] * AU2D)
        self.pole = torch.as_tensor(z["near_pole"][:, :K, :K], device=device)
        states = torch.arange(K, device=device)
        P = G[:, None] + excited_dipole_scale * (X_cis[:, states, states] - G[:, None])   # excited-state dipole label (CIS type, one constant)
        self.P_ok, self.G_ok, self.X_ok = (torch.isfinite(t).flatten(1).all(1).float() for t in (P, G, X))
        self.P, self.G, self.X, self.P_rel = (torch.nan_to_num(t) for t in (P, G, X, P_rel))
        grad = z["grad"]                                                       # (atoms, 1 + states, 3) total gradients S0, S1, …, Ha/bohr
        self.grad = f32((grad[:, 1:K + 1] - grad[:, :1]) * HA_BOHR)            # excitation-energy gradients, eV/Å
        dS = np.asarray(z["deg_S"][:, :K], bool)                               # degenerate states: energy (and energy gradient) labels only
        self.own = f32(~dS)
        self.grad_mask = f32(np.repeat((~dS).astype(np.float32), np.diff(offsets), axis=0))[:, :, None]
        if self.triplets_enabled:
            # triplets
            tz = np.load(triplets)
            assert (np.asarray(tz["index"]) == self.names).all(), "the triplet file must have the molecules of the singlet file in the same order"
            okT = np.asarray(tz["label_ok_T"], bool)
            self.T = f32(np.where(okT[:, None], tz["e_T"][:, :K], -1.0))
            self.T_ok = f32(okT)
            nan0 = lambda a: np.nan_to_num(np.asarray(a, np.float64))
            fin = lambda a: np.isfinite(np.asarray(a, np.float64))
            kk = np.arange(K)
            mu0T = nan0(tz["mu0_T"]) * AU2D
            self.TP = f32(mu0T[:, None] + excited_dipole_scale * (nan0(tz["dcas_T"])[:, kk, kk] * AU2D - mu0T[:, None]))
            self.TP_ok = f32(fin(tz["mu0_T"]).all(-1) & fin(tz["dcas_T"])[:, kk, kk].all((-1, -2)))
            self.TX = f32(nan0(tz["dqr_T"])[:, :K, :K] * AU2D)
            self.TX_ok = f32(fin(tz["dqr_T"])[:, :K, :K].all((1, 2, 3)))
            self.poleT = torch.as_tensor(tz["pole_T"][:, :K, :K], device=device)
            self.soc0 = f32(nan0(tz["soc_st"])[:, :K, 0])                          # (molecules, T, 3) cm⁻¹
            self.soc = f32(nan0(tz["soc_st"])[:, :K, 1:K + 1].transpose(0, 2, 1, 3))   # (molecules, S, T, 3)
            self.sig_ok = f32(tz["sig_ok"][:, :K])                                 # singlet states whose sign is tied to the transition dipole labels
            dT = np.asarray(tz["deg_T"][:, :K], bool)
            self.ownT = f32(~dT)
            self.ownT_atoms = f32(np.repeat((~dT).astype(np.float32), np.diff(offsets), axis=0))
            gz = np.load(triplet_gradients)
            assert (np.asarray(gz["index"]) == self.names).all()
            self.gradT = f32((gz["grad_T"][:, :K] - grad[:, :1]) * HA_BOHR)
            tg_mol = okT & np.asarray(gz["has"], bool)
            self.tg_mol = f32(tg_mol)
            self.gradT_ok = f32(np.repeat(tg_mol, np.diff(offsets)).astype(np.float32))
        # ground state: energy as the residual after least-squares element references
        sz = np.load(ground_state)
        assert (np.asarray(sz["index"]) == self.names).all()
        ok0 = np.asarray(sz["ok"], bool)
        e0 = np.nan_to_num(np.asarray(sz["e0_ev"], np.float64))
        mol_of_atom = np.repeat(np.arange(len(ok0)), np.diff(offsets))
        counts = np.stack([np.bincount(mol_of_atom, weights=(np.asarray(z["Z"]) == el).astype(float), minlength=len(ok0)) for el in S0_ELEMENTS], 1)
        trn = self.scale_idx.cpu().numpy()
        trn = trn[ok0[trn]]
        self.s0_reference = np.linalg.lstsq(counts[trn], e0[trn], rcond=None)[0]
        e0_res = e0 - counts @ self.s0_reference
        self.e0_scale = float(np.std(e0_res[trn]))
        self.E0, self.E0_ok = f32(e0_res), f32(ok0)
        self.G0 = f32(np.nan_to_num(sz["g0"]))
        self.G0_ok = f32(np.repeat(ok0, np.diff(offsets)))
        self.g0_scale = float(torch.sqrt((self.G0[self.atom_index(self.scale_idx)] ** 2).mean()))
        self.train_idx = torch.cat([self.scale_idx, torch.as_tensor(extra, device=device, dtype=self.scale_idx.dtype)])

    def atom_index(self, mol):
        """Global atom indices of a batch of molecules, in the order of graph()."""
        n, start = self.n_atoms[mol], self.offsets[mol]
        ar = torch.arange(int(n.max()), device=self.device)
        return (start[:, None] + ar[None])[ar[None] < n[:, None]]

    def graph(self, mol):
        atoms = self.atom_index(mol)
        return build_graph(self.Z[atoms], self.R[atoms], self.n_atoms[mol], self.cutoff)

    def scales(self, scale_states=3, spectrum_only=False, spectrum_sigma_ev=0.10):
        """Normalisation constants from the training molecules (S1..S{scale_states} for the singlet terms)."""
        S, tr = scale_states, self.scale_idx
        E = self.E[:, :S][tr]
        c = dict(energy_shift=float(E.mean()), energy_scale=float(E.std()))
        c["transition"] = float(torch.sqrt((self.mu[:, :S][tr] ** 2).sum(-1).mean() / 3))
        if spectrum_only:
            ground_scale = float(torch.sqrt((self.G[tr] ** 2).mean()))
            c["dipole"] = ground_scale if np.isfinite(ground_scale) and ground_scale > 0 else 1.0
            c["oscillator_strength"] = max(float(self.F[tr].square().mean().sqrt()), 1e-8)
            c["spectrum_l2"] = max(float(gaussian_spectrum_inner(self.E[tr], self.F[tr], self.E[tr], self.F[tr], spectrum_sigma_ev).mean()), 1e-12)
            return c
        c["dipole"] = float(torch.sqrt((self.P_rel[:, :S][tr] ** 2).sum(-1).mean() / 3))
        a3, b3 = torch.triu_indices(S, S, 1)
        c["pair"] = float(torch.sqrt((self.X[:, :S, :S][tr][:, a3, b3] ** 2).sum(-1).mean() / 3))
        c["gradient"] = float(torch.sqrt((self.grad[self.atom_index(tr)][:, :S] ** 2).mean()))
        if self.triplets_enabled:
            trk = tr[self.T_ok[tr] > 0]
            c["soc_s0_t"] = float(torch.sqrt((self.soc0[trk] ** 2).sum(-1).mean() / 3))
            c["soc_s_t"] = float(torch.sqrt((self.soc[trk] ** 2).sum(-1).mean() / 3))
            K = self.K
            pa, pb = torch.triu_indices(K, K, 1, device=self.device)
            okp = (~self.poleT[trk][:, pa, pb]).float() * self.TX_ok[trk][:, None]
            c["triplet_pair"] = float(torch.sqrt(((self.TX[trk][:, pa, pb] ** 2).sum(-1) * okp).sum() / okp.sum().clamp(min=1) / 3)) if len(pa) else 1.0
            tga = self.atom_index(tr[self.tg_mol[tr] > 0])
            c["triplet_gradient"] = float(torch.sqrt((self.gradT[tga] ** 2).mean()))
        c["s0_energy"], c["s0_gradient"] = self.e0_scale, self.g0_scale
        return c
