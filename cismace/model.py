"""CIS-MACE: MACE features → effective Fock matrix and two-electron integrals → singlet and triplet CIS → properties."""
import math

import torch
from torch import nn

from .encoder import ELEMENTS, FeatureNorm, MACEEncoder
from .graph import Graph, scatter_mean, scatter_sum
from .hamiltonian import MAX_Z, CISHead
from .linalg import SymInvSqrt
from .properties import BOHR, GroundStateDipole, SpinOrbit, StateDipoles, dipole_operator

DEFAULT_CONFIG = dict(n_states=10, window=(16, 16), channels=128, n_layers=2, cutoff=5.0, n_rbf=20, norm_eps=1.0, eig_eps=1e-3,
                      eht_scale=0.25)


class RadialBasis(nn.Module):
    """sin(nπd/r_c)/d with a cosine cutoff envelope."""

    def __init__(self, n_rbf, cutoff):
        super().__init__()
        self.register_buffer("freq", torch.arange(1, n_rbf + 1) * math.pi / cutoff, persistent=False)
        self.cutoff = cutoff

    def forward(self, d):
        rbf = torch.sin(d[:, None] * self.freq) / d[:, None]
        fcut = 0.5 * (torch.cos(d * math.pi / self.cutoff) + 1) * (d < self.cutoff)
        return rbf, fcut


class CISMACE(nn.Module):
    """The CIS-MACE model.

    Parameters are the architecture (``DEFAULT_CONFIG``) and the normalisation constants of the training data:
    ``energy_shift`` and ``energy_scale`` (eV; excitation energy = head value × scale + shift), ``dipole_scale`` (Debye per head unit
    of the ground-state dipole) and ``s0_reference`` (eV per element, least-squares reference of the ground-state energy).

    ``forward`` takes a :class:`cismace.graph.Graph` and returns a dict of tensors in physical units (see README, "Outputs").
    With ``cis_reference=True`` it also returns the spatial CIS amplitudes, full Fock eigenvectors in the model's
    Löwdin basis and orbital eigenvalues converted to eV, occupied/virtual AO coefficients, and valid orbital counts.
    """

    def __init__(self, n_states=10, window=(16, 16), channels=128, n_layers=2, cutoff=5.0, n_rbf=20, norm_eps=1.0, eig_eps=1e-3,
                 eht_scale=0.25, cueq=False, energy_shift=0.0, energy_scale=1.0, dipole_scale=1.0, s0_reference=None,
                 eig_broadening_ev=None, electronic_backend="torch", ci_rank=0, ci_active=(4, 4)):
        super().__init__()
        # The head is in normalized energy units. BroadenedEigh adds a *squared* width to the squared gap.
        if eig_broadening_ev is not None:
            if not math.isfinite(eig_broadening_ev) or eig_broadening_ev < 0 or not math.isfinite(energy_scale) or energy_scale <= 0:
                raise ValueError("Eigenvector broadening must be nonnegative and the energy scale must be positive")
            eig_eps = (float(eig_broadening_ev) / float(energy_scale)) ** 2
        self.config = dict(n_states=n_states, window=tuple(window), channels=channels, n_layers=n_layers, cutoff=cutoff, n_rbf=n_rbf,
                           norm_eps=norm_eps, eig_eps=eig_eps, eht_scale=eht_scale)
        if eig_broadening_ev is not None:
            self.config["eig_broadening_ev"] = float(eig_broadening_ev)
        if electronic_backend != "torch":
            self.config["electronic_backend"] = electronic_backend
        if ci_rank not in (0, 2, 3) or len(ci_active) != 2 or any(int(k) != k or k < 1 for k in ci_active):
            raise ValueError("Variational CI requires rank 2 or 3 and positive occupied/virtual active dimensions")
        if ci_rank and electronic_backend != "torch":
            raise ValueError("The variational CI solver uses the PyTorch backend")
        self.ci_rank, self.ci_active = ci_rank, tuple(map(int, ci_active))
        if ci_rank:
            self.config.update(ci_rank=ci_rank, ci_active=self.ci_active)
        self.constants = dict(energy_shift=float(energy_shift), energy_scale=float(energy_scale), dipole_scale=float(dipole_scale),
                              s0_reference={int(k): float(v) for k, v in (s0_reference or {}).items()})
        self.n_states, self.cutoff = n_states, cutoff
        # modules are created in the order of the original implementation, so that a seed gives the same initial weights
        self.s0 = nn.Sequential(nn.Linear(channels * n_layers, 64), nn.SiLU(), nn.Linear(64, 1))   # atomic S0 terms from all MACE layers
        self.s0_atom_ref = nn.Parameter(torch.zeros(MAX_Z))                    # learned change of the element references (eV)
        self.encoder = MACEEncoder(channels, n_layers, cutoff, cueq=cueq)
        self.norm = FeatureNorm(channels, norm_eps)
        self.rbf = RadialBasis(n_rbf, cutoff)
        self.cis = CISHead(channels, n_states, n_rbf, window, eig_eps, eht_scale=eht_scale, electronic_backend=electronic_backend)
        self.dipoles = StateDipoles()
        self.soc = SpinOrbit()
        self.ground_dipole = GroundStateDipole(channels)
        ref = torch.zeros(MAX_Z, dtype=torch.float64)
        for Z, v in self.constants["s0_reference"].items():
            ref[Z] = v
        self.register_buffer("s0_reference", ref, persistent=False)

    def forward(self, g: Graph, triplets=True, properties=True, cis_reference=False, ci_integrals=None):
        z, r, i, j, batch, n_mol = g.args()
        bad = ~torch.isin(z, torch.tensor(ELEMENTS, device=z.device))
        if bool(bad.any()):
            raise ValueError(f"CIS-MACE covers H, C, N, O, F only (got Z = {sorted(set(z[bad].tolist()))})")
        c = self.constants
        vec = r[j] - r[i]
        d = vec.norm(dim=1)
        rbf, fcut = self.rbf(d)
        unit = vec / d[:, None]
        s, v, layer_scalars = self.encoder(z, r, i, j)
        s, v = self.norm(s, v)
        e0 = scatter_sum(self.s0(layer_scalars)[:, 0] + self.s0_atom_ref[z], batch, n_mol)        # eV, residual after the references
        e_ref = scatter_sum(self.s0_reference[z], batch, n_mol)
        head = self.cis(s, v, z, r, i, j, batch, n_mol, rbf, fcut, unit, triplets=triplets, orbitals_only=bool(self.ci_rank))
        if self.ci_rank:
            if triplets or cis_reference or ci_integrals is None:
                raise ValueError("Variational CI requires singlet-only calculation and physical AO integral inputs")
            from .variational_ci import active_integrals, solve_variational_ci

            rc = r - scatter_mean(r, batch, n_mol)[batch]
            operator = dipole_operator(rc, head["ell"], head["put"]) / BOHR
            h, eri, dipole = active_integrals(head, *ci_integrals, operator, self.ci_active, c["energy_scale"])
            gap, transition = solve_variational_ci(h, eri, dipole, self.ci_active[0], self.ci_rank, self.n_states, self.cis.eps)
            out = dict(energy_s0=e_ref + e0.to(e_ref.dtype), energy_s0_residual=e0,
                       singlet_energy=(gap + self.cis.offset) * c["energy_scale"] + c["energy_shift"])
            if properties:
                out["transition_dipole"] = transition * self.dipoles.log_gain[0].exp()
            return out
        out = dict(energy_s0=e_ref + e0.to(e_ref.dtype), energy_s0_residual=e0,
                   singlet_energy=head["energy"] * c["energy_scale"] + c["energy_shift"])
        if triplets:
            out["triplet_energy"] = head["triplet_energy"] * c["energy_scale"] + c["energy_shift"]
        if cis_reference:
            put = head["put"]
            overlap = self.cis.fock.valence_overlap(z, r, i, j, put)
            lowdin = SymInvSqrt.apply(overlap)
            out.update(cis_occupied_ao=lowdin @ head["Co"], cis_virtual_ao=lowdin @ head["Cv"],
                       cis_nocc=head["nocc"], cis_basis_size=put.size, cis_singlet_amplitudes=head["Y"],
                       cis_orbitals_lowdin=head["C"], cis_orbital_energies_ev=head["eps"] * c["energy_scale"])
            if triplets:
                out["cis_triplet_amplitudes"] = head["Yt"]
        if not properties:
            return out
        put = head["put"]
        rc = r - scatter_mean(r, batch, n_mol)[batch]
        dm = dipole_operator(rc, head["ell"], put)
        d_ov, d_vv, d_oo = self.dipoles.blocks(dm, head["Co"], head["Cv"])
        mu0 = self.ground_dipole(s, v, r, batch, n_mol) * c["dipole_scale"]                     # Debye
        K = self.n_states
        ar = torch.arange(K, device=r.device)
        X = self.dipoles.state_matrix(head["Y"], d_vv, d_oo)
        out.update(ground_dipole=mu0, transition_dipole=self.dipoles.transition(head["Y"], d_ov),
                   singlet_dipole=mu0[:, None] + X[:, ar, ar], singlet_interstate_dipole=X * (1 - torch.eye(K, device=r.device))[None, :, :, None])
        if triplets:
            Xt = self.dipoles.state_matrix(head["Yt"], d_vv, d_oo)
            soc0, soc = self.soc(z, batch, put.idx, head["Co"], head["Cv"], n_mol, head["Y"], head["Yt"], r, i, j)
            out.update(triplet_dipole=mu0[:, None] + Xt[:, ar, ar], triplet_interstate_dipole=Xt * (1 - torch.eye(K, device=r.device))[None, :, :, None],
                       soc_s0_t=soc0, soc_s_t=soc)
        return out
