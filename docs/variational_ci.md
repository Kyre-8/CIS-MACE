# Variational MACE-CISD and MACE-CISDT

The two paths retain the MACE encoder, effective Fock operator, initialized
parameter tensors, state count, dipole readout, energy calibration, QeMFi split
and optical objective. Each configuration uses four occupied and four virtual
orbitals nearest the HOMO–LUMO gap. Other occupied orbitals remain doubly occupied.

The molecular orbitals are the eigenvectors of the learned Fock matrix, with
the physical Löwdin inverse square root used for the genuine AO-to-MO ERI
transformation. In head energy units, with active occupied indices i,

```
h[p,q] = epsilon[p] delta[p,q] - sum_i (2 (pq|ii) - (pi|iq))
```

This is the frozen-occupied effective one-electron Hamiltonian consistent with
the active Fock spectrum. The Hamiltonian uses a single spatial ERI tensor with
the physical permutation symmetries, in chemists' notation.

The projected electronic Hamiltonian is

```
H = sum_pq h[p,q] E[p,q]
    + 1/2 sum_pqrs (pq|rs) (E[p,q] E[r,s] - delta[q,r] E[p,s])
E[p,q] = sum_spin creation(p,spin) annihilation(q,spin)
```

CISD contains the reference and every single and double substitution; CISDT
also includes every triple substitution. Their 4+4 spaces contain 361 and
1545 M_s=0 determinants, or 153 and 569 singlet CSFs, respectively. The singlet projection uses the exact
nullspace of S² in each spatial occupation pattern. Hamiltonian matrix elements
follow the Slater–Condon rules, including signed single and double connections.
All eleven lowest singlet eigenpairs are solved together. The excitation gaps
are E_n - E_0 between correlated roots of the same Hamiltonian, followed by the
original CIS-MACE learned offset and energy scale/shift calibration.

The transition moment uses the full CI one-particle transition density between
the correlated ground and excited roots and the same MACE dipole operator/gain.
Oscillator strengths use the final excitation energies. The original Lorentzian
eigenvector-gradient regularizer is retained. Neither a perturbative doubles
denominator nor a CIS(D) correction ramp occurs in variational CISD/CISDT.

The independent tests compare the rank-truncated matrices, excitation gaps and
transition strengths with the corresponding projected PySCF FCI Hamiltonian.

```bash
python -m cismace.training.trainer configs/qemfi-acrolein-cisd.yaml
python -m cismace.training.trainer configs/qemfi-acrolein-cisdt.yaml
```
