# Training data format

`cismace-train` reads four NumPy `.npz` files that hold the same molecules in the same order (checked through `index`).
K is the number of states in the files (10 for the paper data); the model uses the first `model.n_states` of them.
Atom-resolved arrays are concatenated over molecules; molecule *m* owns atoms `offsets[m]:offsets[m+1]`.
All reference values are TD-ωB97X-D/6-31G(d) in the paper; any method that gives the same quantities can be used.

## `singlets` — geometries, splits and singlet labels

| key | shape | dtype | unit / meaning |
|---|---|---|---|
| `index` | (molecules,) | str | molecule name |
| `Z` | (atoms,) | int | atomic numbers (H, C, N, O, F) |
| `R` | (atoms, 3) | float | Cartesian coordinates, Å |
| `offsets` | (molecules + 1,) | int | first atom of each molecule |
| `subset` | (molecules,) | str | `train`, `val`, `test`, or `extra` (additional training rows, e.g. off-equilibrium structures; other values are ignored) |
| `split_pos` | (molecules,) | int | order inside the subset (`data.n_train` takes the first training molecules) |
| `e_ev` | (molecules, K) | float | S1..SK excitation energies, eV |
| `tdm` | (molecules, K, 3) | float | S0→Sn transition dipoles, e·bohr |
| `mu0` | (molecules, 3) | float | ground-state dipole, e·bohr |
| `mu_relaxed` | (molecules, K, 3) | float | relaxed excited-state dipoles, e·bohr (normalisation of the dipole terms) |
| `dcas` | (molecules, K, K, 3) | float | unrelaxed (CIS-type) dipole matrix of the excited states, e·bohr: excited-state dipoles on the diagonal |
| `dqr` | (molecules, K, K, 3) | float | excited-to-excited transition dipoles (quadratic response), e·bohr |
| `near_pole` | (molecules, K, K) | bool | pairs whose `dqr` is near a pole of the response (left out) |
| `grad` | (atoms, K + 1, 3) | float | total-energy gradients of S0, S1, …, SK, Hartree/bohr |
| `deg_S` | (molecules, K) | bool | degenerate states: only their energies (and energy gradients) are used |

The excited-state dipole label is `mu0 + 0.65 (dcas_nn − mu0)` (`loss.excited_dipole_scale`).

Rows of subset `extra` join the training molecules after the normalisation constants and the S0 element references have been taken
from the first `data.n_train` rows of `train`. Labels may be missing (NaN) for some rows: `mu0`, `mu_relaxed`, `dcas` and `dqr`
(and `mu0_T`, `dcas_T`, `dqr_T` in the triplet file) leave those rows out of the dipole terms. Gradients are used for S1–S3 and T1–T3
only (`loss.gradient_states`), so the columns of higher states may be NaN.

## `triplets` — triplet labels and spin–orbit couplings

| key | shape | dtype | unit / meaning |
|---|---|---|---|
| `index` | (molecules,) | str | as above |
| `label_ok_T` | (molecules,) | bool | molecules with usable triplet labels (others: no triplet terms) |
| `e_T` | (molecules, K) | float | T1..TK excitation energies, eV |
| `mu0_T` | (molecules, 3) | float | ground-state dipole of the triplet calculation, e·bohr |
| `dcas_T` | (molecules, K, K, 3) | float | unrelaxed dipole matrix of the triplets, e·bohr |
| `dqr_T` | (molecules, K, K, 3) | float | triplet excited-to-excited transition dipoles, e·bohr |
| `pole_T` | (molecules, K, K) | bool | pairs near a pole (left out) |
| `soc_st` | (molecules, K, K + 1, 3) | float | spin–orbit couplings ⟨Tm|H_SO|S⟩ for S = S0, S1, …, SK, Cartesian components of the reduced vector, cm⁻¹ |
| `sig_ok` | (molecules, K) | bool | singlets whose SOC sign is aligned with the sign of `tdm` |
| `deg_T` | (molecules, K) | bool | degenerate triplets: energies only |

## `triplet_gradients`

| key | shape | dtype | unit / meaning |
|---|---|---|---|
| `index` | (molecules,) | str | as above |
| `has` | (molecules,) | bool | molecules with triplet gradients |
| `grad_T` | (atoms, K, 3) | float | total-energy gradients of T1..TK, Hartree/bohr |

## `ground_state`

| key | shape | dtype | unit / meaning |
|---|---|---|---|
| `index` | (molecules,) | str | as above |
| `ok` | (molecules,) | bool | molecules with S0 labels |
| `e0_ev` | (molecules,) | float | total S0 energy, eV |
| `g0` | (atoms, 3) | float | S0 energy gradient, eV/Å |

The S0 energy is learned as the residual after least-squares element references fitted on the training molecules
(stored in the weights file as `constants.s0_reference`).

`tests/test_train_step.py` writes a small synthetic data set in this format.
