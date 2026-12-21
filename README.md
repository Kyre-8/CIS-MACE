# CIS-MACE

Molecular excited-state prediction using CIS-MACE and a differentiable CIS(D)-type doubles correction. This repository contains the source and configuration used for the QCDGE A9 20,000-molecule training run, together with its data preparation utility.

The original CIS-MACE implementation and architecture are by Masaya Hagai, Kazuhiro J. Fujimoto, and Takeshi Yanai. See the [upstream repository](https://github.com/masaya0222/cis-mace) and the [original paper](https://doi.org/10.26434/chemrxiv.15012995/v2). The MIT license and original citation metadata are retained.

## Installation

Install a PyTorch build for the target CPU or GPU, then run from the repository directory:

```bash
python -m pip install -e .
python -m pip install pyscf h5py
```

The same MACE and e3nn versions as the upstream project are specified in `pyproject.toml`. The verified server environment used PyTorch 2.8.0+cu128, MACE 0.3.16, e3nn 0.4.4 and PySCF 2.15.1, with cuEquivariance 0.13.0 and cuEquivariance-Torch 0.13.0 available for Clebsch–Gordan basis construction.

## QCDGE training

Download the A9 HDF5 dataset from [QCDGE](https://doi.org/10.1038/s41597-024-03788-x). Generate the selected dataset and genuine valence AO integrals in the repository directory:

```bash
python examples/prepare_qcdge_training.py /path/to/A_9.hdf5 data/qcdge_A9_20k_seed0 --count 20000 --seed 0
python examples/prepare_cisd_integrals.py data/qcdge_A9_20k_seed0/singlets.npz data/qcdge_A9_20k_seed0_cisd --workers 16
python -m cismace.training.trainer configs/qcdge-A9-20k-cisd.yaml
```

The configuration uses S1–S10, a joint excitation-energy and oscillator-strength loss, 50 epochs, batch size 10, learning rate 1e-4, original eigenvector-gradient regularizer 1e-3, and a fixed Gaussian spectral standard deviation of 0.10 eV. The CIS(D) correction is introduced over the first five epochs. Its separate denominator regularizer is 0.10 eV. After correction, the excited-state energy and transition dipole arrays are reordered consistently by energy.

AO integrals are computed with PySCF in the model's physical valence basis. The differentiable doubles contraction uses the MACE Fock eigenpairs and the original CIS amplitudes. The resulting method is a CIS(D)-type extension of the learned CIS-MACE reference.

The Slurm scripts in `examples/` contain the environment path used on the original GPU server. Adjust the Python and dependency paths for the target cluster. Source datasets, integral caches, trained weights and logs are supplied separately.

## GradSCF electronic backend

The optional `model.electronic_backend=gradscf` setting uses GradSCF 1.0.0
and JAX for the two electronic eigensolves and singlet CIS(D) correction.
MACE, the learned Fock and CIS matrix assembly, the loss and AdamW remain in
PyTorch. DLPack transfers tensor storage and a custom PyTorch autograd Function
uses `jax.vjp` to return derivatives with respect to the electronic inputs.

For the existing A9 experiment, install the GradSCF CUDA release matching the
GPU environment, then run:

```bash
cismace-train configs/qcdge-A9-20k-gradscf.yaml
```

The existing `model.eig_eps` and `training.cisd_eta_ev` settings select the
corresponding regularized response and denominator formulas. A zero value
selects GradSCF's native isolated-root response or native unshifted CIS(D),
respectively. The regularized CIS(D) contractions adapt the MIT-licensed
GradSCF 1.0.0 implementation in `gradscf/tddft/cisd.py`.
The bridge supports first-order parameter gradients for singlet energy and
oscillator-strength or curve objectives. Coordinate-gradient losses require a
higher-order cross-framework derivative and are not supported by this bridge.

GradSCF assumes canonical Hartree–Fock orbitals in its standard CIS(D) validation.
Here the orbitals and CIS roots come from the learned effective Hamiltonian,
so the correction retains the CIS-MACE model's approximate-reference scope.
See [GradSCF](https://github.com/STOKES-DOT/GradSCF) for installation and method details.

## Variational CISD and CISDT

The PyTorch-only active-space CISD and CISDT paths use the physical cached AO
integrals and a common 4+4 MACE orbital space. See [method and training configuration](docs/variational_ci.md).
