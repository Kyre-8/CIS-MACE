"""Optional GradSCF/JAX electronic solver with a PyTorch first-order VJP."""
import os
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable

# PyTorch and JAX share the accelerator during a training step.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax
import jax.numpy as jnp
from gradscf.solvers import EigenResponseConfig, EigenSolverConfig, solve_hermitian

jax.config.update("jax_enable_x64", True)


def _to_jax(tensor):
    return jax.dlpack.from_dlpack(tensor.detach().contiguous())


def _to_torch(array, dtype):
    return torch.utils.dlpack.from_dlpack(array).to(dtype=dtype)


class _JaxVJP(torch.autograd.Function):
    """Transfer arrays by DLPack and explicitly compose the two AD systems."""

    @staticmethod
    def forward(ctx, function, *tensors):
        arrays = tuple(_to_jax(tensor) for tensor in tensors)
        active = tuple(i for i, needed in enumerate(ctx.needs_input_grad[1:]) if needed)

        def evaluate(*differentiable):
            inputs = list(arrays)
            for i, value in zip(active, differentiable):
                inputs[i] = value
            return function(*inputs)

        if active:
            outputs, ctx.pullback = jax.vjp(evaluate, *(arrays[i] for i in active))
        else:
            outputs = function(*arrays)
        ctx.active = active
        ctx.input_dtypes = tuple(tensor.dtype for tensor in tensors)
        ctx.outputs = outputs
        ctx.set_materialize_grads(False)
        return tuple(_to_torch(output, tensors[0].dtype) for output in outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        cotangents = tuple(jnp.zeros_like(output) if gradient is None else _to_jax(gradient).astype(output.dtype)
                           for output, gradient in zip(ctx.outputs, gradients))
        inputs = [None] * len(ctx.input_dtypes)
        for i, gradient in zip(ctx.active, ctx.pullback(cotangents)):
            inputs[i] = _to_torch(gradient, ctx.input_dtypes[i])
        return None, *inputs


@lru_cache(maxsize=128)
def _eigensolver(nroots, eps):
    config = EigenSolverConfig(method="dense", nroots=nroots)
    response = EigenResponseConfig(target="eigenpairs")

    def native(matrix):
        return solve_hermitian(matrix, config=config, response=response)

    if eps == 0:
        def solve(matrix):
            result = native(matrix)
            values = jnp.where(result.converged, result.values, jnp.nan)
            return values, result.vectors
    else:
        # Preserve the original CIS-MACE Lorentzian eigenvector response.
        # All eigenvectors are required for coupling to unselected roots.
        @jax.custom_vjp
        def solve(matrix):
            values, vectors = full_spectrum(matrix)
            return values[:nroots], vectors[:, :nroots]

        def full_spectrum(matrix):
            result = solve_hermitian(matrix, config=EigenSolverConfig(method="dense", nroots=matrix.shape[0]))
            return jnp.where(result.converged, result.raw_values, jnp.nan), result.raw_vectors

        def forward(matrix):
            values, vectors = full_spectrum(matrix)
            return (values[:nroots], vectors[:, :nroots]), (values, vectors)

        def backward(saved, gradients):
            values, vectors = saved
            value_grad, vector_grad = gradients
            pad = values.shape[0] - nroots
            vector_grad = jnp.pad(vector_grad, ((0, 0), (0, pad)))
            value_grad = jnp.pad(value_grad, (0, pad))
            gap = values[None, :] - values[:, None]
            inner = gap / (gap**2 + eps) * (vectors.T @ vector_grad) + jnp.diag(value_grad)
            gradient = vectors @ inner @ vectors.T
            return ((gradient + gradient.T) / 2,)

        solve.defvjp(forward, backward)

    def symmetric_solve(matrix):
        matrix = matrix.astype(jnp.float64)
        # The Torch CIS products are symmetric to float32 precision. Remove
        # roundoff asymmetry before GradSCF's float64 structure check.
        return solve((matrix + matrix.T) / 2)

    return jax.jit(jax.vmap(symmetric_solve))


def eigh(matrix, valid, eps, nroots=None):
    """Solve physical blocks by size; exclude the artificial padding spectrum."""
    batch, dimension, _ = matrix.shape
    size = valid.sum(1)
    solutions = [None] * batch
    for count in torch.unique(size).tolist():
        rows = (size == count).nonzero(as_tuple=True)[0]
        indices = valid[rows].nonzero(as_tuple=True)[1].reshape(len(rows), count)
        roots = count if nroots is None else min(count, nroots)
        physical = matrix[rows[:, None, None], indices[:, :, None], indices[:, None, :]]
        values, vectors = _JaxVJP.apply(_eigensolver(roots, float(eps)), physical)
        for k, row in enumerate(rows.tolist()):
            retained = dimension if nroots is None else nroots
            embedding = torch.nn.functional.one_hot(indices[k], dimension).T.to(matrix.dtype)
            eigenvectors = embedding @ vectors[k]
            eigenvalues = values[k]
            if retained > roots:
                padded = (~valid[row]).nonzero(as_tuple=True)[0][:retained - roots]
                eigenvectors = torch.cat((eigenvectors, torch.nn.functional.one_hot(padded, dimension).T.to(matrix.dtype)), dim=1)
                eigenvalues = torch.cat((eigenvalues, matrix[row, padded, padded]))
            solutions[row] = (eigenvalues, eigenvectors)
    return tuple(torch.stack(items) for items in zip(*solutions))


def _pair_matrix(packed, dimension):
    count = dimension * (dimension + 1) // 2
    pair = jnp.arange(count)
    high = jnp.maximum(pair[:, None], pair[None, :])
    low = jnp.minimum(pair[:, None], pair[None, :])
    return packed[high * (high + 1) // 2 + low]


def _regularized_doubles(eri, orbital, energy, amplitude, nocc, eta):
    """GradSCF's restricted CIS(D) contractions with the existing real level shift.

    Adapted from GradSCF v1.0.0, gradscf/tddft/cisd.py (MIT license).
    The only change to its contractions is the two reciprocal denominators.
    """
    from gradscf.tddft.cisd import _spin_blocks, _spatial_to_spin_singlet_amplitudes

    occ, virt = slice(0, nocc), slice(nocc, None)
    gijab, gabcj, gkaij, g_jckb = _spin_blocks(eri[occ, virt, occ, virt], eri[virt, virt, virt, occ],
                                               eri[virt, occ, virt, virt], eri[occ, occ, virt, occ])
    eo = jnp.repeat(orbital[occ], 2)
    ev = jnp.repeat(orbital[virt], 2)
    d = ev[None, None, :, None] + ev[None, None, None, :] - eo[:, None, None, None] - eo[None, :, None, None]
    inverse = lambda x: x / (x**2 + eta**2)
    t = -gijab * inverse(d)
    r_ab = -jnp.einsum("jckb,jkca->ab", g_jckb, t)
    r_ij = -jnp.einsum("jakb,ikab->ij", g_jckb, t)
    spin = _spatial_to_spin_singlet_amplitudes(amplitude / jnp.sqrt(2.0))

    def root(b, omega):
        u = (jnp.einsum("abcj,ic->ijab", gabcj, b) - jnp.einsum("abci,jc->ijab", gabcj, b)
             + jnp.einsum("kaij,kb->ijab", gkaij, b) - jnp.einsum("kbij,ka->ijab", gkaij, b))
        direct = -0.25 * jnp.sum(u**2 * inverse(d - omega))
        w = jnp.einsum("jkbc,ikac,jb->ia", gijab, t, b)
        indirect = (jnp.einsum("ia,ib,ab->", b, b, r_ab) + jnp.einsum("ic,jc,ij->", b, b, r_ij)
                    + jnp.einsum("ia,ia->", b, w))
        return direct + indirect

    return jax.vmap(root)(spin, energy)


@lru_cache(maxsize=128)
def _doubles_solver(nocc, eta):
    from gradscf.ci import CISResult, cis_d_correction
    from gradscf.tddft.cisd import _restricted_mo_eri_tensor

    def solve(coefficients, orbitals, energies, amplitudes, packed):
        c, eps, omega, y, packed = (array.astype(jnp.float64) for array in
                                  (coefficients, orbitals, energies, amplitudes, packed))
        eri = _restricted_mo_eri_tensor(SimpleNamespace(eri_pair_matrix=_pair_matrix(packed, c.shape[0])), c)
        if eta != 0:
            correction = _regularized_doubles(eri, eps, omega, y, nocc, eta)
        else:
            # CIS-MACE's eigenvectors are stored in float32. Restore unit norm
            # in float64 before passing them to the native validation contract.
            y = y / jnp.linalg.norm(y, axis=(1, 2), keepdims=True)
            singles = CISResult(omega, y, jnp.zeros_like(omega), jnp.isfinite(omega), amplitude_response=True)
            correction = cis_d_correction(eri, eps, singles, nocc=nocc).corrections
        return (correction,)

    return jax.jit(jax.vmap(solve))


def doubles(coefficients, orbitals, energies, amplitudes, packed, nocc, eta):
    """Augment supplied CIS roots using GradSCF, in Hartree and canonical order."""
    return _JaxVJP.apply(_doubles_solver(nocc, float(eta)), coefficients, orbitals, energies, amplitudes, packed)[0]
