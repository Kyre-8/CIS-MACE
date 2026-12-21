"""Symmetric eigensolvers with backward passes that stay finite at (near-)degeneracies."""
import torch


def eigh(A, chunk=2048):
    """``torch.linalg.eigh`` over any batch shape, in chunks (the CUDA workspace grows with the batch)."""
    flat = A.reshape(-1, *A.shape[-2:])
    if len(flat) <= chunk:
        return torch.linalg.eigh(A)
    parts = [torch.linalg.eigh(flat[k:k + chunk]) for k in range(0, len(flat), chunk)]
    L, U = torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts])
    return L.reshape(*A.shape[:-1]), U.reshape(A.shape)


class BroadenedEigh(torch.autograd.Function):
    """Eigenvalues (ascending) and eigenvectors of symmetric matrices with a Lorentzian-broadened backward pass.

    The exact eigenvector gradient contains 1/(λ_j − λ_i); it is replaced by (λ_j − λ_i)/((λ_j − λ_i)² + eps).
    ``eps`` is the squared broadening width in the matrix's energy units.
    The eigenvalue gradient is exact. eps = 0 gives the exact gradient.
    """

    @staticmethod
    def forward(ctx, A, eps):
        L, U = eigh(A)
        ctx.save_for_backward(L, U)
        ctx.eps = eps
        return L, U

    @staticmethod
    def backward(ctx, gL, gU):
        L, U = ctx.saved_tensors
        inner = torch.zeros_like(U)
        if gU is not None:
            d = L[..., None, :] - L[..., :, None]                                  # λ_j − λ_i
            inner = d / (d ** 2 + ctx.eps).clamp(min=1e-30) * (U.transpose(-1, -2) @ gU)
        if gL is not None:
            inner = inner + torch.diag_embed(gL)
        gA = U @ inner @ U.transpose(-1, -2)
        return (gA + gA.transpose(-1, -2)) / 2, None


class SymInvSqrt(torch.autograd.Function):
    """S^(−1/2) of symmetric positive-definite matrices with the exact (Daleckii–Krein) gradient."""

    @staticmethod
    def forward(ctx, A):
        L, U = eigh(A)
        L = L.clamp(min=1e-3)
        s = L.rsqrt()
        ctx.save_for_backward(L, U, s)
        return U @ torch.diag_embed(s) @ U.transpose(-1, -2)

    @staticmethod
    def backward(ctx, g):
        L, U, s = ctx.saved_tensors
        d = L[..., :, None] - L[..., None, :]
        mid = (L[..., :, None] + L[..., None, :]) / 2
        close = d.abs() <= 1e-4 * mid
        D = torch.where(close, -0.5 * mid ** -1.5, (s[..., :, None] - s[..., None, :]) / torch.where(close, torch.ones_like(d), d))
        gs = U.transpose(-1, -2) @ ((g + g.transpose(-1, -2)) / 2) @ U
        return U @ (gs * D) @ U.transpose(-1, -2)
