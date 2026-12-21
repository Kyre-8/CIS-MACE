"""Independent Slater–Condon, singlet and transition-dipole checks."""
import numpy as np
import pytest
import torch

from cismace.variational_ci import dense_ci_matrices, determinant_space, effective_one_electron, solve_variational_ci


def random_spatial_integrals(n, seed=9):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, n))
    h = (h + h.T) / 2
    factors = rng.normal(size=(n, n, 6))
    factors = (factors + factors.transpose(1, 0, 2)) / 2
    eri = np.einsum('pqk,rsk->pqrs', factors, factors) * .1
    dipole = rng.normal(size=(n, n, 3))
    dipole = (dipole + dipole.transpose(1, 0, 2)) / 2
    return h, eri, dipole


@pytest.mark.parametrize('rank', [2, 3])
def test_projected_fci_energies_and_transition_dipoles(rank):
    pytest.importorskip('pyscf')
    from pyscf.fci import cistring, direct_spin1, spin_op

    n, nocc = 4, 2
    h, eri, dipole = random_spatial_integrals(n)
    strings = cistring.make_strings(range(n), nocc)
    count = len(strings)
    reference = (1 << nocc) - 1
    rank_per_string = [(int(s) & ~reference).bit_count() for s in strings]
    allowed = [i*count+j for i in range(count) for j in range(count) if rank_per_string[i] + rank_per_string[j] <= rank]
    h2 = direct_spin1.absorb_h1e(h, eri, n, (nocc, nocc), .5)

    def projected_matrix(action):
        columns = []
        for col in allowed:
            x = np.zeros((count, count))
            x.flat[col] = 1
            columns.append(np.asarray(action(x)).reshape(-1)[allowed])
        return np.column_stack(columns)

    fci_matrix = projected_matrix(lambda x: direct_spin1.contract_2e(h2, x, n, (nocc, nocc)))
    s2 = projected_matrix(lambda x: spin_op.contract_ss(x, n, (nocc, nocc)))
    sv, su = np.linalg.eigh(s2)
    u = su[:, np.abs(sv) < 1e-8]
    energies, states = np.linalg.eigh(u.T @ fci_matrix @ u)
    reference_mu = []
    for component in range(3):
        op = projected_matrix(lambda x: direct_spin1.contract_1e(dipole[:, :, component], x, n, (nocc, nocc)))
        reference_mu.append((states.T @ u.T @ op @ u @ states)[0, 1:4])
    reference_mu = np.array(reference_mu).T
    inputs = [torch.tensor(a[None], dtype=torch.double, requires_grad=True) for a in (h, eri, dipole)]
    matrix, _ = dense_ci_matrices(*inputs, nocc, rank)
    torch.testing.assert_close(torch.linalg.eigvalsh(matrix)[0], torch.tensor(energies), atol=1e-9, rtol=1e-9)
    excitation, mu = solve_variational_ci(*inputs, nocc, rank, 3, 1e-3)
    torch.testing.assert_close(excitation[0], torch.tensor(energies[1:4]-energies[0]), atol=1e-9, rtol=1e-9)
    # A real CI eigenvector's sign is arbitrary; oscillator strengths are not.
    torch.testing.assert_close(mu[0].square().sum(-1), torch.tensor((reference_mu**2).sum(-1)), atol=1e-9, rtol=1e-9)
    (excitation.square().sum()+mu.square().sum()).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.norm() > 0 for x in inputs)


def test_effective_one_electron_and_space_sizes():
    nocc, nvir = 4, 4
    assert len(determinant_space(nocc, nvir, 2)) == 361
    assert len(determinant_space(nocc, nvir, 3)) == 1545
    n = nocc+nvir
    _, eri, _ = random_spatial_integrals(n)
    eri = torch.tensor(eri[None], dtype=torch.double)
    energy = torch.linspace(-2, 2, n, dtype=torch.double)[None]
    h = effective_one_electron(energy, eri, nocc)
    reconstructed = h.clone()
    for i in range(nocc):
        reconstructed += 2*eri[:, :, :, i, i] - eri[:, :, i, i, :]
    torch.testing.assert_close(reconstructed, torch.diag_embed(energy))


def test_exact_first_order_response():
    h, eri, dipole = [torch.tensor(a[None], dtype=torch.double) for a in random_spatial_integrals(4, seed=5)]
    h.requires_grad_()
    direction = torch.arange(16, dtype=torch.double).reshape(1, 4, 4) / 16
    direction = (direction + direction.transpose(-1, -2)) / 2

    def objective(matrix):
        values, transition = solve_variational_ci(matrix, eri, dipole, 2, 3, 3, 0.0)
        return (values.square() + transition.square().sum(-1)).sum()

    analytic = (torch.autograd.grad(objective(h), h)[0] * direction).sum()
    delta = 1e-5
    numerical = (objective(h.detach() + delta*direction) - objective(h.detach() - delta*direction)) / (2*delta)
    torch.testing.assert_close(analytic, numerical, atol=1e-7, rtol=1e-7)
