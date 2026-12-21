"""Cross-framework electronic values and first-order parameter gradients."""
import pytest
import torch

pytest.importorskip("jax")
pytest.importorskip("gradscf")

from cismace.cisd import singlet_doubles, transform_eri
from cismace.gradscf_backend import doubles, eigh
from cismace.linalg import BroadenedEigh


@pytest.mark.parametrize("eps", [1e-3, 0.0])
def test_eigenpairs_and_vjp(eps):
    torch.manual_seed(123)
    matrix = torch.randn((2, 5, 5), dtype=torch.double)
    matrix = ((matrix + matrix.transpose(-1, -2)) / 2).requires_grad_()
    valid = torch.tensor([[True] * 5, [True] * 4 + [False]])
    # The second molecule's physical block is independent of its padding.
    matrix = matrix * (valid[:, :, None] & valid[:, None, :]) + torch.diag_embed((~valid).double() * 100)
    values, vectors = eigh(matrix, valid, eps, nroots=3)
    ref_values, ref_vectors = BroadenedEigh.apply(matrix, eps)
    weights, vector_weights = torch.randn_like(values), torch.randn_like(vectors)
    phases = (vectors * ref_vectors[:, :, :3]).sum(1, keepdim=True).sign().detach()
    actual = torch.autograd.grad((values * weights).sum() + (vectors * vector_weights * phases).sum(), matrix)[0]
    reference = torch.autograd.grad((ref_values[:, :3] * weights).sum() + (ref_vectors[:, :, :3] * vector_weights).sum(), matrix)[0]
    mask = valid[:, :, None] & valid[:, None, :]
    torch.testing.assert_close(values, ref_values[:, :3])
    torch.testing.assert_close(actual[mask], reference[mask], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("eta", [0.004, 0.0])
def test_doubles_forward_and_vjp(eta):
    torch.manual_seed(123)
    nocc, nvirt = 2, 3
    n = nocc + nvirt
    coefficients = torch.linalg.qr(torch.randn((1, n, n), dtype=torch.double)).Q.requires_grad_()
    orbital = torch.tensor([[-.8, -.3, .2, .5, .8]], dtype=torch.double, requires_grad=True)
    energy = torch.tensor([[.25, .45]], dtype=torch.double, requires_grad=True)
    amplitude = torch.randn((1, 2, nocc, nvirt), dtype=torch.double)
    amplitude = (amplitude / amplitude.norm(dim=(2, 3), keepdim=True)).requires_grad_()
    pairs = n * (n + 1) // 2
    packed = torch.randn((1, pairs * (pairs + 1) // 2), dtype=torch.double) * .03
    molecular_eri = transform_eri(packed, coefficients)
    direct, indirect = singlet_doubles(orbital[:, :nocc], orbital[:, nocc:],
                                      molecular_eri[:, :nocc, nocc:, :nocc, nocc:],
                                      molecular_eri[:, :nocc, :nocc, :nocc, nocc:],
                                      molecular_eri[:, :nocc, nocc:, nocc:, nocc:],
                                      energy, amplitude.permute(0, 2, 3, 1), eta)
    prediction = doubles(coefficients, orbital, energy, amplitude, packed, nocc, eta)
    torch.testing.assert_close(prediction, direct + indirect, atol=1e-10, rtol=1e-8)
    inputs = coefficients, orbital, energy, amplitude
    actual_gradients = torch.autograd.grad(prediction.sum(), inputs)
    expected_gradients = torch.autograd.grad((direct + indirect).sum(), inputs)
    for actual, expected in zip(actual_gradients, expected_gradients):
        assert torch.isfinite(actual).all()
        if eta != 0:
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-7)


def test_gradscf_training_step_reaches_mace(tmp_path):
    pytest.importorskip("pyscf")
    pytest.importorskip("mace")
    import numpy as np
    from ase import Atoms
    from types import SimpleNamespace
    from cismace.cisd import IntegralCache, physical_integrals
    from cismace.graph import graph_from_molecules
    from cismace.model import CISMACE
    from cismace.predict import oscillator_strength
    from cismace.training.trainer import forward_with_grad

    atoms = Atoms("OH2", positions=[[0, 0, 0], [.94, 0, 0], [-.25, .93, .12]])
    packed, lowdin = physical_integrals(atoms)
    np.save(tmp_path / "index.npy", np.array([0]))
    np.save(tmp_path / "eri_s8.npy", packed[None])
    np.save(tmp_path / "lowdin.npy", lowdin[None])
    cache = IntegralCache(tmp_path, np.array([0]), "cpu")
    torch.manual_seed(42)
    model = CISMACE(n_states=2, channels=8, n_layers=2, window=(4, 4), electronic_backend="gradscf")
    reference = CISMACE(n_states=2, channels=8, n_layers=2, window=(4, 4))
    reference.load_state_dict(model.state_dict())
    data = SimpleNamespace(graph=lambda _: graph_from_molecules([atoms], 5.0), triplets_enabled=False,
                           cisd_integrals=cache, cisd_weight=1.0, cisd_eta_ev=.10, cisd_sort_roots=True)
    mol = torch.tensor([0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    saved = [p.detach().clone() for p in model.encoder.parameters()]

    def compute(candidate):
        out, _ = forward_with_grad(candidate, data, mol, 0, True)
        energy = out["singlet_energy"]
        strength = oscillator_strength(energy, out["transition_dipole"])
        loss = ((energy - torch.tensor([[3., 5.]])).square() + (strength - .1).square()).mean()
        return energy, strength, loss

    energy, strength, loss = compute(model)
    ref_energy, ref_strength, _ = compute(reference)
    torch.testing.assert_close(energy, ref_energy, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(strength, ref_strength, atol=2e-3, rtol=2e-3)
    loss.backward()
    gradients = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.square().sum() for g in gradients) > 0
    optimizer.step()
    assert any(not torch.equal(old, new) for old, new in zip(saved, model.encoder.parameters()))
