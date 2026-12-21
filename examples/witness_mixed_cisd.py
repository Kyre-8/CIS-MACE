"""Check the mixed-size full-valence correction and its gradients using the real training data."""

import argparse

import torch

from cismace.cisd import IntegralCache
from cismace.training.data import TrainingData
from cismace.training.loss import LossWeights, PaperLoss
from cismace.training.trainer import build_model, forward_with_grad, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--large", action="store_true", help="Choose large valence dimensions instead of the first training molecules")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device(args.device)
    torch.manual_seed(cfg["training"]["seed"])
    d, l, t = cfg["data"], cfg["loss"], cfg["training"]
    data = TrainingData(d["singlets"], None, None, d["ground_state"], device, n_states=cfg["model"]["n_states"], triplets_enabled=False)
    scales = data.scales(cfg["model"]["n_states"], spectrum_only=True)
    data.cisd_integrals = IntegralCache(d["cisd_integrals"], data.names, device)
    data.cisd_eta_ev = t["cisd_eta_ev"]
    data.cisd_sort_roots = t["cisd_sort_roots"]
    data.cisd_weight = 1.0
    model = build_model(cfg, scales, data.s0_reference, device)
    idx = data.train_idx
    if args.large:
        sizes = torch.as_tensor(data.cisd_integrals.basis_sizes, device=device)
        idx = idx[sizes[idx].argsort(descending=True)]
    idx = idx[:args.batch]
    out, grads = forward_with_grad(model, data, idx, 0, True)
    assert torch.isfinite(out["singlet_energy"]).all()
    assert (out["singlet_energy"].diff(dim=-1) >= 0).all()
    torch.testing.assert_close(out["singlet_energy"], out["cis_energy"] + out["cisd_correction"])
    objective = PaperLoss(data, LossWeights(energy=l["energy"], oscillator_strength=l["oscillator_strength"]), scales, 0,
                          spectrum_only=True, spectrum_objective="energy_oscillator")
    loss, _ = objective.training_loss(out, grads, idx)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    assert torch.isfinite(loss + norm) and norm > 0
    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"CUDA peak allocated {torch.cuda.max_memory_allocated()/2**30:.3f} GiB", flush=True)
    print(f"WITNESS mixed CIS(D) {device} {tuple(out['singlet_energy'].shape)} batch loss={loss.item():.6g} grad={norm.item():.6g}", flush=True)


if __name__ == "__main__":
    main()
