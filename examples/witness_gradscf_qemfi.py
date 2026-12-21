"""Validate the GradSCF-to-MACE gradient bridge on the real QeMFi batch."""
import argparse
import time

import jax
import torch

from cismace.cisd import IntegralCache
from cismace.training.data import TrainingData
from cismace.training.loss import LossWeights, PaperLoss
from cismace.training.trainer import build_model, forward_with_grad, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    d, l, t = config["data"], config["loss"], config["training"]
    torch.manual_seed(t["seed"])
    if device.type == "cuda":
        assert torch.cuda.is_available() and jax.default_backend() == "gpu"
    print(f"WITNESS devices torch={device} jax={jax.devices()}", flush=True)
    data = TrainingData(d["singlets"], None, None, d["ground_state"], device,
                        n_states=config["model"]["n_states"], n_train=d["n_train"], triplets_enabled=False)
    data.cisd_integrals = IntegralCache(d["cisd_integrals"], data.names, device)
    data.cisd_eta_ev = t["cisd_eta_ev"]
    data.cisd_sort_roots = t["cisd_sort_roots"]
    data.cisd_weight = 1.0
    scales = data.scales(l["scale_states"], spectrum_only=True, spectrum_sigma_ev=l["spectrum_sigma_ev"])
    model = build_model(config, scales, data.s0_reference, device)
    objective = PaperLoss(data, LossWeights(energy=l["energy"], oscillator_strength=l["oscillator_strength"]),
                          scales, 0, spectrum_only=True, spectrum_objective=l["spectrum_objective"],
                          spectrum_sigma_ev=l["spectrum_sigma_ev"])
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"])
    mol = data.train_idx[:t["batch_size"]]
    for iteration in range(2):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        out, grads = forward_with_grad(model, data, mol, 0, True)
        torch.testing.assert_close(out["singlet_energy"], out["cis_energy"] + out["cisd_correction"])
        assert torch.isfinite(out["singlet_energy"]).all() and out["cisd_correction"].abs().max() > 0
        loss, _ = objective.training_loss(out, grads, mol)
        loss.backward()
        encoder_gradients = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        encoder_norm = torch.sqrt(sum(g.square().sum() for g in encoder_gradients))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip"])
        assert torch.isfinite(loss + norm + encoder_norm) and encoder_norm > 0
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        print(f"WITNESS GradSCF CIS(D) {device} {tuple(out['singlet_energy'].shape)} step={iteration + 1} "
              f"loss={loss.item():.6g} grad={norm.item():.6g} mace_grad={encoder_norm.item():.6g} "
              f"seconds={time.monotonic() - start:.3f}", flush=True)


if __name__ == "__main__":
    main()
