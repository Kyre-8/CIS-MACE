"""Seeded real-data check of the variational CI-MACE optical training path."""
import argparse
import sys
import time

import torch

from cismace.cisd import IntegralCache
from cismace.training.data import TrainingData
from cismace.training.loss import LossWeights, PaperLoss
from cismace.training.trainer import build_model, forward_with_grad, load_config
from cismace.variational_ci import _dense_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    cfg = load_config(args.config)
    t, l, d = cfg['training'], cfg['loss'], cfg['data']
    dev = torch.device(args.device)
    torch.manual_seed(t['seed'])
    torch.backends.cuda.matmul.allow_tf32 = not t['fp32']
    data = TrainingData(d['singlets'], None, None, d['ground_state'], dev, n_states=cfg['model']['n_states'],
                        n_train=d['n_train'], triplets_enabled=False)
    data.ci_integrals = IntegralCache(d['ci_integrals'], data.names, dev)
    scales = data.scales(l['scale_states'], spectrum_only=True, spectrum_sigma_ev=l['spectrum_sigma_ev'])
    model = build_model(cfg, scales, data.s0_reference, dev)
    # These paths reuse the exact original MACE parameter initialization.
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    standard = load_config(args.config)
    standard['model']['ci_rank'] = 0
    torch.manual_seed(t['seed'])
    reference = build_model(standard, scales, data.s0_reference, dev)
    assert all(torch.equal(v, reference.state_dict()[k]) for k, v in initial.items())
    del reference, initial
    nocc, nvirt = model.ci_active
    plan = _dense_plan(nocc, nvirt, model.ci_rank)
    print(f'WITNESS rank={model.ci_rank} active={nocc}+{nvirt} M_s=0 determinants={len(plan[0])} '
          f'singlet CSFs={plan[-1]} identical seed={t["seed"]}', flush=True)
    objective = PaperLoss(data, LossWeights(energy=l['energy'], oscillator_strength=l['oscillator_strength']), scales, 0,
                          spectrum_only=True, spectrum_objective=l['spectrum_objective'])
    opt = torch.optim.AdamW(model.parameters(), lr=t['lr'], weight_decay=t['weight_decay'])
    mol = data.train_idx[:t['batch_size']]
    for step in range(2):
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        out, grads = forward_with_grad(model, data, mol, 0, True)
        assert out['singlet_energy'].shape == (len(mol), model.n_states)
        assert (out['singlet_energy'].diff(dim=1) >= 0).all()
        loss, _ = objective.training_loss(out, grads, mol)
        loss.backward()
        encoder = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        encoder_norm = torch.sqrt(sum(p.square().sum() for p in encoder))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t['clip'])
        assert torch.isfinite(loss + norm + encoder_norm) and encoder_norm > 0
        opt.step()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        assert 'gradscf' not in sys.modules and 'jax' not in sys.modules
        print(f'WITNESS variational CI rank={model.ci_rank} {dev} {tuple(out["singlet_energy"].shape)} '
              f'step={step+1} loss={loss.item():.6g} grad={norm.item():.6g} mace_grad={encoder_norm.item():.6g} '
              f'seconds={time.monotonic()-start:.3f}', flush=True)
    if dev.type == 'cuda':
        print(f'WITNESS peak allocated {torch.cuda.max_memory_allocated()/2**30:.3f} GiB', flush=True)


if __name__ == '__main__':
    main()
