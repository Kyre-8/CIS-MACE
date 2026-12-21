"""Training loop of the paper: AdamW, linear warm-up, ReduceLROnPlateau on the validation score, EMA of the weights,
early stopping, and skipping of batches whose gradient norm jumps far above the recent median.

    cismace-train configs/cis-mace-paper.yaml --set training.seed=1 out=runs/cis-mace-s1
"""
import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ..model import CISMACE
from ..pretrained import save_model
from ..predict import oscillator_strength
from ..spectrum import gaussian_spectrum_squared_error
from ..cisd import IntegralCache, correct_cached_outputs
from .data import S0_ELEMENTS, TrainingData
from .loss import LossWeights, PaperLoss

DEFAULTS = {
    "data": {"singlets": None, "triplets": None, "triplet_gradients": None, "ground_state": None, "n_train": 45000, "limit": 0,
             "cisd_integrals": None, "ci_integrals": None},
    "model": {"n_states": 10, "window": [16, 16], "channels": 128, "n_layers": 2, "cutoff": 5.0, "n_rbf": 20, "norm_eps": 1.0,
              "eig_eps": 1.0e-3, "eig_broadening_ev": None, "eht_scale": 0.25, "cueq": True, "electronic_backend": "torch",
              "ci_rank": 0, "ci_active": [4, 4]},
    "loss": {**{k: getattr(LossWeights, k) for k in LossWeights.__dataclass_fields__}, "gradient_states": 3, "scale_states": 3,
             "excited_dipole_scale": 0.65, "spectrum_only": False, "spectrum_objective": "energy_dipole", "spectrum_sigma_ev": 0.10},
    "training": {"seed": 0, "batch_size": 100, "accumulate": 1, "eval_batch_size": 25, "lr": 2.0e-3, "weight_decay": 0.0, "warmup_steps": 1350,
                 "lr_factor": 0.5, "lr_patience": 10, "patience": 40, "min_lr": 1.0e-6, "max_epochs": 300, "max_hours": 400.0,
                 "ema": 0.999, "clip": 10.0, "skip_spike": 20.0, "fp32": True, "step_log": False, "test": True, "device": "cuda",
                 "triplets": True, "cisd_eta_ev": 0.10, "cisd_warmup_epochs": 0, "cisd_sort_roots": False},
    "out": "runs/cis-mace",
}


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        user = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in user.items():
            if isinstance(v, dict):
                unknown = set(v) - set(cfg[k])
                if unknown:
                    raise KeyError(f"unknown keys in {k}: {sorted(unknown)}")
                cfg[k].update(v)
            else:
                cfg[k] = v
    for item in overrides:
        key, value = item.split("=", 1)
        *head, last = key.split(".")
        node = cfg
        for h in head:
            node = node[h]
        if last not in node:
            raise KeyError(f"unknown key {key}")
        node[last] = yaml.safe_load(value)
    return cfg


def forward_with_grad(model, data, mol, n_grad, create_graph):
    """Outputs and the gradients (eV/Å) of the excitation energies of S1..S_G and T1..T_G and of the S0 energy."""
    g = data.graph(mol)
    if n_grad == 0:
        with torch.set_grad_enabled(create_graph):
            if model.ci_rank:
                return model(g, triplets=False, ci_integrals=data.ci_integrals.gather(mol)), {}
            cache = getattr(data, "cisd_integrals", None)
            weight = getattr(data, "cisd_weight", 1.0)
            if weight == 0:
                cache = None
            out = model(g, triplets=data.triplets_enabled, cis_reference=cache is not None)
            if cache is not None:
                out = correct_cached_outputs(out, cache, mol, data.cisd_eta_ev, weight=weight, sort_roots=data.cisd_sort_roots,
                                             electronic_backend=model.cis.electronic_backend)
            return out, {}
    g.r = g.r.detach().requires_grad_(True)
    out = model(g, triplets=data.triplets_enabled)
    grad = lambda e: torch.autograd.grad(e.sum(), g.r, create_graph=create_graph, retain_graph=True)[0]
    gS = torch.stack([grad(out["singlet_energy"][:, k]) for k in range(n_grad)], 1)
    g0 = grad(out["energy_s0_residual"])
    grads = dict(S=gS, S0=g0)
    if data.triplets_enabled:
        grads["T"] = torch.stack([grad(out["triplet_energy"][:, k]) for k in range(n_grad)], 1)
    return out, grads


def build_model(cfg, scales, s0_reference, device):
    m = dict(cfg["model"])
    cueq = m.pop("cueq")
    return CISMACE(**m, cueq=cueq, energy_shift=scales["energy_shift"], energy_scale=scales["energy_scale"],
                   dipole_scale=scales["dipole"], s0_reference=dict(zip(S0_ELEMENTS, map(float, s0_reference)))).to(device)


def train(cfg):
    T, L = cfg["training"], cfg["loss"]
    spectrum_only = L["spectrum_only"]
    if cfg["model"].get("electronic_backend", "torch") == "gradscf" and L["gradient_states"] != 0:
        raise ValueError("GradSCF bridge currently supports first-order parameter gradients only")
    if spectrum_only and (T["triplets"] or L["gradient_states"] != 0):
        raise ValueError("Spectrum-only training requires triplets=false and gradient_states=0")
    if not spectrum_only and not 1 <= L["gradient_states"] <= cfg["model"]["n_states"]:
        raise ValueError("Full training requires a positive gradient-state count within n_states")
    if not spectrum_only and L["spectrum_objective"] != "energy_dipole":
        raise ValueError("Spectral objectives require spectrum_only=true")
    out_dir = Path(cfg["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.manual_seed(T["seed"])
    torch.backends.cuda.matmul.allow_tf32 = not T["fp32"]
    device = torch.device(T["device"])
    D = cfg["data"]
    ci_rank = cfg["model"].get("ci_rank", 0)
    ci_integrals = D.get("ci_integrals")
    if ci_rank:
        if not ci_integrals or D["cisd_integrals"] or not spectrum_only or T["triplets"] or L["gradient_states"]:
            raise ValueError("Variational CI training requires its own AO integrals and a singlet optical objective")
    elif ci_integrals:
        raise ValueError("ci_integrals requires a variational CI rank")
    if D["cisd_integrals"] and (not spectrum_only or T["triplets"]):
        raise ValueError("CIS(D) training currently supports singlet spectrum objectives with no coordinate gradients")
    data = TrainingData(D["singlets"], D["triplets"], D["triplet_gradients"], D["ground_state"], device, n_states=cfg["model"]["n_states"],
                        n_train=D["n_train"], limit=D["limit"], cutoff=cfg["model"]["cutoff"], excited_dipole_scale=L["excited_dipole_scale"],
                        triplets_enabled=T["triplets"])
    if ci_rank:
        data.ci_integrals = IntegralCache(ci_integrals, data.names, device)
    if D["cisd_integrals"]:
        if not np.isfinite(T["cisd_eta_ev"]) or T["cisd_eta_ev"] < 0:
            raise ValueError("CIS(D) reciprocal regularization width must be nonnegative")
        data.cisd_integrals = IntegralCache(D["cisd_integrals"], data.names, device)
        data.cisd_eta_ev = T["cisd_eta_ev"]
        data.cisd_sort_roots = T["cisd_sort_roots"]
        data.cisd_weight = 1.0
        if T["cisd_warmup_epochs"] < 0:
            raise ValueError("CIS(D) warmup epochs must be nonnegative")
    if spectrum_only and L["spectrum_objective"] != "energy_dipole":
        if not torch.isfinite(data.F).all() or (data.F < 0).any() or (data.E <= 0).any():
            raise ValueError("Spectral objectives require finite nonnegative oscillator strengths and positive excitation energies")
    scales = data.scales(L["scale_states"], spectrum_only=spectrum_only, spectrum_sigma_ev=L["spectrum_sigma_ev"])
    weights = LossWeights(**{k: L[k] for k in LossWeights.__dataclass_fields__})
    loss_fn = PaperLoss(data, weights, scales, L["gradient_states"], spectrum_only=spectrum_only,
                        spectrum_objective=L["spectrum_objective"], spectrum_sigma_ev=L["spectrum_sigma_ev"])
    model = build_model(cfg, scales, data.s0_reference, device)
    ema = build_model(cfg, scales, data.s0_reference, device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=T["lr_factor"], patience=T["lr_patience"])
    train_idx, vi = data.train_idx, data.split["val"]
    cisd_warmup_batches = T["cisd_warmup_epochs"] * ((len(train_idx) + T["batch_size"] - 1) // T["batch_size"]) if D["cisd_integrals"] else 0
    (out_dir / "scales.json").write_text(json.dumps({**scales, "eig_eps_head_squared": model.cis.eps,
                                                    "eig_broadening_ev": model.cis.eps ** 0.5 * scales["energy_scale"]}, indent=1))
    print(f"{sum(p.numel() for p in model.parameters())} parameters, {len(train_idx)} training and {len(vi)} validation molecules; "
          f"energy shift {scales['energy_shift']:.4g} scale {scales['energy_scale']:.4g} eV; "
          f"eigensolver width {model.cis.eps ** 0.5 * scales['energy_scale']:.4g} eV; "
          f"{data.K} singlet states, triplets {T['triplets']}", flush=True)
    log = open(out_dir / "log.csv", "w", newline="")
    writer = csv.writer(log)
    validation_keys = ["state"] if spectrum_only else ["state", "pair", "grad"] + (["trip", "tgrad"] if T["triplets"] else []) + ["s0"]
    comparison_keys = ["energy_mae_ev", "oscillator_mae", "spectrum_nmse"] if spectrum_only else []
    if D["cisd_integrals"]:
        comparison_keys += ["cis_energy_mae_ev", "cisd_correction_mean_abs_ev"]
    writer.writerow(["epoch", "seconds", "lr", "train_loss", "val_score"] + ["val_" + key for key in validation_keys] + ["val_s1_mae_ev", "skipped"]
                    + ["val_" + key for key in comparison_keys])
    slog = None
    if T["step_log"]:
        slog_f = open(out_dir / "steps.csv", "w", newline="")
        slog = csv.writer(slog_f)
        slog.writerow(["epoch", "batch", "loss", "gnorm", "state", "pair", "ground"] + (["cisd_weight"] if D["cisd_integrals"] else []))
    best, bad, step, t0, g_hist, n_batch = float("inf"), 0, 0, time.time(), [], 0
    for epoch in range(1, T["max_epochs"] + 1):
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        total, used, skipped = torch.zeros((), device=device), 0, 0
        for k in range(0, len(perm), T["batch_size"]):
            mol = perm[k:k + T["batch_size"]]
            if cisd_warmup_batches:
                data.cisd_weight = min(1.0, n_batch / cisd_warmup_batches)
            opt.zero_grad(set_to_none=True)
            loss, parts = torch.zeros((), device=device), {}
            for piece in (mol.chunk(T["accumulate"]) if T["accumulate"] > 1 else (mol,)):   # gradient accumulation for smaller GPUs
                w_piece = len(piece) / len(mol)
                out, grads = forward_with_grad(model, data, piece, L["gradient_states"], True)
                lp, pp = loss_fn.training_loss(out, grads, piece)
                (lp * w_piece).backward() if T["accumulate"] > 1 else lp.backward()
                loss = loss + lp.detach() * w_piece
                for key, v in pp.items():
                    parts[key] = parts.get(key, 0.0) + v * w_piece
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"])
            n_batch += 1
            if slog is not None:
                slog.writerow([epoch, n_batch] + [f"{float(x):.6g}" for x in (loss, gnorm, parts["state"], parts["pair"], parts["ground"])]
                              + ([data.cisd_weight] if D["cisd_integrals"] else []))
            if T["skip_spike"]:
                gn = float(gnorm)
                spike = len(g_hist) >= 50 and gn > T["skip_spike"] * float(np.median(g_hist))
                g_hist = (g_hist + [gn])[-200:]
                if spike:
                    skipped += 1
                    continue
            if not torch.isfinite(loss + gnorm):
                skipped += 1
                continue
            if T["warmup_steps"] and step <= T["warmup_steps"]:
                for g_ in opt.param_groups:
                    g_["lr"] = T["lr"] * min(1.0, (step + 1) / T["warmup_steps"])
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(p, 1 - T["ema"])
            total += loss * len(mol)
            used += len(mol)
            step += 1
        if D["cisd_integrals"]:
            data.cisd_weight = 1.0  # A fixed, full-correction validation objective at every epoch.
        v = validate(ema, data, loss_fn, vi, T["eval_batch_size"], L)
        score = v["state"] if spectrum_only else v["state"] + weights.gradient * v["grad"] + v["s0"]
        if T["triplets"]:
            score += weights.triplet_gradient * v["tgrad"] + v["trip"]
        sched.step(score)
        lr = opt.param_groups[0]["lr"]
        writer.writerow([epoch, round(time.time() - t0, 1), lr, float(total) / max(used, 1), score] + [v[key] for key in validation_keys]
                        + [v["s1_mae"], skipped] + [v[key] for key in comparison_keys])
        log.flush()
        if slog is not None:
            slog_f.flush()
        details = " ".join(f"{key} {v[key]:.5f}" for key in validation_keys)
        print(f"epoch {epoch:4d}  {time.time() - t0:7.0f} s  lr {lr:.1e}  train {float(total) / max(used, 1):.5f}  val score {score:.5f} "
              f"({details})  "
              f"S1 MAE {v['s1_mae']:.4f} eV  skipped {skipped}", flush=True)
        if score < best * (1 - 1e-4):
            best, bad = score, 0
            torch.save(ema.state_dict(), out_dir / "best_state.pt")
        else:
            bad += 1
        if bad >= T["patience"] or lr < T["min_lr"] or time.time() - t0 > T["max_hours"] * 3600:
            break
    log.close()
    ema.load_state_dict(torch.load(out_dir / "best_state.pt", map_location=device, weights_only=True))
    save_model(ema.eval(), out_dir / "model.pt", metadata=dict(epochs=epoch, best_validation_score=best, hours=(time.time() - t0) / 3600,
                                                              seed=T["seed"], training_molecules=len(train_idx), triplets=T["triplets"],
                                                              optimizer_steps=step, spectrum_only=spectrum_only, spectrum_objective=L["spectrum_objective"],
                                                              spectrum_sigma_ev=L["spectrum_sigma_ev"], cisd=bool(D["cisd_integrals"]),
                                                              ci_rank=ci_rank, ci_active=tuple(cfg["model"].get("ci_active", (4, 4))) if ci_rank else None,
                                                              cisd_eta_ev=T["cisd_eta_ev"] if D["cisd_integrals"] else None,
                                                              cisd_warmup_epochs=T["cisd_warmup_epochs"] if D["cisd_integrals"] else 0,
                                                              cisd_sort_roots=T["cisd_sort_roots"] if D["cisd_integrals"] else False))
    if T["test"]:
        metrics = evaluate(ema, data, data.split["test"], T["eval_batch_size"], L["gradient_states"],
                           spectrum_scale=scales.get("spectrum_l2"), spectrum_sigma_ev=L["spectrum_sigma_ev"])
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
        print("test MAE: " + ", ".join(f"{k} {v:.4g}" for k, v in metrics.items() if k.endswith("mae")), flush=True)
    return out_dir / "model.pt"


def validate(ema, data, loss_fn, vi, eval_batch, L):
    acc = {} if loss_fn.spectrum_only else dict(grad=0.0, s0=0.0)
    if data.triplets_enabled:
        acc.update(trip=0.0, tgrad=0.0)
    outs = []
    for k in range(0, len(vi), eval_batch):
        part = vi[k:k + eval_batch]
        out, grads = forward_with_grad(ema, data, part, L["gradient_states"], False)
        out = {key: v.detach() for key, v in out.items()}
        grads = {key: v.detach() for key, v in grads.items()}
        with torch.no_grad():
            p = loss_fn.validation_parts(out, grads, part)
        for key in acc:
            acc[key] += p[key] * len(part) / len(vi)
        outs.append(out)
    val = {key: torch.cat([o[key] for o in outs]) for key in outs[0]}
    with torch.no_grad():
        state, pair, _ = loss_fn.validation_state(val, vi)
    acc.update(state=float(state), pair=float(pair), s1_mae=float((val["singlet_energy"][:, 0] - data.E[vi, 0]).abs().mean()))
    if loss_fn.spectrum_only:
        predicted_energy = val["singlet_energy"]
        predicted_f = oscillator_strength(predicted_energy, val["transition_dipole"])
        error = gaussian_spectrum_squared_error(predicted_energy, predicted_f, data.E[vi], data.F[vi], loss_fn.spectrum_sigma_ev)
        acc.update(energy_mae_ev=float((predicted_energy - data.E[vi]).abs().mean()),
                   oscillator_mae=float((predicted_f - data.F[vi]).abs().mean()), spectrum_nmse=float(error.mean() / loss_fn.c["spectrum_l2"]))
        if "cisd_correction" in val:
            acc.update(cis_energy_mae_ev=float((val["cis_energy"] - data.E[vi]).abs().mean()),
                       cisd_correction_mean_abs_ev=float(val["cisd_correction"].abs().mean()))
    return acc


def evaluate(model, data, idx, eval_batch, n_grad=3, spectrum_scale=None, spectrum_sigma_ev=0.10):
    """Mean absolute errors on a split: energies (eV), excitation-energy and S0 gradients (eV/Å, S1–S3, T1–T3), S0 energy (eV)."""
    K = data.K
    res = {k: [] for k in ("S", "F")}
    if spectrum_scale is not None:
        res["spectrum"] = []
    if n_grad:
        res.update(e0=[], gS=[], g0=[])
    if data.triplets_enabled:
        res.update(T=[], gT=[])
    for k in range(0, len(idx), eval_batch):
        part = idx[k:k + eval_batch]
        out, grads = forward_with_grad(model, data, part, n_grad, False)
        ai = data.atom_index(part)
        res["S"].append((out["singlet_energy"].detach() - data.E[part]).abs())
        predicted_f = oscillator_strength(out["singlet_energy"].detach(), out["transition_dipole"].detach())
        reference_f = data.F[part]
        res["F"].append((predicted_f - reference_f).abs())
        if spectrum_scale is not None:
            res["spectrum"].append(gaussian_spectrum_squared_error(out["singlet_energy"].detach(), predicted_f, data.E[part], reference_f, spectrum_sigma_ev))
        if n_grad:
            res["e0"].append(torch.where(data.E0_ok[part] > 0, (out["energy_s0_residual"].detach() - data.E0[part]).abs(), torch.nan))
            res["gS"].append((grads["S"] - data.grad[ai][:, :n_grad]).abs().mean((1, 2)))
        if data.triplets_enabled:
            ok = (data.T[part] > 0).float()
            res["T"].append(torch.where(ok > 0, (out["triplet_energy"].detach() - data.T[part]).abs(), torch.nan))
            tg = torch.where(data.gradT_ok[ai][:, None, None] > 0, (grads["T"] - data.gradT[ai][:, :n_grad]).abs(), torch.nan)
            res["gT"].append(tg.mean((1, 2)))
        if n_grad:
            res["g0"].append(torch.where(data.G0_ok[ai][:, None] > 0, (grads["S0"] - data.G0[ai]).abs(), torch.nan).mean(1))
    cat = {k: torch.cat(v) for k, v in res.items()}
    m = {f"S{n + 1}_energy_mae": float(cat["S"][:, n].mean()) for n in range(K)}
    m.update({f"S{n + 1}_oscillator_strength_mae": float(cat["F"][:, n].mean()) for n in range(K)})
    m.update(singlet_energy_mae=float(cat["S"].mean()), oscillator_strength_mae=float(cat["F"].mean()), molecules=len(idx))
    if spectrum_scale is not None:
        m["spectrum_nmse"] = float(cat["spectrum"].mean() / spectrum_scale)
    if data.triplets_enabled:
        m.update({f"T{n + 1}_energy_mae": float(cat["T"][:, n].nanmean()) for n in range(K)})
        m[f"T1_T{n_grad}_gradient_mae"] = float(cat["gT"].nanmean())
    if n_grad:
        m.update(S0_energy_mae=float(cat["e0"].nanmean()), S0_gradient_mae=float(cat["g0"].nanmean()))
        m[f"S1_S{n_grad}_gradient_mae"] = float(cat["gS"].mean())
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cismace-train", description="Train CIS-MACE (settings of the paper by default).")
    ap.add_argument("config", nargs="?", help="YAML file (keys as in configs/cis-mace-paper.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides, e.g. training.seed=1 out=runs/s1")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    required = ["singlets", "ground_state"] + (["triplets", "triplet_gradients"] if cfg["training"]["triplets"] else [])
    missing = [k for k in required if not cfg["data"][k]]
    if missing:
        raise SystemExit(f"data files not given: {', '.join('data.' + k for k in missing)}")
    train(cfg)


if __name__ == "__main__":
    main()
