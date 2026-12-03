"""Self-supervised training: hide observed months/values, reconstruct them from z.

Labels are never read here.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src.data import fit_normalizer, normalize
from src.model import build


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_training_mask(mask: torch.Tensor, month_drop_max: int, element_mask_frac: float,
                        generator: torch.Generator) -> torch.Tensor:
    """Return the mask the ENCODER sees: the observed mask with 0..month_drop_max whole
    months and element_mask_frac of the remaining values switched off. The loss covers
    every originally observed value, so hidden ones must be reconstructed."""
    n, t, c = mask.shape
    g = dict(generator=generator, device=generator.device)
    n_drop = torch.randint(0, month_drop_max + 1, (n, 1), **g)
    month_rank = torch.rand(n, t, **g).argsort(dim=1).argsort(dim=1)  # random rank 0..t-1
    month_off = (month_rank < n_drop).unsqueeze(-1)                    # (n, t, 1)
    elem_off = torch.rand(n, t, c, **g) < element_mask_frac
    return mask & ~month_off & ~elem_off


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over entries where mask is True (never over NaN gaps)."""
    m = mask.float()
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp(min=1)


def _val_masks(M_val: torch.Tensor, mcfg: dict, seed: int) -> torch.Tensor:
    g = torch.Generator(device=M_val.device).manual_seed(seed)
    return apply_training_mask(M_val, mcfg["month_drop_max"], mcfg["element_mask_frac"], g)


def fit(cfg: dict, X_train: np.ndarray, M_train: np.ndarray,
        X_val: np.ndarray, M_val: np.ndarray, run_dir: str) -> str:
    """Train encoder + decoder with AdamW and early stopping on val masked MSE.

    The val mask is drawn once with a fixed seed so losses are comparable across epochs.
    Writes best.pt (weights, normalizer, config) and history.csv to run_dir; returns the
    checkpoint path. Losses are in standardized units (1.0 = predicting the channel mean).
    """
    tc, mcfg = cfg["train"], cfg["train"]["masking"]
    torch.manual_seed(tc["seed"])
    device = pick_device(tc["device"])
    os.makedirs(run_dir, exist_ok=True)

    mean, std = fit_normalizer(X_train, M_train)
    to_t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    Xtr, Mtr = to_t(normalize(X_train, M_train, mean, std), torch.float32), to_t(M_train, torch.bool)
    Xva, Mva = to_t(normalize(X_val, M_val, mean, std), torch.float32), to_t(M_val, torch.bool)
    Mva_enc = _val_masks(Mva, mcfg, tc["seed"] + 1)

    n_months, n_channels = X_train.shape[1:]
    enc, dec = build(cfg, n_channels, n_months)
    enc.to(device), dec.to(device)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    gen = torch.Generator(device=device).manual_seed(tc["seed"])
    print(f"device={device}  train={len(Xtr)}  val={len(Xva)}  "
          f"params={sum(p.numel() for p in params):,}")

    ckpt_path = os.path.join(run_dir, "best.pt")
    best, best_epoch, history = float("inf"), -1, []
    for epoch in range(tc["epochs"]):
        t0 = time.time()
        enc.train(), dec.train()
        order = torch.randperm(len(Xtr), generator=gen, device=device)
        tot, n = 0.0, 0
        for i in range(0, len(order), tc["batch_size"]):
            idx = order[i:i + tc["batch_size"]]
            x, m = Xtr[idx], Mtr[idx]
            m_enc = apply_training_mask(m, mcfg["month_drop_max"], mcfg["element_mask_frac"], gen)
            loss = masked_mse(dec(enc(x, m_enc)), x, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(idx), n + len(idx)

        enc.eval(), dec.eval()
        with torch.no_grad():
            pred = torch.cat([dec(enc(Xva[i:i + 8192], Mva_enc[i:i + 8192]))
                              for i in range(0, len(Xva), 8192)])
            val = masked_mse(pred, Xva, Mva).item()
            val_hidden = masked_mse(pred, Xva, Mva & ~Mva_enc).item()
        history.append(dict(epoch=epoch, train_loss=tot / n, val_loss=val,
                            val_loss_hidden=val_hidden, seconds=time.time() - t0))
        if val < best:
            best, best_epoch = val, epoch
            torch.save(dict(encoder=enc.state_dict(), decoder=dec.state_dict(),
                            mean=mean, std=std, cfg=cfg, n_months=n_months,
                            n_channels=n_channels, epoch=epoch, val_loss=val,
                            val_loss_hidden=val_hidden), ckpt_path)
        if epoch % 10 == 0 or epoch - best_epoch >= tc["patience"]:
            print(f"epoch {epoch:3d}  train {tot / n:.4f}  val {val:.4f}  "
                  f"val(hidden) {val_hidden:.4f}  best {best:.4f}@{best_epoch}")
        if epoch - best_epoch >= tc["patience"]:
            break

    pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(dict(best_epoch=best_epoch, **{k: history[best_epoch][k] for k in
                  ("train_loss", "val_loss", "val_loss_hidden")}, epochs_run=len(history)), fh, indent=2)
    return ckpt_path
