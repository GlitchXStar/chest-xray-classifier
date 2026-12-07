"""One-epoch training and inference loops (AMP on CUDA, plain fp32 on CPU)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler=None, scheduler=None,
                    grad_clip: float | None = 1.0, amp: bool = True, log_every: int = 0, logger=None) -> dict:
    model.train()
    use_amp = amp and device.type == "cuda"
    total, n, t0 = 0.0, 0, time.time()
    for step, (x, y, _) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
        if log_every and logger and step % log_every == 0:
            logger.info(f"  step {step}/{len(loader)} loss {total / n:.4f}")
    return {"train_loss": total / max(n, 1), "train_time_s": time.time() - t0}


@torch.no_grad()
def predict(model, loader, device, amp: bool = True, loss_fn=None) -> dict:
    """Returns logits, probs, labels (numpy) and the mean loss if loss_fn is given."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    logits_all, labels_all, idx_all, total = [], [], [], 0.0
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x).float()
        if loss_fn is not None:
            total += loss_fn(logits, y.to(device)).item() * x.size(0)
        logits_all.append(logits.cpu())
        labels_all.append(y)
        idx_all.append(torch.as_tensor(idx))
    logits = torch.cat(logits_all).numpy()
    out = {
        "logits": logits,
        "probs": 1 / (1 + np.exp(-logits)),
        "labels": torch.cat(labels_all).numpy(),
        "index": torch.cat(idx_all).numpy(),
    }
    if loss_fn is not None:
        out["loss"] = total / max(len(logits), 1)
    return out
