"""Two-stage fine-tuning with early stopping, best/last checkpoints and exact resume.

Stage 1: backbone frozen, head trained with stage1_lr.
Stage 2: full network, AdamW with separate backbone/head LRs, linear warmup then cosine decay.
Model selection uses a validation metric only (default: macro AUPRC).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from src.evaluation.metrics import summary_metrics
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.engine import predict, train_one_epoch
from src.utils.config import save_config
from src.utils.device import gpu_memory_mb
from src.utils.run_logger import EpochLogger, get_logger


def _stage_of(epoch: int, stage1_epochs: int) -> int:
    return 1 if epoch < stage1_epochs else 2


def _make_optimizer(model, stage: int, t: dict):
    if stage == 1:
        model.freeze_backbone(True)
        params = [p for p in model.head.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=t["stage1_lr"], weight_decay=t["weight_decay"])
    model.freeze_backbone(False)
    return torch.optim.AdamW(model.param_groups(t["backbone_lr"], t["head_lr"], t["weight_decay"]))


def _make_scheduler(optimizer, stage: int, t: dict, steps_per_epoch: int):
    if stage == 1:
        return None
    stage2_epochs = t["epochs"] - t["stage1_epochs"]
    total = max(1, stage2_epochs * steps_per_epoch)
    warm = int(t.get("warmup_epochs", 1) * steps_per_epoch)

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def fit(model, train_loader, val_loader, loss_fn, cfg: dict, run_dir: str | Path, device,
        resume: bool = True, max_steps_per_epoch: int | None = None) -> dict:
    """Train until cfg.train.epochs or early stopping. Re-running with resume=True continues
    from run_dir/last.pt. Returns a summary dict."""
    t = cfg["train"]
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    log = get_logger(f"train:{run_dir.name}", run_dir / "train.log")
    history = EpochLogger(run_dir)
    save_config(cfg, run_dir / "config.yaml")
    selection = t.get("selection_metric", "val_macro_auprc")
    patience = t.get("early_stopping_patience", 5)
    model.to(device)
    use_amp = t.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    steps = len(train_loader) if max_steps_per_epoch is None else min(len(train_loader), max_steps_per_epoch)

    start_epoch, best, bad_epochs = 0, -float("inf"), 0
    stage = _stage_of(0, t["stage1_epochs"])
    optimizer = _make_optimizer(model, stage, t)
    scheduler = _make_scheduler(optimizer, stage, t, steps)

    last = ckpt_dir / "last.pt"
    if resume and last.exists():
        state = load_checkpoint(last, map_location=device)
        model.load_state_dict(state["model"])
        stage = state["stage"]
        optimizer = _make_optimizer(model, stage, t)
        optimizer.load_state_dict(state["optimizer"])
        scheduler = _make_scheduler(optimizer, stage, t, steps)
        if scheduler is not None and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch, best, bad_epochs = state["epoch"] + 1, state["best"], state["bad_epochs"]
        history.truncate(state["epoch"])
        log.info(f"Resumed from epoch {state['epoch']} (best {selection}={best:.4f})")

    stopped_early = False
    t_start = time.time()
    max_minutes = t.get("max_minutes")
    for epoch in range(start_epoch, t["epochs"]):
        new_stage = _stage_of(epoch, t["stage1_epochs"])
        if new_stage != stage:
            stage = new_stage
            optimizer = _make_optimizer(model, stage, t)
            scheduler = _make_scheduler(optimizer, stage, t, steps)
            log.info("Stage 2: unfroze backbone")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        loader = train_loader if max_steps_per_epoch is None else _limit(train_loader, max_steps_per_epoch)
        tr = train_one_epoch(model, loader, loss_fn, optimizer, device, scaler, scheduler,
                             grad_clip=t.get("grad_clip", 1.0), amp=use_amp)
        t0 = time.time()
        va = predict(model, val_loader, device, amp=use_amp, loss_fn=loss_fn)
        m = summary_metrics(va["labels"] >= 0.5, va["probs"], np.full(va["probs"].shape[1], 0.5))
        row = {
            "epoch": epoch, "stage": stage, **tr, "val_loss": va["loss"],
            "val_macro_auroc": m["macro_auroc"], "val_macro_auprc": m["macro_auprc"],
            "lr": optimizer.param_groups[0]["lr"], "val_time_s": time.time() - t0,
            "gpu_mem_mb": gpu_memory_mb(),
        }
        from sklearn.metrics import average_precision_score, roc_auc_score
        for c, name in enumerate(cfg["classes"]):
            y = (va["labels"][:, c] >= 0.5).astype(int)
            if 0 < y.sum() < len(y):
                row[f"val_auroc/{name}"] = float(roc_auc_score(y, va["probs"][:, c]))
                row[f"val_auprc/{name}"] = float(average_precision_score(y, va["probs"][:, c]))
        history.log(row)
        score = row[selection]
        improved = np.isfinite(score) and score > best
        if improved:
            best, bad_epochs = score, 0
            save_checkpoint(ckpt_dir / "best.pt", model=model.state_dict(), epoch=epoch, config=cfg,
                            metric=selection, value=score)
        else:
            bad_epochs += 1
        save_checkpoint(last, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict() if scheduler else None,
                        scaler=scaler.state_dict() if scaler else None, epoch=epoch, stage=stage,
                        best=best, bad_epochs=bad_epochs, config=cfg)
        log.info(f"epoch {epoch} stage {stage} train_loss {tr['train_loss']:.4f} val_loss {va['loss']:.4f} "
                 f"{selection} {score:.4f}{' *' if improved else ''}")
        if stage == 2 and bad_epochs >= patience:
            log.info(f"Early stopping: no improvement for {patience} epochs")
            stopped_early = True
            break
        if max_minutes and (time.time() - t_start) / 60 > max_minutes and epoch + 1 < t["epochs"]:
            log.info(f"Time budget of {max_minutes} min reached; stopping after epoch {epoch}")
            stopped_early = True
            break
    return {"best": best, "metric": selection, "epochs_run": len(history.rows),
            "stopped_early": stopped_early, "run_dir": str(run_dir)}


def _limit(loader, n):
    for i, batch in enumerate(loader):
        if i >= n:
            break
        yield batch
