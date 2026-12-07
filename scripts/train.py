"""Train a model from a config.

    python scripts/train.py --config configs/nih_demo.yaml
    python scripts/train.py --config configs/nih_demo.yaml --set model.name=resnet50
    python scripts/train.py --config configs/nih_demo.yaml --max-steps 20   # quick sanity check

Re-running the same command with the same --run-name resumes from the last checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data.dataset import CXRDataset  # noqa: E402
from src.models.architectures import build_model, count_parameters  # noqa: E402
from src.models.losses import build_loss, positive_weights  # noqa: E402
from src.training.train import fit  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.device import get_device  # noqa: E402
from src.utils.seed import seed_worker, set_seed  # noqa: E402


def image_root(cfg) -> Path:
    if cfg["data"].get("image_root"):
        return Path(cfg["data"]["image_root"])
    stats = json.loads((ROOT / cfg["data"]["splits_dir"] / "stats.json").read_text())
    return Path(stats["image_dir"])


def make_loaders(cfg, model):
    d, t = cfg["data"], cfg["train"]
    root, splits = image_root(cfg), ROOT / d["splits_dir"]
    kw = dict(classes=cfg["classes"], image_size=d["image_size"], mean=model.mean, std=model.std)
    tr = CXRDataset(splits / "train.csv", root, train=True, aug_cfg=d.get("augment"), **kw)
    va = CXRDataset(splits / "val.csv", root, train=False, **kw)
    lw = dict(num_workers=d.get("num_workers", 4), pin_memory=torch.cuda.is_available(),
              persistent_workers=d.get("num_workers", 4) > 0, worker_init_fn=seed_worker)
    g = torch.Generator().manual_seed(cfg["seed"])
    return (DataLoader(tr, batch_size=t["batch_size"], shuffle=True, drop_last=True, generator=g, **lw),
            DataLoader(va, batch_size=t["batch_size"] * 2, shuffle=False, **lw), tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.epochs=3")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="limit steps per epoch (sanity check)")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, overrides=args.set)
    set_seed(cfg["seed"])
    device = get_device()
    run_name = args.run_name or f"{Path(args.config).stem}_{cfg['model']['name']}"
    run_dir = ROOT / cfg["output"]["experiments_dir"] / run_name
    print(f"Device: {device} | run dir: {run_dir}")

    model = build_model(cfg["model"]["name"], len(cfg["classes"]), cfg["model"].get("pretrained", True),
                        cfg["model"].get("dropout", 0.2))
    cfg["model"]["weights"] = model.weights_tag
    train_loader, val_loader, train_ds = make_loaders(cfg, model)
    print(f"Model {model.weights_tag}: {count_parameters(model) / 1e6:.1f}M params | "
          f"train {len(train_ds)} images, val {len(val_loader.dataset)} images")
    pw = positive_weights(train_ds.labels).to(device)
    loss_fn = build_loss(cfg["loss"]["name"], pos_weight=pw, **cfg["loss"].get("kwargs", {}))
    t0 = time.time()
    res = fit(model, train_loader, val_loader, loss_fn, cfg, run_dir, device,
              resume=not args.no_resume, max_steps_per_epoch=args.max_steps)
    res["minutes"] = round((time.time() - t0) / 60, 1)
    (run_dir / "train_summary.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
