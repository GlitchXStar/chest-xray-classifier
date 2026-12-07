import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.architectures import build_model
from src.models.losses import build_loss
from src.training.checkpoint import load_model_for_inference
from src.training.train import fit
from src.utils.seed import set_seed

CLASSES = ["Cardiomegaly", "Pleural effusion", "Lung opacity"]


class Indexed(TensorDataset):
    def __getitem__(self, i):
        x, y = super().__getitem__(i)
        return x, y, i


def synthetic_loaders(n=48, size=64):
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(n, 3, generator=g) < 0.4).float()
    x = torch.randn(n, 3, size, size, generator=g) * 0.3
    # Plant a learnable signal: each class brightens its own band
    for c in range(3):
        x[y[:, c] == 1, :, c * 20:(c + 1) * 20, :] += 1.5
    ds = Indexed(x, y)
    return DataLoader(ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0)), \
        DataLoader(ds, batch_size=16)


def cfg(epochs):
    return {"classes": CLASSES, "seed": 0, "model": {"name": "resnet50", "dropout": 0.0},
            "train": {"amp": True, "stage1_epochs": 1, "stage1_lr": 1e-2, "epochs": epochs,
                      "backbone_lr": 1e-3, "head_lr": 1e-2, "weight_decay": 0.0, "warmup_epochs": 0,
                      "grad_clip": 1.0, "early_stopping_patience": 10, "selection_metric": "val_macro_auprc"}}


def test_fit_learns_saves_and_resumes(tmp_path):
    set_seed(0)
    dev = torch.device("cpu")
    model = build_model("resnet50", 3, pretrained=False, dropout=0.0)
    tl, vl = synthetic_loaders()
    res = fit(model, tl, vl, build_loss("bce"), cfg(3), tmp_path / "run", dev)
    hist = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [h["stage"] for h in hist] == [1, 2, 2]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert (tmp_path / "run" / "checkpoints" / "best.pt").exists()
    assert res["epochs_run"] == 3

    # Resume: extend to 5 epochs; earlier rows kept, two new epochs added
    model2 = build_model("resnet50", 3, pretrained=False, dropout=0.0)
    res2 = fit(model2, tl, vl, build_loss("bce"), cfg(5), tmp_path / "run", dev, resume=True)
    hist2 = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [h["epoch"] for h in hist2] == [0, 1, 2, 3, 4]
    assert hist2[:3] == hist

    loaded, state = load_model_for_inference(tmp_path / "run" / "checkpoints" / "best.pt")
    with torch.no_grad():
        out = loaded(next(iter(vl))[0])
    assert out.shape == (16, 3) and torch.isfinite(out).all()
    assert state["value"] == res2["best"]
