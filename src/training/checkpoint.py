"""Checkpoint save/load with everything needed to resume training exactly."""
from __future__ import annotations

import os
from pathlib import Path

import torch

from src.utils.seed import get_rng_state, set_rng_state


def save_checkpoint(path: str | Path, **state) -> None:
    """Atomic save: write to a temp file, then replace, so an interrupted save can't corrupt the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state.setdefault("rng", get_rng_state())
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, map_location="cpu", restore_rng: bool = True) -> dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    if restore_rng and "rng" in state:
        set_rng_state(state["rng"])
    return state


def load_model_for_inference(path: str | Path, map_location="cpu"):
    """Rebuild the model from the config stored in a checkpoint and load its weights."""
    from src.models.architectures import build_model

    state = torch.load(path, map_location=map_location, weights_only=False)
    cfg = state["config"]
    model = build_model(cfg["model"]["name"], len(cfg["classes"]), pretrained=False,
                        dropout=cfg["model"].get("dropout", 0.2))
    model.load_state_dict(state["model"])
    model.eval()
    return model, state
