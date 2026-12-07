"""Dataset reading preprocessed grayscale PNGs listed in a manifest CSV.

Manifest columns (written in Phase 5): image_id, path (relative to image_root), one 0/1
(or soft 0..1) column per class, and optional metadata such as sex and age.
Images are read from disk per item; nothing is cached in RAM.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import build_transform, letterbox, to_tensor01


def read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return img


class CXRDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame | str | Path, image_root: str | Path, classes: list[str],
                 image_size: int = 512, train: bool = False, aug_cfg: dict | None = None,
                 mean=None, std=None):
        self.df = pd.read_csv(manifest) if not isinstance(manifest, pd.DataFrame) else manifest.reset_index(drop=True)
        missing = [c for c in ["image_id", "path", *classes] if c not in self.df.columns]
        if missing:
            raise ValueError(f"Manifest is missing columns: {missing}")
        self.root = Path(image_root)
        self.classes = list(classes)
        self.size = image_size
        kw = {}
        if mean is not None:
            kw = {"mean": mean, "std": std}
        self.transform = build_transform(train, aug_cfg, **kw)
        self.labels = self.df[self.classes].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        gray, meta = letterbox(read_gray(self.root / row["path"]), self.size)
        x = self.transform(to_tensor01(gray))
        y = torch.from_numpy(self.labels[i].copy())
        return x, y, i
