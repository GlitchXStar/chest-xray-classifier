import multiprocessing as mp
import pickle

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CXRDataset

CLASSES = ["Cardiomegaly", "Effusion", "Pneumothorax"]


def test_dataset_is_picklable_and_works_with_spawn_workers(tmp_path):
    rows = []
    for i in range(8):
        cv2.imwrite(str(tmp_path / f"{i}.png"), (np.random.rand(64, 64) * 255).astype(np.uint8))
        rows.append({"image_id": str(i), "path": f"{i}.png", **{c: i % 2 for c in CLASSES}})
    ds = CXRDataset(pd.DataFrame(rows), tmp_path, CLASSES, image_size=64, train=True)
    pickle.dumps(ds)  # what Windows does when starting each worker
    dl = DataLoader(ds, batch_size=4, num_workers=2, multiprocessing_context=mp.get_context("spawn"))
    x, y, _ = next(iter(dl))
    assert x.shape == (4, 3, 64, 64) and torch.isfinite(x).all()
