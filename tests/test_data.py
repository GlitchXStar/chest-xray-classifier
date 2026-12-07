import cv2
import numpy as np
import pandas as pd
import torch

from src.data.dataset import CXRDataset
from src.data.splitting import check_no_overlap, multilabel_stratified_split
from src.data.transforms import letterbox, map_boxes

CLASSES = ["Cardiomegaly", "Pleural effusion", "Lung opacity"]


def make_manifest(tmp_path, n=12):
    rows = []
    rng = np.random.default_rng(0)
    for i in range(n):
        h, w = (300, 240) if i % 2 else (256, 256)
        img = (rng.random((h, w)) * 255).astype(np.uint8)
        cv2.imwrite(str(tmp_path / f"img{i}.png"), img)
        rows.append({"image_id": f"img{i}", "path": f"img{i}.png", CLASSES[0]: i % 2, CLASSES[1]: int(i % 3 == 0),
                     CLASSES[2]: int(i % 4 == 0)})
    return pd.DataFrame(rows)


def test_dataset_shapes_and_labels(tmp_path):
    df = make_manifest(tmp_path)
    for train in (False, True):
        ds = CXRDataset(df, tmp_path, CLASSES, image_size=128, train=train)
        x, y, i = ds[1]
        assert x.shape == (3, 128, 128) and x.dtype == torch.float32
        assert torch.equal(y, torch.tensor(df.loc[1, CLASSES].to_numpy(dtype=np.float32)))
        assert torch.isfinite(x).all()
        # all three channels carry the same grayscale image (only normalisation differs)
        assert np.corrcoef(x[0].ravel(), x[1].ravel())[0, 1] > 0.999


def test_eval_transform_is_deterministic(tmp_path):
    ds = CXRDataset(make_manifest(tmp_path), tmp_path, CLASSES, image_size=64, train=False)
    assert torch.equal(ds[3][0], ds[3][0])


def test_letterbox_and_box_mapping():
    img = np.zeros((200, 100), np.uint8)
    img[50:100, 20:40] = 255
    out, meta = letterbox(img, 100)
    assert out.shape == (100, 100)
    b = map_boxes(np.array([[20, 50, 40, 100]]), meta)[0]
    region = out[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
    assert region.mean() > 200 and out.sum() / 255 < region.size * 1.3


def test_stratified_split():
    rng = np.random.default_rng(0)
    y = (rng.random((2000, 3)) < [0.12, 0.04, 0.036]).astype(int)
    tr, va = multilabel_stratified_split(y, 0.15, seed=1)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == 2000
    assert abs(len(va) / 2000 - 0.15) < 0.02
    for c in range(3):
        assert abs(y[va, c].mean() - y[:, c].mean()) < 0.01
    groups = np.repeat(np.arange(500), 4)
    tr, va = multilabel_stratified_split(y, 0.15, seed=1, groups=groups)
    assert check_no_overlap(train=pd.Series(groups[tr]), val=pd.Series(groups[va])) == {"train&val": 0}
