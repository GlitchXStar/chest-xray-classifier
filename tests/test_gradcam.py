import numpy as np
import torch
from torch import nn

from src.explainability.gradcam import compute_cams
from src.explainability.localization import (center_prior, energy_inside, iou_at_top_fraction,
                                             localization_scores, pointing_game_hit)
from src.explainability.overlay import overlay_heatmap
from src.models.architectures import build_model


class ToyModel(nn.Module):
    """Two feature channels; class k is the mean of channel k, so its CAM must equal channel k's map."""

    num_classes = 2

    def features(self, x):
        return nn.functional.avg_pool2d(x[:, :2], 8)  # (B, 2, H/8, W/8)

    def classify(self, f):
        return f.mean(dim=(2, 3))

    def forward(self, x):
        return self.classify(self.features(x))


def test_toy_cams_point_to_evidence():
    x = torch.zeros(1, 3, 64, 64)
    x[:, 0, 20:40, 5:20] = 1.0    # class 0 evidence (left)
    x[:, 1, 20:40, 44:60] = 1.0   # class 1 evidence (right)
    cams, logits = compute_cams(ToyModel(), x)
    for method in ("gradcam", "gradcampp"):
        left, right = cams[method][0, 0].numpy(), cams[method][0, 1].numpy()
        assert pointing_game_hit(left, np.array([[5, 20, 20, 40]]), tolerance=4)
        assert pointing_game_hit(right, np.array([[44, 20, 60, 40]]), tolerance=4)
        assert left[:, 32:].max() == 0 and right[:, :32].max() == 0


def test_real_model_cam_shapes_and_range():
    m = build_model("convnext_tiny", 3, pretrained=False)
    x = torch.randn(2, 3, 96, 96)
    cams, logits = compute_cams(m, x, class_indices=[0, 2])
    assert logits.shape == (2, 3)
    for c in cams.values():
        assert c.shape == (2, 2, 96, 96)
        assert torch.isfinite(c).all() and c.min() >= 0 and c.max() <= 1
    assert m.training  # mode restored


def test_localization_metrics():
    cam = np.zeros((100, 100)); cam[10:30, 10:30] = 1
    box = np.array([[10, 10, 30, 30]])
    assert pointing_game_hit(cam, box)
    assert energy_inside(cam, box) == 1.0
    assert abs(iou_at_top_fraction(cam, box, 0.04) - 1.0) < 1e-9
    far = np.array([[70, 70, 90, 90]])
    assert not pointing_game_hit(cam, far, tolerance=5)
    assert energy_inside(cam, far) == 0.0
    uniform = np.ones((100, 100))
    s = localization_scores(uniform, box)
    assert abs(s["energy_inside"] - s["box_area_fraction"]) < 1e-9  # chance level equals box area
    assert center_prior((50, 60)).max() == 1.0


def test_overlay():
    img = (np.random.rand(80, 60) * 255).astype(np.uint8)
    out = overlay_heatmap(img, np.random.rand(10, 10))
    assert out.shape == (80, 60, 3) and out.dtype == np.uint8
