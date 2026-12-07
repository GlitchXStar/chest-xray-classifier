import pytest
import torch

from src.models.architectures import build_model, count_parameters
from src.models.losses import AsymmetricLoss, FocalLoss, build_loss, positive_weights


@pytest.mark.parametrize("name,feat", [("convnext_tiny", 768), ("resnet50", 2048)])
def test_output_shapes(name, feat):
    m = build_model(name, 3, pretrained=False).eval()
    x = torch.randn(2, 3, 128, 128)
    f = m.features(x)
    assert f.shape[:2] == (2, feat) and f.shape[-1] == 128 // 32
    out = m(x)
    assert out.shape == (2, 3)
    assert torch.isfinite(out).all()


def test_freeze_and_groups():
    m = build_model("resnet50", 3, pretrained=False)
    m.freeze_backbone(True)
    assert count_parameters(m, trainable_only=True) == count_parameters(m.head)
    m.freeze_backbone(False)
    groups = m.param_groups(1e-5, 1e-4, 0.05)
    assert {g["lr"] for g in groups} == {1e-5, 1e-4}
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == count_parameters(m)


def test_multilabel_not_softmax():
    m = build_model("resnet50", 3, pretrained=False).eval()
    p = torch.sigmoid(m(torch.randn(4, 3, 64, 64)))
    assert not torch.allclose(p.sum(1), torch.ones(4))


def test_losses_finite_and_reduce_to_bce():
    logits = torch.randn(8, 3)
    y = (torch.rand(8, 3) > 0.7).float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert torch.isclose(FocalLoss(gamma=0)(logits, y), bce)
    assert torch.isclose(AsymmetricLoss(gamma_neg=0, gamma_pos=0, clip=0)(logits, y), bce, atol=1e-6)
    pw = positive_weights(y.numpy())
    for name in ["bce", "weighted_bce", "focal", "asl"]:
        loss = build_loss(name, pos_weight=pw)(logits, y)
        assert torch.isfinite(loss) and loss > 0


def test_positive_weights_cap():
    import numpy as np
    y = np.zeros((1000, 2)); y[:5, 0] = 1; y[:500, 1] = 1
    w = positive_weights(y, cap=10)
    assert w[0] == 10 and abs(w[1] - 1.0) < 1e-6
