from __future__ import annotations

import torch

from caoc_fusion import ce_lovasz_loss, compute_segmentation_metrics


def test_ce_lovasz_is_finite() -> None:
    torch.manual_seed(4)
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.randint(0, 4, (2, 8, 8))
    loss = ce_lovasz_loss(logits, target, ignore_index=0)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_metrics_perfect_prediction() -> None:
    target = torch.tensor([[[0, 1], [2, 2]]])
    metrics = compute_segmentation_metrics(
        target,
        target,
        num_classes=3,
        ignore_index=0,
    )
    assert metrics["oa"] == 1.0
    assert metrics["miou"] == 1.0
    assert metrics["mean_f1"] == 1.0
