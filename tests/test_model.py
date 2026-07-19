from __future__ import annotations

import torch

from caoc_fusion import CReFNet


def test_cref_output_shape_and_backward() -> None:
    torch.manual_seed(7)
    model = CReFNet(
        hsi_channels=8,
        msi_channels=4,
        num_classes=5,
        width=8,
    )
    hsi = torch.randn(2, 8, 32, 32)
    msi = torch.randn(2, 4, 32, 32)
    logits = model(hsi, msi)
    assert logits.shape == (2, 5, 32, 32)
    logits.mean().backward()
    assert model.cmfnet_lite_fusion.residual_scale.grad is not None
