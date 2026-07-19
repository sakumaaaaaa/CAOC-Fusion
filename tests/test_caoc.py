from __future__ import annotations

import torch

from caoc_fusion import (
    calibrate_class_sources,
    combine_classwise_sources,
)


def test_caoc_selects_better_class_source() -> None:
    target = torch.tensor([[[1, 1], [2, 2]]])
    ce_logits = torch.tensor(
        [[
            [[3.0, 3.0], [3.0, 3.0]],
            [[4.0, 4.0], [4.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ]]
    )
    lovasz_logits = torch.tensor(
        [[
            [[3.0, 3.0], [3.0, 3.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[4.0, 4.0], [4.0, 4.0]],
        ]]
    )
    sources, report = calibrate_class_sources(
        ce_logits=ce_logits,
        lovasz_logits=lovasz_logits,
        target=target,
        num_classes=3,
        ignore_index=0,
        margin=0.02,
    )
    assert sources == ["lovasz", "ce", "lovasz"]
    assert report["decisions"]["1"]["reason"] == "selected_by_val_iou"


def test_classwise_combination_uses_requested_channels() -> None:
    ce = torch.tensor([[[[1.0]], [[2.0]], [[3.0]]]])
    lovasz = torch.tensor([[[[10.0]], [[20.0]], [[30.0]]]])
    output = combine_classwise_sources(
        ce,
        lovasz,
        class_sources=["lovasz", "avg_logits", "ce"],
    )
    assert torch.equal(
        output,
        torch.tensor([[[[10.0]], [[11.0]], [[3.0]]]]),
    )
