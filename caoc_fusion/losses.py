from __future__ import annotations

import torch
import torch.nn.functional as F


def ce_lovasz_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int = 0,
    lovasz_weight: float = 0.5,
) -> torch.Tensor:
    ce_map = F.cross_entropy(
        logits,
        target.long(),
        ignore_index=ignore_index,
        reduction="none",
    )
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    ce = ce_map[valid].mean()
    lovasz = lovasz_softmax_loss(
        logits.softmax(dim=1),
        target,
        ignore_index=ignore_index,
    )
    return ce + float(lovasz_weight) * lovasz


def lovasz_softmax_loss(
    probs: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int = 0,
) -> torch.Tensor:
    num_classes = probs.shape[1]
    valid = target != ignore_index
    if not bool(valid.any()):
        return probs.sum() * 0.0

    probs_flat = probs.permute(0, 2, 3, 1)[valid]
    labels_flat = target[valid].long()
    losses = []
    for class_idx in range(num_classes):
        if class_idx == ignore_index:
            continue
        foreground = (labels_flat == class_idx).to(probs.dtype)
        if not bool(foreground.any()):
            continue
        errors = (foreground - probs_flat[:, class_idx]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(
            torch.dot(errors_sorted, _lovasz_grad(foreground_sorted))
        )
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def _lovasz_grad(sorted_foreground: torch.Tensor) -> torch.Tensor:
    total = sorted_foreground.sum()
    intersection = total - sorted_foreground.cumsum(0)
    union = total + (1.0 - sorted_foreground).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-6)
    if sorted_foreground.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard
