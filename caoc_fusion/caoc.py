from __future__ import annotations

import math

import torch

from .metrics import SegmentationMetrics


CAOC_SOURCES = ("lovasz", "avg_logits", "ce")


def source_logits(
    ce_logits: torch.Tensor,
    lovasz_logits: torch.Tensor,
    source: str,
) -> torch.Tensor:
    if ce_logits.shape != lovasz_logits.shape:
        raise ValueError(
            f"logit shape mismatch: {tuple(ce_logits.shape)} "
            f"vs {tuple(lovasz_logits.shape)}"
        )
    if source == "ce":
        return ce_logits
    if source == "lovasz":
        return lovasz_logits
    if source == "avg_logits":
        return 0.5 * (ce_logits + lovasz_logits)
    raise ValueError(f"Unknown CAOC source: {source}")


def combine_classwise_sources(
    ce_logits: torch.Tensor,
    lovasz_logits: torch.Tensor,
    *,
    class_sources: list[str] | tuple[str, ...],
) -> torch.Tensor:
    if ce_logits.shape != lovasz_logits.shape:
        raise ValueError(
            f"logit shape mismatch: {tuple(ce_logits.shape)} "
            f"vs {tuple(lovasz_logits.shape)}"
        )
    channels = int(ce_logits.shape[1])
    if len(class_sources) != channels:
        raise ValueError(
            f"class_sources length {len(class_sources)} "
            f"does not match channel count {channels}"
        )

    avg_logits = 0.5 * (ce_logits + lovasz_logits)
    output = lovasz_logits.clone()
    for class_idx, source in enumerate(class_sources):
        if source == "lovasz":
            output[:, class_idx] = lovasz_logits[:, class_idx]
        elif source == "ce":
            output[:, class_idx] = ce_logits[:, class_idx]
        elif source == "avg_logits":
            output[:, class_idx] = avg_logits[:, class_idx]
        else:
            raise ValueError(
                f"Unknown class source for class {class_idx}: {source}"
            )
    return output


class CAOCCalibrator:
    def __init__(
        self,
        *,
        num_classes: int,
        ignore_index: int | None = 0,
        sources: tuple[str, ...] = CAOC_SOURCES,
    ) -> None:
        unknown = [source for source in sources if source not in CAOC_SOURCES]
        if unknown:
            raise ValueError(f"Unknown calibration sources: {unknown}")
        if "lovasz" not in sources:
            raise ValueError("CAOC sources must include lovasz as the fallback")
        self.num_classes = int(num_classes)
        self.ignore_index = ignore_index
        self.sources = tuple(sources)
        self.meters = {
            source: SegmentationMetrics(
                num_classes=self.num_classes,
                ignore_index=ignore_index,
            )
            for source in self.sources
        }

    def update(
        self,
        ce_logits: torch.Tensor,
        lovasz_logits: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        for source, meter in self.meters.items():
            pred = source_logits(
                ce_logits,
                lovasz_logits,
                source,
            ).argmax(dim=1)
            meter.update(pred, target)

    def select(
        self,
        *,
        margin: float = 0.02,
        min_support: int = 1,
        min_support_ratio: float = 0.0,
    ) -> tuple[list[str], dict]:
        source_metrics = {
            source: meter.compute()
            for source, meter in self.meters.items()
        }
        support_by_class = {
            class_idx: int(
                sum(source_metrics["lovasz"]["confusion"][class_idx])
            )
            for class_idx in range(self.num_classes)
        }
        total_support = int(sum(support_by_class.values()))
        support_floor = max(
            int(min_support),
            int(math.ceil(total_support * float(min_support_ratio))),
        )
        selected = ["lovasz"] * self.num_classes
        decisions: dict[str, dict] = {}

        for class_idx in range(self.num_classes):
            if (
                self.ignore_index is not None
                and class_idx == self.ignore_index
            ):
                decisions[str(class_idx)] = {
                    "source": "lovasz",
                    "reason": "ignore_index",
                }
                continue

            support = support_by_class[class_idx]
            lovasz_iou = float(
                source_metrics["lovasz"]["per_class_iou"].get(class_idx, 0.0)
            )
            best_source = "lovasz"
            best_iou = lovasz_iou
            for source in self.sources:
                iou = float(
                    source_metrics[source]["per_class_iou"].get(
                        class_idx,
                        0.0,
                    )
                )
                if iou > best_iou:
                    best_source = source
                    best_iou = iou

            if (
                support >= support_floor
                and best_source != "lovasz"
                and best_iou >= lovasz_iou + float(margin)
            ):
                selected[class_idx] = best_source
                reason = "selected_by_val_iou"
            else:
                selected[class_idx] = "lovasz"
                reason = "fallback_lovasz"

            decisions[str(class_idx)] = {
                "source": selected[class_idx],
                "support": support,
                "support_ratio": (
                    float(support / total_support)
                    if total_support > 0
                    else 0.0
                ),
                "lovasz_iou": lovasz_iou,
                "best_source": best_source,
                "best_iou": best_iou,
                "reason": reason,
            }

        report = {
            "sources": list(self.sources),
            "margin": float(margin),
            "min_support": int(min_support),
            "min_support_ratio": float(min_support_ratio),
            "support_floor": int(support_floor),
            "total_support": int(total_support),
            "selected_sources": selected,
            "decisions": decisions,
            "source_miou": {
                source: source_metrics[source]["miou"]
                for source in self.sources
            },
        }
        return selected, report


def calibrate_class_sources(
    *,
    ce_logits: torch.Tensor,
    lovasz_logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = 0,
    sources: tuple[str, ...] = CAOC_SOURCES,
    margin: float = 0.02,
    min_support: int = 1,
    min_support_ratio: float = 0.0,
) -> tuple[list[str], dict]:
    calibrator = CAOCCalibrator(
        num_classes=num_classes,
        ignore_index=ignore_index,
        sources=sources,
    )
    calibrator.update(ce_logits, lovasz_logits, target)
    return calibrator.select(
        margin=margin,
        min_support=min_support,
        min_support_ratio=min_support_ratio,
    )
