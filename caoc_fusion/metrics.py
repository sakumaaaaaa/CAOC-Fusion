from __future__ import annotations

import torch


def _valid_mask(
    target: torch.Tensor,
    ignore_index: int | None,
) -> torch.Tensor:
    if ignore_index is None:
        return torch.ones_like(target, dtype=torch.bool)
    return target != ignore_index


class SegmentationMetrics:
    def __init__(
        self,
        *,
        num_classes: int,
        ignore_index: int | None = 0,
        boundary_width: int = 1,
    ) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = ignore_index
        self.boundary_width = int(boundary_width)
        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.int64,
        )
        self.boundary_pred = 0
        self.boundary_target = 0
        self.boundary_overlap = 0

    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        pred = pred.detach().cpu().long()
        target = target.detach().cpu().long()
        if pred.shape != target.shape:
            raise ValueError(
                f"Pred/target shape mismatch: {tuple(pred.shape)} "
                f"vs {tuple(target.shape)}"
            )

        flat_pred = pred.reshape(-1)
        flat_target = target.reshape(-1)
        mask = _valid_mask(flat_target, self.ignore_index)
        flat_pred = flat_pred[mask]
        flat_target = flat_target[mask]
        in_range = (
            (flat_target >= 0)
            & (flat_target < self.num_classes)
            & (flat_pred >= 0)
            & (flat_pred < self.num_classes)
        )
        flat_pred = flat_pred[in_range]
        flat_target = flat_target[in_range]
        if flat_target.numel() == 0:
            return

        encoded = flat_target * self.num_classes + flat_pred
        counts = torch.bincount(
            encoded,
            minlength=self.num_classes * self.num_classes,
        )
        self.confusion += counts.reshape(
            self.num_classes,
            self.num_classes,
        )

        pred_maps, target_maps = self._as_image_batch(pred, target)
        for pred_map, target_map in zip(pred_maps, target_maps):
            valid = _valid_mask(target_map, self.ignore_index)
            pred_boundary = self._boundary_mask(pred_map, valid)
            target_boundary = self._boundary_mask(target_map, valid)
            self.boundary_pred += int(pred_boundary.sum().item())
            self.boundary_target += int(target_boundary.sum().item())
            self.boundary_overlap += int(
                (pred_boundary & target_boundary).sum().item()
            )

    def compute(self) -> dict:
        matrix = self.confusion.to(torch.float64)
        total = matrix.sum()
        correct = matrix.diag()
        oa = float((correct.sum() / total).item()) if total > 0 else 0.0

        per_class_iou: dict[int, float] = {}
        per_class_f1: dict[int, float] = {}
        for class_idx in range(self.num_classes):
            if (
                self.ignore_index is not None
                and class_idx == self.ignore_index
            ):
                continue
            true_positive = matrix[class_idx, class_idx]
            false_positive = (
                matrix[:, class_idx].sum() - true_positive
            )
            false_negative = (
                matrix[class_idx, :].sum() - true_positive
            )
            union = true_positive + false_positive + false_negative
            support = matrix[class_idx, :].sum()
            if support == 0 and union == 0:
                continue
            per_class_iou[class_idx] = (
                float((true_positive / union).item())
                if union > 0
                else 0.0
            )
            denominator = (
                2 * true_positive + false_positive + false_negative
            )
            per_class_f1[class_idx] = (
                float(((2 * true_positive) / denominator).item())
                if denominator > 0
                else 0.0
            )

        miou = (
            sum(per_class_iou.values()) / len(per_class_iou)
            if per_class_iou
            else 0.0
        )
        mean_f1 = (
            sum(per_class_f1.values()) / len(per_class_f1)
            if per_class_f1
            else 0.0
        )
        boundary_pred = float(self.boundary_pred)
        boundary_target = float(self.boundary_target)
        boundary_overlap = float(self.boundary_overlap)
        boundary_union = (
            boundary_pred + boundary_target - boundary_overlap
        )
        boundary_precision = (
            boundary_overlap / boundary_pred
            if boundary_pred > 0
            else 0.0
        )
        boundary_recall = (
            boundary_overlap / boundary_target
            if boundary_target > 0
            else 0.0
        )
        boundary_f1 = (
            2 * boundary_overlap / (boundary_pred + boundary_target)
            if boundary_pred + boundary_target > 0
            else 0.0
        )
        boundary_iou = (
            boundary_overlap / boundary_union
            if boundary_union > 0
            else 0.0
        )
        return {
            "oa": oa,
            "miou": miou,
            "mean_f1": mean_f1,
            "boundary_precision": boundary_precision,
            "boundary_recall": boundary_recall,
            "boundary_f1": boundary_f1,
            "boundary_iou": boundary_iou,
            "per_class_iou": per_class_iou,
            "per_class_f1": per_class_f1,
            "confusion": self.confusion.tolist(),
        }

    @staticmethod
    def _as_image_batch(
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pred.ndim == 2:
            return pred.unsqueeze(0), target.unsqueeze(0)
        if pred.ndim == 3:
            return pred, target
        raise ValueError(
            f"Unsupported tensor rank for boundary metrics: {pred.ndim}"
        )

    def _boundary_mask(
        self,
        labels: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if labels.ndim != 2:
            raise ValueError(
                f"boundary mask expects 2D map, got {tuple(labels.shape)}"
            )
        labels = labels.long()
        valid_mask = valid_mask.bool()
        height, width = labels.shape
        boundary = torch.zeros_like(valid_mask, dtype=torch.bool)

        for delta_y in (-1, 0, 1):
            for delta_x in (-1, 0, 1):
                if (
                    (delta_y, delta_x) == (0, 0)
                    or delta_y < 0
                    or (delta_y == 0 and delta_x <= 0)
                ):
                    continue
                y_start = max(0, -delta_y)
                y_end = min(height, height - delta_y)
                x_start = max(0, -delta_x)
                x_end = min(width, width - delta_x)
                if y_start >= y_end or x_start >= x_end:
                    continue
                valid_a = valid_mask[y_start:y_end, x_start:x_end]
                valid_b = valid_mask[
                    y_start + delta_y:y_end + delta_y,
                    x_start + delta_x:x_end + delta_x,
                ]
                changed = valid_a & valid_b & (
                    labels[y_start:y_end, x_start:x_end]
                    != labels[
                        y_start + delta_y:y_end + delta_y,
                        x_start + delta_x:x_end + delta_x,
                    ]
                )
                boundary[y_start:y_end, x_start:x_end] |= changed
                boundary[
                    y_start + delta_y:y_end + delta_y,
                    x_start + delta_x:x_end + delta_x,
                ] |= changed

        for _ in range(max(self.boundary_width - 1, 0)):
            expanded = boundary.clone()
            for delta_y in (-1, 0, 1):
                for delta_x in (-1, 0, 1):
                    if delta_y == 0 and delta_x == 0:
                        continue
                    y_start = max(0, -delta_y)
                    y_end = min(height, height - delta_y)
                    x_start = max(0, -delta_x)
                    x_end = min(width, width - delta_x)
                    if y_start >= y_end or x_start >= x_end:
                        continue
                    expanded[y_start:y_end, x_start:x_end] |= boundary[
                        y_start + delta_y:y_end + delta_y,
                        x_start + delta_x:x_end + delta_x,
                    ]
            boundary = expanded & valid_mask
        return boundary


def compute_segmentation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int | None = 0,
) -> dict:
    meter = SegmentationMetrics(
        num_classes=num_classes,
        ignore_index=ignore_index,
    )
    meter.update(pred, target)
    return meter.compute()
