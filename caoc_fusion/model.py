from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
    ) -> None:
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                stride=stride,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(channels, channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x), inplace=True)


class ConflictResidualFusion(nn.Module):
    """Active CReF fusion path used in the paper.

    The module keeps the parameter names of the paper implementation so that
    released or author-provided checkpoints can be loaded without renaming the
    active CReF tensors.
    """

    def __init__(self, channels: int, *, residual_init: float = 0.1) -> None:
        super().__init__()
        hidden = max(channels // 4, 1)
        self.pool_factors = (1, 2, 4)
        self.hsi_context = nn.ModuleList(
            [
                ConvBNReLU(channels, channels, dilation=1),
                ConvBNReLU(channels, channels, dilation=2),
                ConvBNReLU(channels, channels, dilation=3),
            ]
        )
        self.msi_context = nn.ModuleList(
            [
                ConvBNReLU(channels, channels, dilation=1),
                ConvBNReLU(channels, channels, dilation=2),
                ConvBNReLU(channels, channels, dilation=3),
            ]
        )
        descriptor_channels = channels * 4
        self.channel_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Conv2d(descriptor_channels, hidden, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hidden, channels * 2, kernel_size=1),
                    nn.Sigmoid(),
                )
                for _ in self.pool_factors
            ]
        )
        self.residual_projects = nn.ModuleList(
            [ConvBNReLU(channels, channels, kernel_size=1) for _ in self.pool_factors]
        )
        self.scale_project = ConvBNReLU(
            channels * len(self.pool_factors),
            channels,
            kernel_size=1,
        )
        self.fusion_refine = ResidualBlock(channels)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

    @staticmethod
    def _descriptor(hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [hsi, msi, torch.abs(hsi - msi), hsi * msi],
            dim=1,
        )

    def forward(
        self,
        hsi_feat: torch.Tensor,
        msi_feat: torch.Tensor,
    ) -> torch.Tensor:
        if hsi_feat.shape != msi_feat.shape:
            raise ValueError(
                "CReF feature shape mismatch: "
                f"{tuple(hsi_feat.shape)} vs {tuple(msi_feat.shape)}"
            )
        original_size = hsi_feat.shape[-2:]
        refined_scales: list[torch.Tensor] = []
        residual_weight = 1.0 / len(self.pool_factors)

        for scale_idx, pool_factor in enumerate(self.pool_factors):
            if pool_factor == 1:
                hsi_scale = hsi_feat
                msi_scale = msi_feat
            else:
                hsi_scale = F.avg_pool2d(
                    hsi_feat,
                    kernel_size=pool_factor,
                    stride=pool_factor,
                )
                msi_scale = F.avg_pool2d(
                    msi_feat,
                    kernel_size=pool_factor,
                    stride=pool_factor,
                )

            hsi_ctx = self.hsi_context[scale_idx](hsi_scale)
            msi_ctx = self.msi_context[scale_idx](msi_scale)
            descriptor = self._descriptor(hsi_ctx, msi_ctx)
            hsi_gate, msi_gate = self.channel_gates[scale_idx](descriptor).chunk(2, dim=1)

            fused = hsi_ctx * hsi_gate + msi_ctx * msi_gate
            directional_residual = self.residual_projects[scale_idx](
                msi_ctx - hsi_ctx
            )
            refined = (
                fused
                + self.residual_scale * residual_weight * directional_residual
            )
            if refined.shape[-2:] != original_size:
                refined = F.interpolate(
                    refined,
                    size=original_size,
                    mode="bilinear",
                    align_corners=False,
                )
            refined_scales.append(refined)

        return self.fusion_refine(
            self.scale_project(torch.cat(refined_scales, dim=1))
        )


class CReFNet(nn.Module):
    """Paper CReF segmentation network."""

    def __init__(
        self,
        *,
        hsi_channels: int,
        msi_channels: int,
        num_classes: int,
        width: int = 32,
    ) -> None:
        super().__init__()
        self.hsi_encoder = nn.Sequential(
            nn.Conv2d(hsi_channels, width, kernel_size=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(width, num_classes, kernel_size=1)
        self.msi_encoder = nn.Sequential(
            nn.Conv2d(msi_channels, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.cmfnet_lite_fusion = ConflictResidualFusion(width)

    def forward(self, hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
        if hsi.ndim != 4 or msi.ndim != 4:
            raise ValueError("CReF expects NCHW HSI and MSI tensors")
        hsi_feat = self.hsi_encoder(hsi)
        msi_feat = self.msi_encoder(msi)
        fused = self.cmfnet_lite_fusion(hsi_feat, msi_feat)
        return self.classifier(fused)

    def load_paper_state_dict(
        self,
        checkpoint: Mapping[str, object],
    ) -> tuple[list[str], list[str]]:
        state = checkpoint.get("model_state", checkpoint)
        if not isinstance(state, Mapping):
            raise TypeError("checkpoint must be a state dict or contain model_state")
        incompatible = self.load_state_dict(state, strict=False)
        active_missing = [
            key
            for key in incompatible.missing_keys
            if not key.endswith("num_batches_tracked")
        ]
        if active_missing:
            raise RuntimeError(
                "Checkpoint is missing active CReF parameters: "
                + ", ".join(active_missing)
            )
        return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
