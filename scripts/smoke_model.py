from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from caoc_fusion import CReFNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hsi-channels", type=int, default=116)
    parser.add_argument("--msi-channels", type=int, default=4)
    parser.add_argument("--classes", type=int, default=14)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--size", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(2026)
    model = CReFNet(
        hsi_channels=args.hsi_channels,
        msi_channels=args.msi_channels,
        num_classes=args.classes,
        width=args.width,
    ).eval()
    hsi = torch.randn(2, args.hsi_channels, args.size, args.size)
    msi = torch.randn(2, args.msi_channels, args.size, args.size)
    with torch.no_grad():
        logits = model(hsi, msi)
    expected = (2, args.classes, args.size, args.size)
    if tuple(logits.shape) != expected:
        raise RuntimeError(
            f"unexpected output shape: {tuple(logits.shape)} vs {expected}"
        )
    print(f"output_shape={tuple(logits.shape)}")
    print(f"parameters={sum(p.numel() for p in model.parameters())}")


if __name__ == "__main__":
    main()
