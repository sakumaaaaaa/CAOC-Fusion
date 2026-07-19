from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from caoc_fusion import calibrate_class_sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate a fixed CAOC class-source map."
    )
    parser.add_argument("--ce-logits", required=True)
    parser.add_argument("--lovasz-logits", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--ignore-index", type=int, default=0)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--min-support", type=int, default=1)
    parser.add_argument("--min-support-ratio", type=float, default=0.0)
    args = parser.parse_args()

    ce_logits = torch.load(args.ce_logits, map_location="cpu")
    lovasz_logits = torch.load(args.lovasz_logits, map_location="cpu")
    target = torch.load(args.target, map_location="cpu")
    selected, report = calibrate_class_sources(
        ce_logits=ce_logits,
        lovasz_logits=lovasz_logits,
        target=target,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
        margin=args.margin,
        min_support=args.min_support,
        min_support_ratio=args.min_support_ratio,
    )
    report["selected_sources"] = selected
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"output={output}")


if __name__ == "__main__":
    main()
