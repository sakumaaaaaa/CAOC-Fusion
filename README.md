# CAOC-Fusion: HSI-MSI Semantic Segmentation Based on Conflict-Residual Fusion and Classwise Prediction Selection

This repository releases only the authors' CAOC-Fusion/CReF implementation.
It does not redistribute datasets, evaluation records, configuration
collections, ablation code, comparison-model implementations, checkpoints, or
generated figures.

## Contents

- `caoc_fusion/model.py`: the CReF HSI-MSI fusion network.
- `caoc_fusion/caoc.py`: CAOC validation calibration and fixed class-source
  combination.
- `caoc_fusion/losses.py`: cross-entropy and Lovász-Softmax losses used by the
  released model.
- `caoc_fusion/metrics.py`: segmentation metrics used by the calibration
  module.
- `scripts/calibrate_caoc.py`: command-line calibration utility.
- `scripts/smoke_model.py`: a model-only forward-pass check.
- `tests/`: unit tests for the released CReF and CAOC code.

No raw data or trained checkpoints are included. The C2Seg and WHU-Hi datasets
must be obtained from their official sources and used according to their
respective terms.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## CReF forward pass

```python
import torch
from caoc_fusion import CReFNet

model = CReFNet(
    hsi_channels=116,
    msi_channels=4,
    num_classes=14,
    width=32,
).eval()

hsi = torch.randn(2, 116, 64, 64)
msi = torch.randn(2, 4, 64, 64)

with torch.no_grad():
    logits = model(hsi, msi)
print(logits.shape)
```

## CAOC calibration

CAOC calibrates a fixed class-source map from validation logits. The released
implementation compares the CE, CE-Lovász, and average-logit sources, uses
CE-Lovász as the default source, and keeps the selected map fixed during test
inference.

The Python API is available through:

```python
from caoc_fusion import calibrate_class_sources, combine_classwise_sources
```

The command-line utility accepts serialized validation logits and labels:

```bash
python scripts/calibrate_caoc.py \
  --ce-logits PATH_TO_CE_LOGITS.pt \
  --lovasz-logits PATH_TO_LOVASZ_LOGITS.pt \
  --target PATH_TO_VALIDATION_LABELS.pt \
  --output caoc_report.json \
  --num-classes 14
```

## Verification

```bash
python scripts/smoke_model.py
pytest -q
```

## Citation

Please cite the CAOC-Fusion manuscript. The citation metadata are provided in
`CITATION.cff`.

## License

Released under the MIT License. See `LICENSE`.
