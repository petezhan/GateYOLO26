# GatedYOLO

Physically interpretable gating mechanism for industrial metal surface defect detection, built on Ultralytics YOLO26.

## Overview

GatedYOLO improves YOLO26 by introducing defect feature enhancement modules based on **physical interpretability**, specifically optimized for industrial metal surface defect detection.

### Key Features

- **Physical Interpretability**: Enhancement mechanism based on physical features of metal defects (gradient, texture)
- **Modular Design**: GradientGate, TextureGate, WeakFeatureAttention, and TextureReconstructionBranch can be used independently or in combination
- **Residual Increment Paradigm**: Additive feature enhancement instead of multiplicative gating (F + alpha * delta)


## Quick Start

```bash
pip install -r requirements.txt
python train.py
```

## Gating Modules

| Module | Description |
|--------|-------------|
| `GradientGate` | Sobel-based gradient feature extraction |
| `TextureGate` | Multi-scale local variance texture analysis |
| `WeakFeatureAttention` | Amplify weak/small defect features |
| `TextureReconstructionBranch` | Autoencoder-style texture learning |
| `DefectFeatureEnhancer` | Unified defect feature enhancer |
| `GatedC3k2` | C3k2 + defect feature enhancement |

## License

AGPL-3.0 (same as Ultralytics)
