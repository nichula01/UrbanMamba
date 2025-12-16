# NSST-Mamba v2

Production-grade implementation of the NSST-Mamba Semantic Segmentation System for LOVEDA dataset. Target: **>60% mIoU**.

## Architecture Overview

```
RGB Image (3ch) ──► RGBEncoder (VMamba-Small) ──┐
                                                  ├──► BiDirectionalCrossScanFusion (×4) ──► HyperMambaDecoder ──► Predictions
NSST Features (27ch) ──► FreqEncoder (SKConv)  ──┘
```

## Files

| File | Purpose |
|------|---------|
| `config.py` | Central configuration with all hyperparameters |
| `parts.py` | Building blocks: LayerNorm2d, SKConv, BiDirectionalCrossScanFusion, VSSBlock |
| `encoders.py` | RGBEncoder (VMamba-Small) + FreqEncoder (4-stage SKConv CNN) |
| `decoder.py` | HyperMambaDecoder with deep supervision outputs |
| `model.py` | NSSTMamba system assembly with modality gap fix |
| `dataset.py` | LovedaDataset with albumentations + synchronized NSST augmentation |
| `utils.py` | SegmentationEvaluator, PolynomialDecay, checkpoint utilities |
| `losses.py` | TriBraidLoss (Lovász + Focal + Boundary) with deep supervision |
| `train.py` | Iteration-based training loop with AMP |

## Key Features

- **Dual Encoder Architecture**: VMamba-Small for RGB + SKConv CNN for NSST frequency features
- **BiDirectional Cross-Scan Fusion**: Selective state space fusion with gating
- **HyperMambaDecoder**: VSSBlock-based decoder instead of convolutions
- **TriBraidLoss**: Lovász-Softmax + Focal Loss + Boundary Loss
- **Deep Supervision**: Multi-scale auxiliary losses (weights: 1.0, 0.4, 0.4)
- **Differential Learning Rates**: backbone=6e-5, head=3e-4
- **Mixed Precision Training**: AMP for Tensor Core utilization

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Batch Size | 12 |
| Crop Size | 640×640 |
| Max Iterations | 80,000 |
| Validation Interval | 2,000 |
| Optimizer | AdamW |
| LR (Backbone) | 6e-5 |
| LR (Head) | 3e-4 |
| Scheduler | PolynomialDecay (power=0.9) |
| Weight Decay | 0.01 |

## Usage

### Training

```bash
# Single GPU training
python train.py --gpu 0 --exp-name exp1

# Resume from checkpoint
python train.py --gpu 0 --exp-name exp1 --resume outputs/exp1/checkpoints/checkpoint_iter_10000.pth

# Custom data path
python train.py --gpu 0 --exp-name exp1 --data-root /path/to/loveda
```

### Data Directory Structure

```
DATA_ROOT/
├── train/
│   ├── images/           # RGB images (.png)
│   ├── nsst/             # Pre-computed NSST features (.npy, 27 channels)
│   └── masks/            # Segmentation masks (.png)
└── val/
    ├── images/
    ├── nsst/
    └── masks/
```

### NSST Pre-computation

NSST features should be pre-computed offline with 27 channels (3 scales × 8 orientations + 1 low-frequency).

## Hardware Requirements

- **GPU**: NVIDIA Quadro GV100 (32GB HBM2) or equivalent
- **VRAM**: ~24GB with batch_size=12, crop_size=640
- **Disk**: ~50GB for LOVEDA + NSST features

## Expected Results

| Metric | Target |
|--------|--------|
| mIoU | >60% |
| mF1 | >70% |
| Overall Accuracy | >80% |

## Pretrained Weights

VMamba-Small pretrained weights should be placed at:
```
/storage2/ChangeDetection/NSST-mamba/mambavision-NSST-fusion/mambavision/vssmsmall_dp03_ckpt_epoch_238.pth
```

## License

MIT License
