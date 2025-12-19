# NSST-Mamba V2 Model Architecture

> **Dual-Encoder Semantic Segmentation Model for Remote Sensing**
> 
> Combines VMamba-Small (RGB) + SKConv CNN (NSST) with Bi-Directional Cross-Scan Fusion and a lightweight U-Net decoder

---

## 📊 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                              NSST-Mamba V2 Architecture                              │
├─────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│   ┌──────────────┐              ┌──────────────┐                                    │
│   │  RGB Image   │              │ NSST Features│                                    │
│   │  (3, H, W)   │              │ (27, H, W)   │                                    │
│   └──────┬───────┘              └──────┬───────┘                                    │
│          │                              │                                            │
│          ▼                              ▼                                            │
│   ┌──────────────┐              ┌──────────────┐                                    │
│   │  RGBEncoder  │              │  FreqEncoder │                                    │
│   │ (VMamba-S)   │              │  (SKConv)    │                                    │
│   │              │              │              │                                    │
│   │ Stage 0: 96  │◄────────────►│ Stage 0: 96  │   ◄── BiDirectional               │
│   │ Stage 1: 192 │◄────────────►│ Stage 1: 192 │       Cross-Scan Fusion           │
│   │ Stage 2: 384 │◄────────────►│ Stage 2: 384 │       at each stage               │
│   │ Stage 3: 768 │◄────────────►│ Stage 3: 768 │                                    │
│   └──────────────┘              └──────────────┘                                    │
│          │                              │                                            │
│          └──────────┬───────────────────┘                                            │
│                     │ Fused Features                                                 │
│                     ▼                                                                │
│          ┌─────────────────────┐                                                    │
│          │  LightUNetDecoder   │                                                    │
│          │                     │                                                    │
│          │  ┌───────────────┐  │                                                    │
│          │  │  Conv Blocks  │  │  ◄── Conv-BN-ReLU blocks                           │
│          │  │  + UpBlocks   │  │      U-Net style skip concatenation                │
│          │  └───────┬───────┘  │                                                    │
│          │          │          │                                                    │
│          │  ┌───────┴───────┐  │                                                    │
│          │  │               │  │                                                    │
│          │  ▼       ▼       ▼  │                                                    │
│          │ Main    Aux       │  ◄── Optional auxiliary head                        │
│          │ Head    Head      │      (2 outputs)                                    │
│          └─────────────────────┘                                                    │
│                     │                                                                │
│                     ▼                                                                │
│   ┌─────────────────────────────────────────┐                                       │
│   │        Segmentation Output              │                                       │
│   │         (7, H, W) classes               │                                       │
│   └─────────────────────────────────────────┘                                       │
│                                                                                      │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔧 Model Components

### 1. RGB Encoder (VMamba-Small)

**Source:** `encoders.py` → `RGBEncoder`

Pre-trained on ImageNet-1K, provides strong semantic features for RGB images.

```
┌────────────────────────────────────────────────────────────────┐
│                    VMamba-Small Backbone                        │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: (N, 3, H, W)                                           │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Patch Embed: Conv 4×4, stride 4                          │   │
│  │ Output: (N, 96, H/4, W/4)                                │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 0: 2× VSS Blocks, dim=96                          │   │
│  │ Output: (N, 96, H/4, W/4)         ──────────► Feature 0 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Downsample 2×                        │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 1: 2× VSS Blocks, dim=192                         │   │
│  │ Output: (N, 192, H/8, W/8)        ──────────► Feature 1 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Downsample 2×                        │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 2: 27× VSS Blocks, dim=384  (Main computation)    │   │
│  │ Output: (N, 384, H/16, W/16)      ──────────► Feature 2 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Downsample 2×                        │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 3: 2× VSS Blocks, dim=768                         │   │
│  │ Output: (N, 768, H/32, W/32)      ──────────► Feature 3 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└────────────────────────────────────────────────────────────────┘

Configuration:
  - Depths: [2, 2, 27, 2]
  - Dims: [96, 192, 384, 768]
  - Drop Path Rate: 0.3
  - Pretrained: ImageNet-1K (vssmsmall_dp03_ckpt_epoch_238.pth)
```

---

### 2. Frequency Encoder (SKConv CNN)

**Source:** `encoders.py` → `FreqEncoder`

Processes 27-channel NSST (Non-Subsampled Shearlet Transform) features using Selective Kernel Convolutions.

```
┌────────────────────────────────────────────────────────────────┐
│                      FreqEncoder (SKConv)                       │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: (N, 27, H, W) NSST Features                            │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stem: Conv 3×3 (s=2) → Conv 3×3 (s=2)                   │   │
│  │ Output: (N, 96, H/4, W/4)                                │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 1: 2× SKConv Blocks, dim=96                       │   │
│  │ Output: (N, 96, H/4, W/4)         ──────────► Feature 0 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Conv 3×3, stride 2                   │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 2: 2× SKConv Blocks, dim=192                      │   │
│  │ Output: (N, 192, H/8, W/8)        ──────────► Feature 1 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Conv 3×3, stride 2                   │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 3: 4× SKConv Blocks, dim=384                      │   │
│  │ Output: (N, 384, H/16, W/16)      ──────────► Feature 2 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │ Conv 3×3, stride 2                   │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Stage 4: 2× SKConv Blocks, dim=768                      │   │
│  │ Output: (N, 768, H/32, W/32)      ──────────► Feature 3 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└────────────────────────────────────────────────────────────────┘

SKConv Block (Selective Kernel):
┌────────────────────────────────────────┐
│           Input (C, H, W)              │
│              │       │                 │
│              ▼       ▼                 │
│         ┌───────┐ ┌───────┐            │
│         │ 3×3   │ │ 5×5   │  Parallel  │
│         │ Conv  │ │ Conv  │  Branches  │
│         └───┬───┘ └───┬───┘            │
│             │         │                │
│             └────┬────┘                │
│                  ▼                     │
│            ┌──────────┐                │
│            │   Fuse   │  Add branches  │
│            └────┬─────┘                │
│                 ▼                      │
│          ┌────────────┐                │
│          │   GAP +    │  Channel       │
│          │   Softmax  │  Attention     │
│          └─────┬──────┘                │
│                ▼                       │
│         Weighted Sum of                │
│         3×3 and 5×5 outputs            │
└────────────────────────────────────────┘
```

---

### 3. Bi-Directional Cross-Scan Fusion

**Source:** `parts.py` → `BiDirectionalCrossScanFusion`

Fuses RGB and Frequency features at each encoder stage with SSM-style processing.

```
┌────────────────────────────────────────────────────────────────┐
│              BiDirectionalCrossScanFusion                       │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Inputs:                                                        │
│    x_rgb:  (N, C, H, W) from RGB Encoder                       │
│    x_freq: (N, C, H, W) from Freq Encoder                      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Step 1: Project to common dimension (if needed)         │   │
│  │         rgb_proj: 1×1 Conv                               │   │
│  │         freq_proj: 1×1 Conv                              │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Step 2: Concatenate → [x_rgb, x_freq] → 2C channels     │   │
│  │         Projection: Conv 1×1 + BN + GELU → C channels   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Step 3: SSM-Style Block (Simplified VSS)                │   │
│  │                                                          │   │
│  │   ┌─────────────────────────────────────────────────┐   │   │
│  │   │ Expand: 1×1 Conv (C → 2C) + BN + GELU           │   │   │
│  │   └─────────────────────────────────────────────────┘   │   │
│  │                          │                               │   │
│  │                          ▼                               │   │
│  │   ┌─────────────────────────────────────────────────┐   │   │
│  │   │ DW Conv 3×3 (groups=C) + BN + GELU              │   │   │
│  │   │ (Simulates spatial scanning operation)          │   │   │
│  │   └─────────────────────────────────────────────────┘   │   │
│  │                          │                               │   │
│  │                          ▼                               │   │
│  │   ┌─────────────────────────────────────────────────┐   │   │
│  │   │ Project back: 1×1 Conv (2C → C) + BN            │   │   │
│  │   └─────────────────────────────────────────────────┘   │   │
│  │                                                          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Step 4: Gating                                          │   │
│  │         gate = Sigmoid(Conv 1×1(fused))                 │   │
│  │         gated = ssm_out * gate                          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Step 5: Residual + Attention Refinement                 │   │
│  │         x = gated + fused (residual)                    │   │
│  │         x = ChannelAttention(x)                         │   │
│  │         x = SpatialAttention(x)                         │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│              Output: (N, C, H, W) Fused Features               │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

### 4. Modality Gap Fix (LayerNorm2d)

**Source:** `model.py` lines 68-73

Critical for stable training - normalizes feature distributions before fusion.

```
┌────────────────────────────────────────────────────────────────┐
│                     Modality Gap Fix                            │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Problem:                                                       │
│    - VMamba outputs features with different distribution       │
│      than SKConv CNN                                           │
│    - Direct fusion causes training instability                 │
│                                                                 │
│  Solution:                                                      │
│    - Apply LayerNorm2d to BOTH modalities before fusion        │
│                                                                 │
│  ┌─────────────────┐    ┌─────────────────┐                    │
│  │  RGB Features   │    │  Freq Features  │                    │
│  │ (variable dist) │    │ (variable dist) │                    │
│  └────────┬────────┘    └────────┬────────┘                    │
│           │                      │                              │
│           ▼                      ▼                              │
│  ┌─────────────────┐    ┌─────────────────┐                    │
│  │  LayerNorm2d    │    │  LayerNorm2d    │                    │
│  │  (per stage)    │    │  (per stage)    │                    │
│  └────────┬────────┘    └────────┬────────┘                    │
│           │                      │                              │
│           └──────────┬───────────┘                              │
│                      │                                          │
│                      ▼                                          │
│           ┌─────────────────────┐                              │
│           │  BiDirectional      │                              │
│           │  CrossScanFusion    │                              │
│           └─────────────────────┘                              │
│                                                                 │
│  LayerNorm2d Implementation:                                   │
│    (N, C, H, W) → permute → (N, H, W, C) → LayerNorm →        │
│    (N, H, W, C) → permute → (N, C, H, W)                       │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

### 5. Light U-Net Decoder

**Source:** `light_decoder.py` → `LightUNetDecoder`

Lightweight U-Net style decoder with Conv-BN-ReLU blocks, skip concatenation, and optional auxiliary head.

```
┌────────────────────────────────────────────────────────────────────────┐
│                         LightUNetDecoder                                │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Inputs:                                                                │
│    fused_features: [F0, F1, F2, F3] at scales [1/4, 1/8, 1/16, 1/32]   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Bottleneck: ConvBlock (3×3 + BN + ReLU ×2)                      │   │
│  │   Input: F3                                                     │   │
│  │   Output: (N, 256, H/32, W/32)                                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ UpBlock 3→2: 1/32 → 1/16                                        │   │
│  │   Upsample 2× + Concat(F2) + ConvBlock                          │   │
│  │   Output: (N, 256, H/16, W/16)                                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ UpBlock 2→1: 1/16 → 1/8                                          │   │
│  │   Upsample 2× + Concat(F1) + ConvBlock                           │   │
│  │   Output: (N, 128, H/8, W/8) ──────────────► aux_feat            │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ UpBlock 1→0: 1/8 → 1/4                                           │   │
│  │   Upsample 2× + Concat(F0) + ConvBlock                           │   │
│  │   Output: (N, 128, H/4, W/4)                                     │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Heads                                                          │   │
│  │   main_head: 1×1 conv on 1/4 features → upsample to 1×          │   │
│  │   aux_head:  1×1 conv on 1/8 features → upsample to 1× (optional)│   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│   Outputs: main (N,7,H,W), aux (N,7,H,W)                                │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

---

### 6. U-Net Decoder Blocks

**Source:** `light_decoder.py` → `ConvBlock`, `UpBlock`

Convolutional blocks for lightweight decoding. No VSS/Mamba blocks are used in UrbanMamba.

```
┌────────────────────────────────────────────────────────────────┐
│                        ConvBlock                                │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: x (N, C_in, H, W)                                      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 3×3 Conv + BN + ReLU                                     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 3×3 Conv + BN + ReLU                                     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
│  Output: (N, C_out, H, W)                                      │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

## 📐 Tensor Shapes Through the Network

For input size **(N, 3, 640, 640)** RGB and **(N, 27, 640, 640)** NSST:

| Component | Stage | Output Shape | Notes |
|-----------|-------|--------------|-------|
| **RGB Encoder** | 0 | (N, 96, 160, 160) | 1/4 scale |
| | 1 | (N, 192, 80, 80) | 1/8 scale |
| | 2 | (N, 384, 40, 40) | 1/16 scale |
| | 3 | (N, 768, 20, 20) | 1/32 scale |
| **Freq Encoder** | 0-3 | Same as RGB | Aligned |
| **LayerNorm2d** | 0-3 | Same as input | Distribution normalization |
| **Fusion** | 0-3 | Same as encoder | Per-stage fusion |
| **Decoder** | bottleneck | (N, 256, 20, 20) | 1/32 scale |
| | up3 | (N, 256, 40, 40) | 1/16 scale |
| | up2 | (N, 128, 80, 80) | 1/8 scale |
| | up1 | (N, 128, 160, 160) | 1/4 scale |
| **Output** | main | (N, 7, 640, 640) | Segmentation |
| | aux | (N, 7, 640, 640) | Optional |

---

## 📊 Model Statistics

```
┌─────────────────────────────────────────────────────────────┐
│                    Parameter Count                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Component              Parameters      Percentage           │
│  ─────────────────────────────────────────────────────────  │
│  RGB Encoder (VMamba)   ~50M            ~35%                │
│  Freq Encoder (SKConv)  ~30M            ~21%                │
│  Fusion Modules         ~20M            ~14%                │
│  Decoder                ~40M            ~28%                │
│  Heads                  ~4M             ~2%                 │
│  ─────────────────────────────────────────────────────────  │
│  Total                  ~144.5M         100%                │
│                                                              │
│  All parameters are trainable                               │
│                                                              │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    Memory Usage (640×640)                    │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Batch Size 4, Mixed Precision (FP16):                      │
│  - Forward pass: ~8 GB                                      │
│  - With gradients: ~16 GB                                   │
│  - Peak (including optimizer): ~24 GB                       │
│                                                              │
│  Recommended GPU: 32GB VRAM (Quadro GV100, A100, etc.)     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔄 Data Flow Summary

```
RGB (3ch)  ──┐                        ┌── NSST (27ch)
             │                        │
             ▼                        ▼
      ┌──────────┐              ┌──────────┐
      │ VMamba-S │              │  SKConv  │
      │ (pretrain)│              │   CNN    │
      └────┬─────┘              └────┬─────┘
           │                         │
           │    4 stages each        │
           │                         │
           ▼                         ▼
      ┌────────┐                ┌────────┐
      │LayerNorm│              │LayerNorm│  ← Modality Gap Fix
      └────┬───┘                └────┬───┘
           │                         │
           └────────────┬────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │  BiDirectional  │  ← 4× (one per stage)
              │ CrossScanFusion │
              └────────┬────────┘
                       │
                       ▼
              ┌─────────────────┐
              │ LightUNetDecoder│
              │ (Conv + Upsample)│
              └────────┬────────┘
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
        aux          main          ──     ← Optional auxiliary head
       (×0.4)       (×1.0)
```

---

## 📁 File Structure

```
UrbanMamba/
├── model.py           # Main NSSTMamba class assembly
├── encoders.py        # RGBEncoder (VMamba), FreqEncoder (SKConv)
├── light_decoder.py   # LightUNetDecoder (U-Net style)
├── decoder.py         # Legacy HyperMambaDecoder (not used in UrbanMamba)
├── parts.py           # LayerNorm2d, SKConv, BiDirectionalCrossScanFusion
├── config.py          # Training configuration
├── losses.py          # TriBraidLoss (Lovász + Focal + Boundary)
├── dataset.py         # LOVEDA dataset with NSST loading
├── train.py           # Training loop
└── utils.py           # SegmentationEvaluator, metrics
```

---

## 🎯 Key Design Decisions

1. **Dual-Encoder Architecture**: Separate encoders for RGB (semantic) and NSST (frequency/texture) allow specialized feature extraction.

2. **Pretrained VMamba**: ImageNet-1K pretraining provides strong semantic initialization → 51% mIoU at iteration 2000.

3. **SKConv for Frequency**: Selective kernel adapts receptive field to frequency content (fine vs coarse textures).

4. **LayerNorm2d Fusion**: Normalizes modality distributions before fusion → stable training.

5. **U-Net Skip Concatenation**: Decoder uses fused encoder features as skips at each scale.

6. **Auxiliary Head**: Optional aux head from stride-8 features → stronger gradients without heavy decoder cost.

7. **Mamba-Style Decoder**: VSS-like blocks with gating → global context without full attention cost.

---

## 📈 Training Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Batch Size | 4 | Memory constraint (32GB GPU) |
| Crop Size | 640×640 | Balance resolution vs memory |
| Max Iterations | 80,000 | ~40 epochs equivalent |
| LR (Backbone) | 6e-5 | Lower for pretrained weights |
| LR (Head) | 3e-4 | Higher for new layers (5×) |
| Weight Decay | 0.05 | Standard for ViT-style |
| Warmup | 1500 iters | Gradual LR increase |
| LR Schedule | Poly (p=0.9) | Smooth decay |

---
