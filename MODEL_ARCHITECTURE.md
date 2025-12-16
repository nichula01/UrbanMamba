# NSST-Mamba V2 Model Architecture

> **Dual-Encoder Semantic Segmentation Model for Remote Sensing**
> 
> Combines VMamba-Small (RGB) + SKConv CNN (NSST) with Bi-Directional Cross-Scan Fusion and Hyper-Mamba Decoder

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
│          │ HyperMambaDecoder   │                                                    │
│          │                     │                                                    │
│          │  ┌───────────────┐  │                                                    │
│          │  │     PPM       │  │  ◄── Pyramid Pooling Module                       │
│          │  └───────┬───────┘  │                                                    │
│          │          ▼          │                                                    │
│          │  ┌───────────────┐  │                                                    │
│          │  │ MambaDecoder  │  │  ◄── VSS-style blocks                             │
│          │  │   Blocks      │  │      with multi-scale context                     │
│          │  │               │  │                                                    │
│          │  │  Gated Skips  │  │  ◄── Skip connections gated                       │
│          │  │               │  │      by frequency features                        │
│          │  └───────┬───────┘  │                                                    │
│          │          │          │                                                    │
│          │  ┌───────┴───────┐  │                                                    │
│          │  │               │  │                                                    │
│          │  ▼       ▼       ▼  │                                                    │
│          │ Main   Aux1    Aux2 │  ◄── Deep Supervision                             │
│          │ Head   Head    Head │      (3 outputs)                                  │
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

### 5. Hyper-Mamba Decoder

**Source:** `decoder.py` → `HyperMambaDecoder`

U-Net style decoder with Mamba-style blocks, gated skip connections, and deep supervision.

```
┌────────────────────────────────────────────────────────────────────────┐
│                         HyperMambaDecoder                               │
├────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  Inputs:                                                                │
│    fused_features: [F0, F1, F2, F3] at scales [1/4, 1/8, 1/16, 1/32]   │
│    freq_features:  [f0, f1, f2, f3] for gated skip connections         │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Bottleneck: PPM (Pyramid Pooling Module)                        │   │
│  │                                                                  │   │
│  │   Input: F3 + f3 (combined deep features)                       │   │
│  │                                                                  │   │
│  │   ┌──────────────────────────────────────────────────────────┐  │   │
│  │   │                  Pyramid Pooling                          │  │   │
│  │   │  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐                         │  │   │
│  │   │  │1×1  │ │2×2  │ │3×3  │ │6×6  │  Pool sizes             │  │   │
│  │   │  │Pool │ │Pool │ │Pool │ │Pool │                         │  │   │
│  │   │  └──┬──┘ └──┬──┘ └──┬──┘ └──┬──┘                         │  │   │
│  │   │     │       │       │       │                             │  │   │
│  │   │     └───────┴───────┴───────┘                             │  │   │
│  │   │              │ Upsample + Concat                          │  │   │
│  │   │              ▼                                            │  │   │
│  │   │     ┌────────────────┐                                    │  │   │
│  │   │     │ Conv 3×3 + BN  │                                    │  │   │
│  │   │     └────────────────┘                                    │  │   │
│  │   └──────────────────────────────────────────────────────────┘  │   │
│  │                                                                  │   │
│  │   Output: (N, 256, H/32, W/32)                                  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Decoder Stage 3→2: 1/32 → 1/16                                  │   │
│  │                                                                  │   │
│  │   ┌─────────────────────────────────────────────────────────┐   │   │
│  │   │ GatedSkipConnection                                      │   │   │
│  │   │   - encoder_feat: lateral(F2)                           │   │   │
│  │   │   - freq_feat: lateral(f2)  ← Gates the skip            │   │   │
│  │   │   - gate = σ(Conv([encoder, freq]))                     │   │   │
│  │   │   - skip = encoder * gate                               │   │   │
│  │   └─────────────────────────────────────────────────────────┘   │   │
│  │                          │                                       │   │
│  │   Upsample 2× + Concat(skip) + MambaDecoderBlock                │   │
│  │                                                                  │   │
│  │   Output: (N, 256, H/16, W/16) ─────────────► aux2_feat         │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Decoder Stage 2→1: 1/16 → 1/8                                   │   │
│  │   GatedSkip(F1, f1) + Upsample + MambaDecoderBlock              │   │
│  │   Output: (N, 256, H/8, W/8) ──────────────► aux1_feat          │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Decoder Stage 1→0: 1/8 → 1/4                                    │   │
│  │   GatedSkip(F0, f0) + Upsample + MambaDecoderBlock              │   │
│  │   Output: (N, 256, H/4, W/4)                                    │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│                          ▼                                              │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │ Final Upsample: 1/4 → 1×                                        │   │
│  │   Bilinear 4× + Conv 3×3 (256→128)                              │   │
│  │   Output: (N, 128, H, W)                                        │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                          │                                              │
│        ┌─────────────────┼─────────────────┐                           │
│        │                 │                 │                            │
│        ▼                 ▼                 ▼                            │
│   ┌─────────┐      ┌─────────┐      ┌─────────┐                        │
│   │ aux2    │      │ aux1    │      │  main   │                        │
│   │ head    │      │ head    │      │  head   │                        │
│   │ (1/4)   │      │ (1/2)   │      │  (1×)   │                        │
│   └────┬────┘      └────┬────┘      └────┬────┘                        │
│        │                │                │                              │
│        ▼                ▼                ▼                              │
│   (N,7,H/4,W/4)   (N,7,H/2,W/2)    (N,7,H,W)                           │
│                                                                         │
│   Deep Supervision Loss Weights: [0.4, 0.4, 1.0]                       │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

---

### 6. Mamba Decoder Block

**Source:** `decoder.py` → `MambaDecoderBlock`

VSS-style processing block for the decoder (replaces standard Conv3×3).

```
┌────────────────────────────────────────────────────────────────┐
│                     MambaDecoderBlock                           │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Input: x (N, C_in, H, W)                                      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 1. Normalize + Project                                   │   │
│  │    x_norm = LayerNorm2d(x)                               │   │
│  │    identity = input_proj(x_norm)  # if C_in != C_out     │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 2. Expand with Gating                                    │   │
│  │    expanded = Conv1×1(identity) → 4C channels           │   │
│  │    x1, gate = split(expanded, 2C each)                  │   │
│  │    x1 = x1 * GELU(gate)                                 │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 3. Spatial Mixing (Simulates Scan)                      │   │
│  │    x1 = DWConv 3×3(x1) + BN + GELU                      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 4. Multi-Scale Context                                  │   │
│  │    ctx_3 = DWConv 3×3(x1)                               │   │
│  │    ctx_5 = DWConv 5×5(x1)                               │   │
│  │    x1 = x1 + ctx_3 + ctx_5                              │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 5. Project Back + Attention                             │   │
│  │    out = Conv1×1(x1) → C channels                       │   │
│  │    out = ChannelAttention(out)                          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 6. Residual with Learnable Scaling                      │   │
│  │    output = identity + γ * out                          │   │
│  │    (γ initialized to 0.1)                               │   │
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
| **PPM** | - | (N, 256, 20, 20) | Bottleneck |
| **Decoder** | up3 | (N, 256, 40, 40) | 1/16 scale |
| | up2 | (N, 256, 80, 80) | 1/8 scale |
| | up1 | (N, 256, 160, 160) | 1/4 scale |
| | final | (N, 128, 640, 640) | Full scale |
| **Output** | main | (N, 7, 640, 640) | Segmentation |
| | aux1 | (N, 7, 640, 640) | Upsampled |
| | aux2 | (N, 7, 640, 640) | Upsampled |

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
              │   PPM + Decoder │
              │   (Gated Skips) │
              └────────┬────────┘
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
       aux2         aux1         main    ← Deep Supervision
      (×0.4)       (×0.4)       (×1.0)
```

---

## 📁 File Structure

```
NSST_Mamba_v2/
├── model.py           # Main NSSTMamba class assembly
├── encoders.py        # RGBEncoder (VMamba), FreqEncoder (SKConv)
├── decoder.py         # HyperMambaDecoder, MambaDecoderBlock, PPM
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

5. **Gated Skip Connections**: Frequency features gate encoder skips → adaptive feature selection.

6. **Deep Supervision**: 3 output heads at different scales → faster convergence, better gradients.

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
