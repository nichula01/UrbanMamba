"""
Lightweight U-Net style decoder for fused multi-scale features.

Replaces the heavy HyperMamba decoder with lightweight Mamba-style blocks
and addition-based skip fusion for a single main output.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


def _init_weights(module: nn.Module) -> None:
    """Kaiming init for convs and sensible defaults for BatchNorm2d."""
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class MambaBlock2d(nn.Module):
    """Mamba-style 2D block with depthwise mixing and gated residual."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_layer: nn.Module = nn.BatchNorm2d,
        expand_ratio: float = 2.0,
        drop: float = 0.0
    ):
        super().__init__()
        inner_channels = max(int(out_channels * expand_ratio), 1)

        self.res_proj = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.pre_norm = norm_layer(out_channels)

        self.expand = nn.Conv2d(out_channels, inner_channels, 1, bias=False)
        self.expand_norm = norm_layer(inner_channels)
        self.depthwise = nn.Conv2d(
            inner_channels, inner_channels, 3, padding=1, groups=inner_channels, bias=False
        )
        self.depthwise_norm = norm_layer(inner_channels)
        self.project = nn.Conv2d(inner_channels, out_channels, 1, bias=False)
        self.project_norm = norm_layer(out_channels)

        self.gate = nn.Conv2d(out_channels, out_channels, 1, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_res = self.res_proj(x)
        x_norm = self.pre_norm(x_res)

        y = self.expand(x_norm)
        y = self.expand_norm(y)
        y = self.act(y)
        y = self.depthwise(y)
        y = self.depthwise_norm(y)
        y = self.act(y)
        y = self.project(y)
        y = self.project_norm(y)

        gate = torch.sigmoid(self.gate(x_norm))
        y = self.drop(y * gate)
        return x_res + y


class UpBlock(nn.Module):
    """Upsample 2x, add skip after projection, then refine with MambaBlock2d."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
        norm_layer: nn.Module = nn.BatchNorm2d
    ):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.x_proj = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                norm_layer(out_channels),
                nn.GELU()
            )
        )
        self.skip_proj = (
            nn.Identity()
            if skip_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(skip_channels, out_channels, 1, bias=False),
                norm_layer(out_channels),
                nn.GELU()
            )
        )
        self.block = MambaBlock2d(
            out_channels,
            out_channels,
            norm_layer=norm_layer,
            drop=dropout
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

        x = self.x_proj(x)
        skip = self.skip_proj(skip)
        x = x + skip
        return self.block(x)


class LightUNetDecoder(nn.Module):
    """
    Lightweight convolutional decoder operating on fused feature pyramid.

    Expected feature ordering:
        f0: stride 4  (N, C0, H/4,  W/4)
        f1: stride 8  (N, C1, H/8,  W/8)
        f2: stride 16 (N, C2, H/16, W/16)
        f3: stride 32 (N, C3, H/32, W/32)

    Returns:
        main logits at full resolution
    """

    def __init__(
        self,
        encoder_channels: Tuple[int, ...] = (96, 192, 384, 768),
        decoder_channels: int = 256,
        num_classes: int = 7,
        dropout: float = 0.1,
        norm_layer: nn.Module = nn.BatchNorm2d
    ):
        super().__init__()
        assert len(encoder_channels) == 4, "LightUNetDecoder expects 4 encoder feature maps."

        c0, c1, c2, c3 = encoder_channels  # strides 4, 8, 16, 32
        base_ch = decoder_channels
        mid_ch = max(decoder_channels // 2, 1)

        # Bottleneck (Mamba-style block)
        self.bottleneck = MambaBlock2d(
            c3,
            base_ch,
            norm_layer=norm_layer,
            drop=dropout
        )

        # Decoder stages
        self.up3 = UpBlock(base_ch, c2, base_ch, dropout=dropout, norm_layer=norm_layer)      # 1/32 -> 1/16
        self.up2 = UpBlock(base_ch, c1, mid_ch, dropout=dropout, norm_layer=norm_layer)       # 1/16 -> 1/8
        self.up1 = UpBlock(mid_ch, c0, mid_ch, dropout=dropout, norm_layer=norm_layer)        # 1/8  -> 1/4

        # Main head
        self.main_head = nn.Conv2d(mid_ch, num_classes, 1)

        _init_weights(self)

    def forward(
        self,
        features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError(f"Expected 4 feature maps, got {len(features)}.")

        f0, f1, f2, f3 = features

        x = self.bottleneck(f3)
        x2 = self.up3(x, f2)
        x1 = self.up2(x2, f1)
        x0 = self.up1(x1, f0)

        # Main head
        main_out = self.main_head(x0)

        # Upsample logits to input resolution
        if target_size is None:
            target_size = (f0.shape[2] * 4, f0.shape[3] * 4)

        main_out = F.interpolate(main_out, size=target_size, mode='bilinear', align_corners=False)
        return main_out


if __name__ == "__main__":
    # Shape sanity test with dummy tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decoder = LightUNetDecoder(
        encoder_channels=(96, 192, 384, 768),
        decoder_channels=256,
        num_classes=7,
        dropout=0.1
    ).to(device)

    B, H, W = 2, 640, 640
    fused_feats = [
        torch.randn(B, 96, H // 4, W // 4, device=device),
        torch.randn(B, 192, H // 8, W // 8, device=device),
        torch.randn(B, 384, H // 16, W // 16, device=device),
        torch.randn(B, 768, H // 32, W // 32, device=device),
    ]

    main = decoder(fused_feats, target_size=(H, W))

    assert main.shape == (B, 7, H, W), f"Main output shape mismatch: {main.shape}"

    print("LightUNetDecoder sanity check passed.")
