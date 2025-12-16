"""
NSST-Mamba Hyper-Mamba Decoder
==============================
MambaDecoderBlock: Uses VSS-style processing instead of standard Conv3x3.
HyperMambaDecoder: U-Net architecture with gated skip connections and deep supervision.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from parts import (
    LayerNorm2d,
    BiDirectionalCrossScanFusion,
    GatedSkipConnection,
    ConvBNReLU,
    DepthwiseSeparableConv,
    ChannelAttention,
    SpatialAttention
)


class MambaDecoderBlock(nn.Module):
    """
    Mamba-style decoder block.
    
    Replaces standard Conv3x3 with a VSS-like block that maintains
    global context while upsampling.
    
    Architecture:
    - LayerNorm2d
    - Expand with Linear
    - Depthwise Conv (simulates spatial scanning)
    - GELU activation
    - Gated Linear Unit
    - Project back
    - Residual connection
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: float = 2.0,
        d_state: int = 16
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        inner_channels = int(out_channels * expand_ratio)
        
        # Input projection
        self.norm = LayerNorm2d(in_channels)
        
        # Channel alignment if needed
        self.input_proj = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        
        # SSM-style block
        # Expand
        self.expand = nn.Sequential(
            nn.Conv2d(out_channels, inner_channels * 2, 1, bias=False),
            nn.BatchNorm2d(inner_channels * 2)
        )
        
        # Depthwise conv for spatial mixing (simulates scan operation)
        self.dw_conv = nn.Sequential(
            nn.Conv2d(inner_channels, inner_channels, 3, padding=1, groups=inner_channels, bias=False),
            nn.BatchNorm2d(inner_channels),
            nn.GELU()
        )
        
        # Multi-scale context
        self.context_3x3 = nn.Conv2d(inner_channels, inner_channels, 3, padding=1, groups=inner_channels, bias=False)
        self.context_5x5 = nn.Conv2d(inner_channels, inner_channels, 5, padding=2, groups=inner_channels, bias=False)
        
        # Project back
        self.output_proj = nn.Sequential(
            nn.Conv2d(inner_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # Attention refinement
        self.channel_attn = ChannelAttention(out_channels)
        
        # Residual scaling
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, H, W)
        Returns:
            (N, C_out, H, W)
        """
        # Normalize
        x_norm = self.norm(x)
        
        # Input projection for residual
        identity = self.input_proj(x_norm)
        
        # Expand with gating
        expanded = self.expand(identity)
        x1, gate = expanded.chunk(2, dim=1)
        
        # Apply GELU gating
        x1 = x1 * F.gelu(gate)
        
        # Spatial mixing
        x1 = self.dw_conv(x1)
        
        # Multi-scale context
        ctx_3 = self.context_3x3(x1)
        ctx_5 = self.context_5x5(x1)
        x1 = x1 + ctx_3 + ctx_5
        
        # Project back
        out = self.output_proj(x1)
        
        # Channel attention
        out = self.channel_attn(out)
        
        # Residual connection with learnable scaling
        out = identity + self.gamma * out
        
        return out


class UpsampleBlock(nn.Module):
    """Upsample block with optional skip connection."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int = 0,
        use_mamba: bool = True
    ):
        super().__init__()
        
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
        # Combine upsampled features with skip
        total_channels = in_channels + skip_channels if skip_channels > 0 else in_channels
        
        if use_mamba:
            self.conv = nn.Sequential(
                nn.Conv2d(total_channels, out_channels, 1, bias=False),
                MambaDecoderBlock(out_channels, out_channels)
            )
        else:
            self.conv = nn.Sequential(
                ConvBNReLU(total_channels, out_channels, 3, 1, 1),
                ConvBNReLU(out_channels, out_channels, 3, 1, 1)
            )
    
    def forward(
        self,
        x: torch.Tensor,
        skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.upsample(x)
        
        if skip is not None:
            # Ensure same spatial size
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        
        return self.conv(x)


class PPM(nn.Module):
    """
    Pyramid Pooling Module for global context.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_sizes: Tuple[int, ...] = (1, 2, 3, 6)
    ):
        super().__init__()
        
        self.pool_sizes = pool_sizes
        reduction = in_channels // len(pool_sizes)
        
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(in_channels, reduction, 1, bias=False),
                nn.BatchNorm2d(reduction),
                nn.ReLU(inplace=True)
            )
            for size in pool_sizes
        ])
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + reduction * len(pool_sizes), out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        
        priors = [
            F.interpolate(stage(x), size=(h, w), mode='bilinear', align_corners=False)
            for stage in self.stages
        ]
        
        out = torch.cat([x] + priors, dim=1)
        out = self.bottleneck(out)
        
        return out


class HyperMambaDecoder(nn.Module):
    """
    Hyper-Mamba Decoder with U-Net architecture.
    
    Features:
    - Gated skip connections (encoder features gated by frequency features)
    - Mamba-style decoder blocks for global context
    - Deep supervision with 3 outputs (main, aux1, aux2)
    - PPM for global context at bottleneck
    """
    
    def __init__(
        self,
        encoder_channels: Tuple[int, ...] = (96, 192, 384, 768),
        decoder_channels: int = 256,
        num_classes: int = 7,
        use_ppm: bool = True
    ):
        super().__init__()
        
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.num_classes = num_classes
        
        # PPM at bottleneck
        self.use_ppm = use_ppm
        if use_ppm:
            self.ppm = PPM(encoder_channels[-1], decoder_channels)
        else:
            self.ppm = nn.Sequential(
                nn.Conv2d(encoder_channels[-1], decoder_channels, 1, bias=False),
                nn.BatchNorm2d(decoder_channels),
                nn.ReLU(inplace=True)
            )
        
        # Lateral connections to match decoder channels
        self.laterals = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, decoder_channels, 1, bias=False),
                nn.BatchNorm2d(decoder_channels),
                nn.ReLU(inplace=True)
            )
            for ch in encoder_channels[:-1]  # Exclude last (goes through PPM)
        ])
        
        # Gated skip connections
        self.gated_skips = nn.ModuleList([
            GatedSkipConnection(decoder_channels)
            for _ in encoder_channels[:-1]
        ])
        
        # Decoder stages (bottom-up)
        # Stage 3 -> 2: 1/32 -> 1/16
        self.up3 = UpsampleBlock(decoder_channels, decoder_channels, decoder_channels, use_mamba=True)
        
        # Stage 2 -> 1: 1/16 -> 1/8
        self.up2 = UpsampleBlock(decoder_channels, decoder_channels, decoder_channels, use_mamba=True)
        
        # Stage 1 -> 0: 1/8 -> 1/4
        self.up1 = UpsampleBlock(decoder_channels, decoder_channels, decoder_channels, use_mamba=True)
        
        # Final upsampling to full resolution
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            ConvBNReLU(decoder_channels, decoder_channels // 2, 3, 1, 1),
            nn.Conv2d(decoder_channels // 2, decoder_channels // 2, 3, padding=1, bias=False)
        )
        
        # Segmentation heads
        # Main head (1x scale)
        self.seg_head = nn.Sequential(
            ConvBNReLU(decoder_channels // 2, decoder_channels // 2, 3, 1, 1),
            nn.Dropout2d(0.1),
            nn.Conv2d(decoder_channels // 2, num_classes, 1)
        )
        
        # Auxiliary head 1 (1/2 scale) - from up2 output
        self.aux_head1 = nn.Sequential(
            ConvBNReLU(decoder_channels, decoder_channels // 2, 3, 1, 1),
            nn.Dropout2d(0.1),
            nn.Conv2d(decoder_channels // 2, num_classes, 1)
        )
        
        # Auxiliary head 2 (1/4 scale) - from up3 output
        self.aux_head2 = nn.Sequential(
            ConvBNReLU(decoder_channels, decoder_channels // 2, 3, 1, 1),
            nn.Dropout2d(0.1),
            nn.Conv2d(decoder_channels // 2, num_classes, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize decoder weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(
        self,
        rgb_features: List[torch.Tensor],
        freq_features: List[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            rgb_features: List of 4 RGB encoder features [1/4, 1/8, 1/16, 1/32]
            freq_features: List of 4 Frequency encoder features [1/4, 1/8, 1/16, 1/32]
            target_size: Optional (H, W) to resize outputs
        
        Returns:
            main_out: (N, num_classes, H, W) Full resolution
            aux1: (N, num_classes, H/2, W/2) Half resolution
            aux2: (N, num_classes, H/4, W/4) Quarter resolution
        """
        # Unpack features (ordered from shallow to deep)
        f0, f1, f2, f3 = rgb_features  # 1/4, 1/8, 1/16, 1/32
        freq0, freq1, freq2, freq3 = freq_features  # 1/4, 1/8, 1/16, 1/32
        
        # PPM on deepest features (combined RGB and freq)
        combined_deep = f3 + freq3  # Simple fusion at bottleneck
        x = self.ppm(combined_deep)  # (N, decoder_channels, H/32, W/32)
        
        # Prepare lateral features
        lat0 = self.laterals[0](f0 + freq0)  # 1/4
        lat1 = self.laterals[1](f1 + freq1)  # 1/8
        lat2 = self.laterals[2](f2 + freq2)  # 1/16
        
        # Decoder path with gated skip connections
        # 1/32 -> 1/16
        skip2 = self.gated_skips[2](x, lat2, self.laterals[2](freq2))
        x = self.up3(x, skip2)
        aux2_feat = x  # For auxiliary output
        
        # 1/16 -> 1/8
        skip1 = self.gated_skips[1](x, lat1, self.laterals[1](freq1))
        x = self.up2(x, skip1)
        aux1_feat = x  # For auxiliary output
        
        # 1/8 -> 1/4
        skip0 = self.gated_skips[0](x, lat0, self.laterals[0](freq0))
        x = self.up1(x, skip0)
        
        # 1/4 -> 1x
        x = self.final_up(x)
        
        # Segmentation heads
        main_out = self.seg_head(x)
        aux1 = self.aux_head1(aux1_feat)
        aux2 = self.aux_head2(aux2_feat)
        
        # Resize to target if specified
        if target_size is not None:
            main_out = F.interpolate(main_out, size=target_size, mode='bilinear', align_corners=False)
            aux1 = F.interpolate(aux1, size=target_size, mode='bilinear', align_corners=False)
            aux2 = F.interpolate(aux2, size=target_size, mode='bilinear', align_corners=False)
        
        return main_out, aux1, aux2


if __name__ == "__main__":
    # Test decoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Testing MambaDecoderBlock...")
    block = MambaDecoderBlock(256, 256).to(device)
    x = torch.randn(2, 256, 32, 32).to(device)
    out = block(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    
    print("\nTesting HyperMambaDecoder...")
    decoder = HyperMambaDecoder(
        encoder_channels=(96, 192, 384, 768),
        decoder_channels=256,
        num_classes=7
    ).to(device)
    
    # Simulate encoder features
    rgb_features = [
        torch.randn(2, 96, 160, 160).to(device),   # 1/4
        torch.randn(2, 192, 80, 80).to(device),    # 1/8
        torch.randn(2, 384, 40, 40).to(device),    # 1/16
        torch.randn(2, 768, 20, 20).to(device),    # 1/32
    ]
    freq_features = [
        torch.randn(2, 96, 160, 160).to(device),
        torch.randn(2, 192, 80, 80).to(device),
        torch.randn(2, 384, 40, 40).to(device),
        torch.randn(2, 768, 20, 20).to(device),
    ]
    
    main_out, aux1, aux2 = decoder(rgb_features, freq_features, target_size=(640, 640))
    
    print(f"  RGB features: {[f.shape for f in rgb_features]}")
    print(f"  Freq features: {[f.shape for f in freq_features]}")
    print(f"  Main output: {main_out.shape}")
    print(f"  Aux1 output: {aux1.shape}")
    print(f"  Aux2 output: {aux2.shape}")
    
    print("\nAll tests passed!")
