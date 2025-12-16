"""
NSST-Mamba Custom Building Blocks
=================================
LayerNorm2d, SKConv, BiDirectionalCrossScanFusion for the dual-encoder architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class LayerNorm2d(nn.Module):
    """
    LayerNorm for 2D feature maps (N, C, H, W).
    Automatically permutes to (N, H, W, C) for normalization, then back.
    
    This is crucial for bridging CNN-style features with Transformer/Mamba style normalization.
    """
    
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C, H, W) tensor
        Returns:
            (N, C, H, W) normalized tensor
        """
        # (N, C, H, W) -> (N, H, W, C)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        # (N, H, W, C) -> (N, C, H, W)
        x = x.permute(0, 3, 1, 2)
        return x


class SKConv(nn.Module):
    """
    Selective Kernel Convolution.
    
    Dynamically selects between 3x3 and 5x5 kernels based on input content.
    Ideal for frequency features where texture roughness varies.
    
    Reference: "Selective Kernel Networks" (CVPR 2019)
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        reduction: int = 16,
        groups: int = 1,
        L: int = 32  # Minimum dimension for reduction
    ):
        super().__init__()
        
        self.out_channels = out_channels
        d = max(out_channels // reduction, L)
        
        # Two parallel convolutions: 3x3 and 5x5 (dilated 3x3)
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=2, dilation=2, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # Fuse and select
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(out_channels, d)
        self.fc2_3x3 = nn.Linear(d, out_channels)
        self.fc2_5x5 = nn.Linear(d, out_channels)
        
        self.relu = nn.ReLU(inplace=True)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, C_in, H, W)
        Returns:
            (N, C_out, H, W) with dynamic kernel selection
        """
        batch_size = x.size(0)
        
        # Two branches
        out_3x3 = self.conv3x3(x)  # (N, C_out, H, W)
        out_5x5 = self.conv5x5(x)  # (N, C_out, H, W)
        
        # Fuse by addition
        fused = out_3x3 + out_5x5  # (N, C_out, H, W)
        
        # Global pooling and channel attention
        gap = self.global_pool(fused).view(batch_size, -1)  # (N, C_out)
        gap = self.relu(self.fc1(gap))  # (N, d)
        
        # Attention weights for each branch
        attn_3x3 = self.fc2_3x3(gap)  # (N, C_out)
        attn_5x5 = self.fc2_5x5(gap)  # (N, C_out)
        
        # Stack and softmax
        attn = torch.stack([attn_3x3, attn_5x5], dim=1)  # (N, 2, C_out)
        attn = self.softmax(attn)  # (N, 2, C_out)
        
        # Weighted sum
        attn_3x3 = attn[:, 0, :].view(batch_size, self.out_channels, 1, 1)
        attn_5x5 = attn[:, 1, :].view(batch_size, self.out_channels, 1, 1)
        
        out = out_3x3 * attn_3x3 + out_5x5 * attn_5x5
        
        return out


class SKConvBlock(nn.Module):
    """
    A residual block using SKConv.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        reduction: int = 16
    ):
        super().__init__()
        
        self.use_residual = (in_channels == out_channels and stride == 1)
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.skconv = SKConv(out_channels, out_channels, reduction=reduction)
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        if stride > 1:
            self.downsample = nn.AvgPool2d(stride, stride)
        else:
            self.downsample = None
        
        if not self.use_residual:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.skconv(out)
        out = self.conv2(out)
        
        if self.downsample is not None:
            out = self.downsample(out)
            identity = self.downsample(identity)
        
        if self.use_residual:
            out = out + identity
        else:
            out = out + self.shortcut(x if self.downsample is None else self.downsample(x))
        
        out = self.relu(out)
        return out


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial attention using channel pooling."""
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(concat))
        return x * attn


class BiDirectionalCrossScanFusion(nn.Module):
    """
    Bi-Directional Cross-Scan Fusion Module.
    
    Fuses RGB and Frequency features using:
    1. Concatenation
    2. Linear Projection  
    3. Simplified VSS-style processing (2D Mamba-like)
    4. Sigmoid Gating
    
    This creates a bidirectional information flow between modalities.
    """
    
    def __init__(
        self,
        rgb_channels: int,
        freq_channels: int,
        out_channels: int,
        d_state: int = 16,
        expand_ratio: float = 2.0
    ):
        super().__init__()
        
        self.rgb_channels = rgb_channels
        self.freq_channels = freq_channels
        self.out_channels = out_channels
        
        # Align channel dimensions if needed
        self.rgb_proj = nn.Conv2d(rgb_channels, out_channels, 1, bias=False) if rgb_channels != out_channels else nn.Identity()
        self.freq_proj = nn.Conv2d(freq_channels, out_channels, 1, bias=False) if freq_channels != out_channels else nn.Identity()
        
        # Concat projection: 2*out_channels -> out_channels
        concat_channels = out_channels * 2
        self.concat_proj = nn.Sequential(
            nn.Conv2d(concat_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        
        # Simplified VSS-style block (without full Mamba for compatibility)
        # Uses depthwise separable conv with gating for efficiency
        inner_channels = int(out_channels * expand_ratio)
        
        self.ssm_block = nn.Sequential(
            # Expand
            nn.Conv2d(out_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
            nn.GELU(),
            # Depthwise conv for local context (simulates scan)
            nn.Conv2d(inner_channels, inner_channels, 3, padding=1, groups=inner_channels, bias=False),
            nn.BatchNorm2d(inner_channels),
            nn.GELU(),
            # Project back
            nn.Conv2d(inner_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        # Gating branch
        self.gate = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # Channel and spatial attention for refinement
        self.channel_attn = ChannelAttention(out_channels)
        self.spatial_attn = SpatialAttention()
        
        # Final projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(
        self,
        x_rgb: torch.Tensor,
        x_freq: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x_rgb: (N, C_rgb, H, W) RGB encoder features
            x_freq: (N, C_freq, H, W) Frequency encoder features
        Returns:
            (N, C_out, H, W) Fused features
        """
        # Project to common dimension
        x_rgb = self.rgb_proj(x_rgb)
        x_freq = self.freq_proj(x_freq)
        
        # Ensure same spatial size
        if x_rgb.shape[2:] != x_freq.shape[2:]:
            x_freq = F.interpolate(x_freq, size=x_rgb.shape[2:], mode='bilinear', align_corners=False)
        
        # Concatenate and project
        concat = torch.cat([x_rgb, x_freq], dim=1)
        fused = self.concat_proj(concat)
        
        # SSM-style processing with gating
        ssm_out = self.ssm_block(fused)
        gate = self.gate(fused)
        gated = ssm_out * gate
        
        # Residual connection
        gated = gated + fused
        
        # Attention refinement
        gated = self.channel_attn(gated)
        gated = self.spatial_attn(gated)
        
        # Output projection
        out = self.out_proj(gated)
        
        return out


class GatedSkipConnection(nn.Module):
    """
    Gated Skip Connection for U-Net style decoder.
    
    Gates encoder features using frequency modulation before adding to decoder.
    """
    
    def __init__(self, channels: int):
        super().__init__()
        
        self.gate_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
        
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(
        self,
        decoder_feat: torch.Tensor,
        encoder_feat: torch.Tensor,
        freq_feat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            decoder_feat: (N, C, H, W) from decoder path
            encoder_feat: (N, C, H, W) from encoder skip
            freq_feat: (N, C, H, W) optional frequency features for gating
        Returns:
            (N, C, H, W) gated and fused features
        """
        # Resize encoder features if needed
        if encoder_feat.shape[2:] != decoder_feat.shape[2:]:
            encoder_feat = F.interpolate(
                encoder_feat, 
                size=decoder_feat.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        if freq_feat is not None:
            if freq_feat.shape[2:] != decoder_feat.shape[2:]:
                freq_feat = F.interpolate(
                    freq_feat,
                    size=decoder_feat.shape[2:],
                    mode='bilinear',
                    align_corners=False
                )
            # Compute gate using frequency features
            gate_input = torch.cat([encoder_feat, freq_feat], dim=1)
            gate = self.gate_conv(gate_input)
            encoder_feat = encoder_feat * gate
        
        # Fuse decoder and gated encoder features
        concat = torch.cat([decoder_feat, encoder_feat], dim=1)
        out = self.fuse_conv(concat)
        
        return out


class ConvBNReLU(nn.Module):
    """Standard Conv-BN-ReLU block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        activation: bool = True
    ):
        super().__init__()
        
        layers = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=padding, dilation=dilation,
                groups=groups, bias=bias
            ),
            nn.BatchNorm2d(out_channels)
        ]
        
        if activation:
            layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution for efficiency."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1
    ):
        super().__init__()
        
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels, in_channels, kernel_size,
                stride=stride, padding=padding, dilation=dilation,
                groups=in_channels, bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


if __name__ == "__main__":
    # Test building blocks
    print("Testing LayerNorm2d...")
    ln = LayerNorm2d(64)
    x = torch.randn(2, 64, 32, 32)
    out = ln(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    
    print("\nTesting SKConv...")
    sk = SKConv(64, 128)
    out = sk(x)
    print(f"  Input: {x.shape}, Output: {out.shape}")
    
    print("\nTesting BiDirectionalCrossScanFusion...")
    fusion = BiDirectionalCrossScanFusion(96, 96, 96)
    x_rgb = torch.randn(2, 96, 64, 64)
    x_freq = torch.randn(2, 96, 64, 64)
    out = fusion(x_rgb, x_freq)
    print(f"  RGB: {x_rgb.shape}, Freq: {x_freq.shape}, Output: {out.shape}")
    
    print("\nAll tests passed!")
