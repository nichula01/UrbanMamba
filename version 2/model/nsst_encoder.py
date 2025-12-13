from typing import List

import torch
import torch.nn as nn


def conv_bn_relu(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class NSSTEncoder(nn.Module):
    """
    Lightweight CNN encoder for NSST inputs.
    Produces three stages aligned with the first three RGB backbone stages.
    Stage1: stride 4 (to match RGB stride 4)
    Stage2: stride 8 (to match RGB stride 8)
    Stage3: stride 16 (to match RGB stride 16)
    """

    def __init__(self, in_channels: int = 27, base_channels: int = 48):
        super().__init__()
        self.in_channels = in_channels
        # Align with VMamba channels: [96, 192, 384]
        # Use base_channels=48 to get c1=96, c2=192, c3=384
        c1, c2, c3 = base_channels * 2, base_channels * 4, base_channels * 8
        # Stage 1: downsample 4x (stride 2 twice)
        self.stage1 = nn.Sequential(
            conv_bn_relu(in_channels, c1, stride=2),
            conv_bn_relu(c1, c1, stride=2),
        )
        # Stage 2: downsample 2x more (total 8x)
        self.stage2 = nn.Sequential(
            conv_bn_relu(c1, c2, stride=2),
            conv_bn_relu(c2, c2),
        )
        # Stage 3: downsample 2x more (total 16x)
        self.stage3 = nn.Sequential(
            conv_bn_relu(c2, c3, stride=2),
            conv_bn_relu(c3, c3),
        )
        self.out_channels: List[int] = [c1, c2, c3]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        return [s1, s2, s3]


__all__ = ["NSSTEncoder"]
