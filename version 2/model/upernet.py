from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class PyramidPooling(nn.Module):
    """PPM block as in UPerNet."""

    def __init__(self, in_channels: int, out_channels: int, bins: Sequence[int] = (1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(pool_size),
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for pool_size in bins
            ]
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels + len(bins) * out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        ppm_outs = [x]
        for stage in self.stages:
            ppm_out = stage(x)
            ppm_out = F.interpolate(ppm_out, size=(h, w), mode="bilinear", align_corners=False)
            ppm_outs.append(ppm_out)
        ppm_cat = torch.cat(ppm_outs, dim=1)
        return self.bottleneck(ppm_cat)


class UPerHead(nn.Module):
    """
    UPerNet decoder adapted for dual-encoder features.
    Expects four inputs: fused s1, fused s2, fused s3, rgb s4.
    """

    def __init__(self, in_channels: List[int], channels: int, num_classes: int):
        super().__init__()
        assert len(in_channels) == 4, "UPerHead expects four feature maps"
        self.ppm = PyramidPooling(in_channels[-1], channels)
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(in_c, channels, kernel_size=1) for in_c in in_channels[:-1]]
        )
        self.fpn_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                )
                for _ in in_channels[:-1]
            ]
        )
        self.fpn_bottleneck = nn.Sequential(
            nn.Conv2d(channels * len(in_channels), channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        assert len(inputs) == 4, "UPerHead requires 4 feature levels"
        laterals = [l_conv(x) for l_conv, x in zip(self.lateral_convs, inputs[:-1])]
        ppm_out = self.ppm(inputs[-1])

        fpn_features: List[torch.Tensor] = [None] * len(inputs)  # type: ignore
        fpn_features[-1] = ppm_out
        prev = ppm_out
        for i in reversed(range(len(laterals))):
            lateral = laterals[i]
            prev = F.interpolate(prev, size=lateral.shape[2:], mode="bilinear", align_corners=False) + lateral
            fpn_features[i] = self.fpn_convs[i](prev)

        target_size = fpn_features[0].shape[2:]
        outs = [
            F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False) if i > 0 else feat
            for i, feat in enumerate(fpn_features)
        ]
        fusion = torch.cat(outs, dim=1)
        fusion = self.fpn_bottleneck(fusion)
        logits = self.classifier(fusion)
        return logits


__all__ = ["PyramidPooling", "UPerHead"]
