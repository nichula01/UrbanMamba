from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextureAwareFusion(nn.Module):
    """
    Channel attention that combines average pooling with variance pooling from the NSST branch
    to emphasize textured frequency responses.
    """

    def __init__(self, rgb_ch: int, nsst_ch: int, reduction: int = 4):
        super().__init__()
        concat_ch = rgb_ch + nsst_ch
        stats_ch = rgb_ch + 2 * nsst_ch  # rgb avg + nsst avg + nsst var
        reduced = max(stats_ch // reduction, 4)
        self.rgb_ch = rgb_ch
        self.nsst_ch = nsst_ch

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.attn = nn.Sequential(
            nn.Conv2d(stats_ch, reduced, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, concat_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.dw = nn.Conv2d(concat_ch, concat_ch, kernel_size=3, padding=1, groups=concat_ch, bias=False)
        self.pw = nn.Conv2d(concat_ch, rgb_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(rgb_ch)

    def forward(self, rgb: torch.Tensor, nsst: torch.Tensor) -> torch.Tensor:
        if rgb.shape[2:] != nsst.shape[2:]:
            nsst = F.interpolate(nsst, size=rgb.shape[2:], mode="bilinear", align_corners=False)

        rgb_avg = self.avg_pool(rgb)
        nsst_avg = self.avg_pool(nsst)
        nsst_var = torch.var(nsst, dim=(2, 3), keepdim=True, unbiased=False)
        stats = torch.cat([rgb_avg, nsst_avg, nsst_var], dim=1)

        fused = torch.cat([rgb, nsst], dim=1)
        attn = self.attn(stats)
        fused = fused * attn
        fused = self.dw(fused)
        fused = self.pw(fused)
        fused = self.bn(fused)
        return fused


class ConcatProjectFusion(nn.Module):
    def __init__(self, rgb_ch: int, nsst_ch: int):
        super().__init__()
        concat_ch = rgb_ch + nsst_ch
        self.proj = nn.Sequential(
            nn.Conv2d(concat_ch, rgb_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(rgb_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, rgb: torch.Tensor, nsst: torch.Tensor) -> torch.Tensor:
        # Match spatial dimensions if needed
        if rgb.shape[2:] != nsst.shape[2:]:
            nsst = torch.nn.functional.interpolate(nsst, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([rgb, nsst], dim=1)
        return self.proj(x)


class AddFusion(nn.Module):
    def __init__(self, rgb_ch: int, nsst_ch: int):
        super().__init__()
        self.align = nn.Identity() if rgb_ch == nsst_ch else nn.Conv2d(nsst_ch, rgb_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(rgb_ch)

    def forward(self, rgb: torch.Tensor, nsst: torch.Tensor) -> torch.Tensor:
        nsst_aligned = self.align(nsst)
        # Match spatial dimensions if needed
        if rgb.shape[2:] != nsst_aligned.shape[2:]:
            nsst_aligned = torch.nn.functional.interpolate(nsst_aligned, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        x = rgb + nsst_aligned
        return self.bn(x)


def build_fusion_modules(
    fusion_type: str,
    rgb_channels: List[int],
    nsst_channels: List[int],
) -> nn.ModuleList:
    fusion_type = fusion_type.lower()
    modules: List[nn.Module] = []
    for r_ch, n_ch in zip(rgb_channels, nsst_channels):
        if fusion_type in {"gated", "texture", "texture_aware"}:
            modules.append(TextureAwareFusion(r_ch, n_ch))
        elif fusion_type == "concat_proj":
            modules.append(ConcatProjectFusion(r_ch, n_ch))
        elif fusion_type == "add":
            modules.append(AddFusion(r_ch, n_ch))
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    return nn.ModuleList(modules)


__all__ = [
    "TextureAwareFusion",
    "ConcatProjectFusion",
    "AddFusion",
    "build_fusion_modules",
]
