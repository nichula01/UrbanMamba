from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.backbones import build_rgb_encoder, resolve_vmamba_name
from model.fusion import build_fusion_modules
from model.nsst_encoder import NSSTEncoder
from model.upernet import UPerHead


class DualEncoderSegModel(nn.Module):
    """
    Dual-encoder semantic segmentation model with stage-wise fusion and UPerNet decoder.
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str,
        vmamba_family: str = "mambaout",
        vmamba_variant: str = "small",
        fusion_type: str = "gated",
        pretrained: bool = True,
        nsst_channels: int = 27,
        decoder_channels: int = 256,
    ):
        super().__init__()
        resolved_name = resolve_vmamba_name(vmamba_family, vmamba_variant, explicit_name=backbone_name)
        self.rgb_encoder = build_rgb_encoder(name=resolved_name, pretrained=pretrained)
        self.nsst_encoder = NSSTEncoder(in_channels=nsst_channels)

        self.fusion_modules = build_fusion_modules(
            fusion_type=fusion_type,
            rgb_channels=self.rgb_encoder.out_channels[:3],
            nsst_channels=self.nsst_encoder.out_channels,
        )

        decoder_in_channels: List[int] = [
            self.rgb_encoder.out_channels[0],
            self.rgb_encoder.out_channels[1],
            self.rgb_encoder.out_channels[2],
            self.rgb_encoder.out_channels[3],
        ]
        self.decoder = UPerHead(in_channels=decoder_in_channels, channels=decoder_channels, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, nsst: torch.Tensor) -> torch.Tensor:
        rgb_feats = self.rgb_encoder(rgb)
        nsst_feats = self.nsst_encoder(nsst)
        
        # Debug: print feature shapes
        if not hasattr(self, '_debug_printed'):
            print(f"DEBUG: RGB feature shapes: {[f.shape for f in rgb_feats]}")
            print(f"DEBUG: NSST feature shapes: {[f.shape for f in nsst_feats]}")
            self._debug_printed = True

        fused: List[torch.Tensor] = []
        for idx, fusion in enumerate(self.fusion_modules):
            fused.append(fusion(rgb_feats[idx], nsst_feats[idx]))

        features = fused + [rgb_feats[3]]
        logits = self.decoder(features)
        logits = F.interpolate(logits, size=rgb.shape[2:], mode="bilinear", align_corners=False)
        return logits


__all__ = ["DualEncoderSegModel"]
