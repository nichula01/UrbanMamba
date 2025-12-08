import logging
from typing import List, Optional

import torch
import torch.nn as nn

try:
    import timm
except ImportError as exc:  # pragma: no cover - dependency should exist
    raise ImportError("timm is required for the RGB encoder") from exc

# Try to import VMamba
try:
    import sys
    import os
    vmamba_path = os.path.join(os.path.dirname(__file__), '..', 'Vmamba', 'VMamba')
    if vmamba_path not in sys.path:
        sys.path.insert(0, vmamba_path)
    from vmamba import VSSM
    VMAMBA_AVAILABLE = True
except ImportError:
    VMAMBA_AVAILABLE = False
    VSSM = None


def _create_backbone(name: str, pretrained: bool, in_chans: int):
    """
    Build a timm backbone with feature extraction.
    Designed to host VMamba-small (vssm/vmamba variants) or any timm feature backbone.
    """
    # Check if it's a vmamba/vssm model and VMamba is available
    if VMAMBA_AVAILABLE and ('vmamba' in name.lower() or 'vssm' in name.lower()):
        return _create_vmamba_backbone(name, pretrained, in_chans)
    
    try:
        return timm.create_model(
            name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            in_chans=in_chans,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to create backbone '{name}'. Ensure VMamba small weights are installed or "
            f"use a timm backbone name."
        ) from exc


def _create_vmamba_backbone(name: str, pretrained: bool, in_chans: int):
    """Create a VMamba backbone with feature extraction compatibility."""
    # Map variant names to VSSM configurations
    variant = name.lower().replace('vmamba_', '').replace('vssm_', '')
    
    # Use v05 forward_type which doesn't require special CUDA kernels
    if variant == 'tiny':
        model = VSSM(depths=[2, 2, 5, 2], dims=[96, 192, 384, 768], drop_path_rate=0.2, forward_type="v05")
    elif variant == 'small':
        model = VSSM(depths=[2, 2, 27, 2], dims=[96, 192, 384, 768], drop_path_rate=0.3, forward_type="v05")
    elif variant == 'base':
        model = VSSM(depths=[2, 2, 27, 2], dims=[128, 256, 512, 1024], drop_path_rate=0.5, forward_type="v05")
    else:
        raise ValueError(f"Unsupported VMamba variant: {variant}")
    
    if pretrained:
        # Try to load pretrained weights
        try:
            checkpoint_path = f"/userhomes/keshawa17/.cache/torch/hub/checkpoints/vssm_{variant}_0229_ckpt_epoch_222.pth"
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                model.load_state_dict(checkpoint['model'], strict=False)
                logging.info(f"Loaded pretrained VMamba {variant} weights")
        except Exception as e:
            logging.warning(f"Could not load pretrained weights for VMamba {variant}: {e}")
    
    # Wrap to make it compatible with timm's features_only interface
    return VSSMFeatureWrapper(model)


class VSSMFeatureWrapper(nn.Module):
    """Wrapper to make VSSM compatible with timm's features_only interface."""
    
    def __init__(self, vssm_model):
        super().__init__()
        self.model = vssm_model
        # VSSM outputs features at 4 stages with these channels
        self.out_channels = [vssm_model.dims[i] for i in range(4)]
        
        # Create a mock feature_info for compatibility
        class FeatureInfo:
            def __init__(self, channels):
                self._channels = channels
            def channels(self):
                return self._channels
        
        self.feature_info = FeatureInfo(self.out_channels)
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract multi-scale features from VSSM model"""
        features = []
        
        # Apply patch embedding
        x = self.model.patch_embed(x)
        if self.model.pos_embed is not None:
            pos_embed = self.model.pos_embed.permute(0, 2, 3, 1) if not self.model.channel_first else self.model.pos_embed
            x = x + pos_embed
        
        # Extract features from each stage
        for i, layer in enumerate(self.model.layers):
            # Each layer is nn.Sequential with 'blocks' and 'downsample'
            x = layer.blocks(x)  # Apply blocks without downsampling
            
            # VSSM with channel_first=True outputs [B, H, W, C], need to convert to [B, C, H, W]
            if not self.model.channel_first:
                feat = x.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
            else:
                feat = x
            features.append(feat)
            
            x = layer.downsample(x)  # Downsample for next stage
        
        return features


class RGBEncoder(nn.Module):
    """Wrapper around a timm/VMamba backbone exposing multi-scale feature maps."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = True,
        in_chans: int = 3,
    ):
        super().__init__()
        self.backbone = _create_backbone(backbone_name, pretrained=pretrained, in_chans=in_chans)
        self.out_channels: List[int] = list(self.backbone.feature_info.channels())
        if len(self.out_channels) < 4:
            raise ValueError("Backbone must provide at least 4 feature stages for UPerNet.")

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self.backbone(x)


def resolve_vmamba_name(family: str, variant: str, explicit_name: Optional[str] = None) -> str:
    if explicit_name:
        return explicit_name
    family = family.lower()
    variant = variant.lower()
    allowed_variants = {"tiny", "small", "base"}
    if variant not in allowed_variants:
        raise ValueError(f"Unsupported VMamba variant '{variant}'. Choose from {allowed_variants}.")
    
    # Check if VMamba is available and user wants vmamba/vssm family
    if VMAMBA_AVAILABLE and family in ['vmamba', 'vssm']:
        candidate = f"{family}_{variant}"
        logging.info(f"Using VMamba model: {candidate}")
        return candidate
    
    # Otherwise check timm models
    candidate = f"{family}_{variant}"
    available = {m.lower() for m in timm.list_models()}
    if candidate.lower() in available:
        return candidate
    fallback = f"mambaout_{variant}"
    if fallback in available:
        logging.warning("Requested backbone '%s' not available; falling back to '%s'", candidate, fallback)
        return fallback
    raise RuntimeError(f"No backbone found for candidate '{candidate}' or fallback '{fallback}'.")


def build_rgb_encoder(name: str, pretrained: bool = True) -> RGBEncoder:
    return RGBEncoder(backbone_name=name, pretrained=pretrained)


__all__ = ["RGBEncoder", "build_rgb_encoder"]
