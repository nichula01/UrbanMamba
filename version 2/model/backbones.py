import logging
import os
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
    vmamba_path = os.path.join(os.path.dirname(__file__), '..', 'Vmamba', 'VMamba')
    if vmamba_path not in sys.path:
        sys.path.insert(0, vmamba_path)
    from vmamba import VSSM
    VMAMBA_AVAILABLE = True
except ImportError:
    VMAMBA_AVAILABLE = False
    VSSM = None

logger = logging.getLogger(__name__)


def _load_vmamba_checkpoint(
    model: nn.Module,
    variant: str,
    ckpt_path: Optional[str],
    strict_pretrained: bool,
) -> None:
    if not ckpt_path:
        msg = f"VMamba pretrained is enabled but no checkpoint path was provided for variant '{variant}'. Skipping load."
        if strict_pretrained:
            raise FileNotFoundError(msg)
        logger.warning(msg)
        return

    if not os.path.exists(ckpt_path):
        msg = f"VMamba checkpoint '{ckpt_path}' not found for variant '{variant}'."
        if strict_pretrained:
            raise FileNotFoundError(msg)
        logger.warning(msg + " Proceeding without loading weights.")
        return

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    load_result = model.load_state_dict(state_dict, strict=False)
    missing, unexpected = len(load_result.missing_keys), len(load_result.unexpected_keys)
    strict_used = False
    if strict_pretrained:
        if missing or unexpected:
            raise RuntimeError(
                f"Strict VMamba preload requested but state_dict mismatch: missing={missing}, unexpected={unexpected}"
            )
        # Re-load strictly to ensure no silent issues
        model.load_state_dict(state_dict, strict=True)
        strict_used = True
    logger.info(
        "Loaded pretrained VMamba weights from %s (strict=%s, missing=%d, unexpected=%d)",
        ckpt_path,
        strict_used,
        missing,
        unexpected,
    )


def _create_backbone(
    name: str,
    pretrained: bool,
    in_chans: int,
    pretrained_ckpt_path: Optional[str] = None,
    strict_pretrained: bool = False,
):
    """
    Build a timm backbone with feature extraction.
    Designed to host VMamba-small (vssm/vmamba variants) or any timm feature backbone.
    """
    # Check if it's a vmamba/vssm model and VMamba is available
    if VMAMBA_AVAILABLE and ('vmamba' in name.lower() or 'vssm' in name.lower()):
        return _create_vmamba_backbone(
            name=name,
            pretrained=pretrained,
            in_chans=in_chans,
            pretrained_ckpt_path=pretrained_ckpt_path,
            strict_pretrained=strict_pretrained,
        )
    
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


def _create_vmamba_backbone(
    name: str,
    pretrained: bool,
    in_chans: int,
    pretrained_ckpt_path: Optional[str] = None,
    strict_pretrained: bool = False,
):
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
        try:
            _load_vmamba_checkpoint(
                model=model,
                variant=variant,
                ckpt_path=pretrained_ckpt_path,
                strict_pretrained=strict_pretrained,
            )
        except Exception as e:
            logger.warning(f"Could not load pretrained weights for VMamba {variant}: {e}")
    
    # Wrap to make it compatible with timm's features_only interface
    return VSSMFeatureWrapper(model)


class VSSMFeatureWrapper(nn.Module):
    """Wrapper to make VSSM compatible with timm's features_only interface."""
    
    def __init__(self, vssm_model):
        super().__init__()
        self.model = vssm_model
        self.logger = logging.getLogger(__name__)
        self._debug_enabled = self.logger.isEnabledFor(logging.DEBUG)
        # VSSM outputs features at 4 stages with these channels
        self.out_channels = [vssm_model.dims[i] for i in range(4)]
        
        # Create a mock feature_info for compatibility
        class FeatureInfo:
            def __init__(self, channels):
                self._channels = channels
            def channels(self):
                return self._channels
        
        self.feature_info = FeatureInfo(self.out_channels)
    
    def _validate_features(self, features: List[torch.Tensor]) -> None:
        shapes = [list(f.shape) for f in features]
        if len(features) != len(self.out_channels):
            raise ValueError(
                f"Expected {len(self.out_channels)} feature maps from VMamba, got {len(features)}. Shapes: {shapes}"
            )

        prev_h, prev_w = None, None
        for idx, (feat, expected_c) in enumerate(zip(features, self.out_channels)):
            if feat.dim() != 4:
                raise ValueError(f"VMamba feature at stage {idx} is not 4D, got shape {list(feat.shape)}")
            b, c, h, w = feat.shape
            if c != expected_c:
                raise ValueError(
                    f"VMamba feature at stage {idx} has channels {c}, expected {expected_c}. Shapes: {shapes}"
                )
            if idx > 0:
                if h >= prev_h or w >= prev_w:
                    raise ValueError(
                        f"VMamba feature spatial sizes must decrease each stage; got {prev_h}x{prev_w} -> {h}x{w}. "
                        f"All shapes: {shapes}"
                    )
                ratio_h = prev_h / h
                ratio_w = prev_w / w
                if not (1.8 <= ratio_h <= 2.2) or not (1.8 <= ratio_w <= 2.2):
                    raise ValueError(
                        f"VMamba spatial downsample ratio should be ~2x per stage (h {ratio_h:.2f}, w {ratio_w:.2f}). "
                        f"Shapes: {shapes}"
                    )
            prev_h, prev_w = h, w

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

        self._validate_features(features)
        if self._debug_enabled:
            self.logger.debug("VMamba feature shapes: %s", [list(f.shape) for f in features])
        return features


class RGBEncoder(nn.Module):
    """Wrapper around a timm/VMamba backbone exposing multi-scale feature maps."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = True,
        in_chans: int = 3,
        pretrained_ckpt_path: Optional[str] = None,
        strict_pretrained: bool = False,
    ):
        super().__init__()
        self.backbone = _create_backbone(
            backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            pretrained_ckpt_path=pretrained_ckpt_path,
            strict_pretrained=strict_pretrained,
        )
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


def build_rgb_encoder(
    name: str,
    pretrained: bool = True,
    pretrained_ckpt_path: Optional[str] = None,
    strict_pretrained: bool = False,
) -> RGBEncoder:
    return RGBEncoder(
        backbone_name=name,
        pretrained=pretrained,
        pretrained_ckpt_path=pretrained_ckpt_path,
        strict_pretrained=strict_pretrained,
    )


__all__ = ["RGBEncoder", "build_rgb_encoder"]
