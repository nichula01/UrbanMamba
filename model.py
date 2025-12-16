"""
NSST-Mamba Model Assembly
=========================
Complete NSSTMamba segmentation model combining:
- RGBEncoder (VMamba-Small)
- FreqEncoder (SKConv CNN)
- BiDirectionalCrossScanFusion (Multi-stage)
- HyperMambaDecoder (U-Net with deep supervision)

Critical: Modality Gap Fix via LayerNorm2d before fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any

from config import Config
from parts import LayerNorm2d, BiDirectionalCrossScanFusion
from encoders import RGBEncoder, FreqEncoder
from decoder import HyperMambaDecoder


class NSSTMamba(nn.Module):
    """
    NSST-Mamba Semantic Segmentation Model.
    
    Dual-encoder architecture combining:
    - VMamba-Small for RGB spatial features
    - SKConv CNN for NSST frequency features
    - Multi-scale bi-directional fusion
    - Hyper-Mamba decoder with deep supervision
    
    Key Innovation: Modality Gap Fix
    - Apply LayerNorm2d to both RGB and Frequency features before fusion
    - This normalizes feature distributions, enabling stable training
    """
    
    def __init__(
        self,
        num_classes: int = 7,
        nsst_channels: int = 27,
        encoder_dims: Tuple[int, ...] = (96, 192, 384, 768),
        decoder_channels: int = 256,
        drop_path_rate: float = 0.3,
        pretrained_rgb: bool = True,
        weights_path: Optional[str] = None
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.encoder_dims = encoder_dims
        
        # ============== Encoders ==============
        # RGB Encoder (VMamba-Small)
        self.rgb_encoder = RGBEncoder(
            depths=(2, 2, 27, 2),
            dims=encoder_dims,
            drop_path_rate=drop_path_rate,
            pretrained=pretrained_rgb,
            weights_path=weights_path
        )
        
        # Frequency Encoder (SKConv CNN)
        self.freq_encoder = FreqEncoder(
            in_channels=nsst_channels,
            dims=encoder_dims,
            blocks_per_stage=(2, 2, 4, 2)
        )
        
        # ============== Modality Gap Fix ==============
        # LayerNorm2d for each stage to normalize feature distributions
        self.rgb_norms = nn.ModuleList([
            LayerNorm2d(dim) for dim in encoder_dims
        ])
        self.freq_norms = nn.ModuleList([
            LayerNorm2d(dim) for dim in encoder_dims
        ])
        
        # ============== Multi-Scale Fusion ==============
        # Bi-directional cross-scan fusion at each stage
        self.fusion_modules = nn.ModuleList([
            BiDirectionalCrossScanFusion(
                rgb_channels=dim,
                freq_channels=dim,
                out_channels=dim,
                d_state=16,
                expand_ratio=2.0
            )
            for dim in encoder_dims
        ])
        
        # ============== Decoder ==============
        self.decoder = HyperMambaDecoder(
            encoder_channels=encoder_dims,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            use_ppm=True
        )
        
        self._init_fusion_weights()
    
    def _init_fusion_weights(self):
        """Initialize fusion module weights."""
        for module in self.fusion_modules:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        rgb: torch.Tensor,
        nsst: torch.Tensor,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with modality gap fix.
        
        Args:
            rgb: (N, 3, H, W) RGB input
            nsst: (N, 27, H, W) NSST frequency features
            return_features: If True, also return intermediate features
        
        Returns:
            main_out: (N, num_classes, H, W) Main segmentation output
            aux1: (N, num_classes, H, W) Auxiliary output 1 (1/2 scale supervision)
            aux2: (N, num_classes, H, W) Auxiliary output 2 (1/4 scale supervision)
        """
        # Get target size for output
        target_size = rgb.shape[2:]
        
        # ============== Encode ==============
        # RGB features: [1/4, 1/8, 1/16, 1/32]
        rgb_features = self.rgb_encoder(rgb)
        
        # Frequency features: [1/4, 1/8, 1/16, 1/32]
        freq_features = self.freq_encoder(nsst)
        
        # ============== Modality Gap Fix ==============
        # Apply LayerNorm2d to normalize feature distributions before fusion
        rgb_normed = [
            norm(feat) for norm, feat in zip(self.rgb_norms, rgb_features)
        ]
        freq_normed = [
            norm(feat) for norm, feat in zip(self.freq_norms, freq_features)
        ]
        
        # ============== Multi-Scale Fusion ==============
        # Fuse RGB and Frequency features at each scale
        fused_features = []
        for i, (rgb_f, freq_f, fusion) in enumerate(zip(rgb_normed, freq_normed, self.fusion_modules)):
            fused = fusion(rgb_f, freq_f)
            fused_features.append(fused)
        
        # ============== Decode ==============
        # Pass fused features through decoder
        # Note: We pass fused features as both rgb and freq since they're already combined
        main_out, aux1, aux2 = self.decoder(
            fused_features,
            freq_normed,  # Also pass normalized freq for gated skips
            target_size=target_size
        )
        
        if return_features:
            return main_out, aux1, aux2, {
                'rgb_features': rgb_features,
                'freq_features': freq_features,
                'fused_features': fused_features
            }
        
        return main_out, aux1, aux2
    
    def get_param_groups(
        self,
        lr_backbone: float = 6e-5,
        lr_head: float = 3e-4,
        weight_decay: float = 0.05
    ) -> List[Dict[str, Any]]:
        """
        Get parameter groups with differential learning rates.
        
        Args:
            lr_backbone: Learning rate for VMamba backbone
            lr_head: Learning rate for other components
            weight_decay: Weight decay
        
        Returns:
            List of parameter group dicts for optimizer
        """
        # Backbone parameters (VMamba)
        backbone_params = []
        backbone_params_no_decay = []
        
        # Head parameters (Freq encoder, fusion, decoder)
        head_params = []
        head_params_no_decay = []
        
        # Parameters that shouldn't have weight decay
        no_decay_keywords = ['bias', 'bn', 'norm', 'ln']
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            
            # Check if it's a backbone parameter
            is_backbone = 'rgb_encoder.backbone' in name
            
            # Check if it should have weight decay
            has_decay = not any(kw in name.lower() for kw in no_decay_keywords)
            
            if is_backbone:
                if has_decay:
                    backbone_params.append(param)
                else:
                    backbone_params_no_decay.append(param)
            else:
                if has_decay:
                    head_params.append(param)
                else:
                    head_params_no_decay.append(param)
        
        param_groups = [
            {'params': backbone_params, 'lr': lr_backbone, 'weight_decay': weight_decay, 'name': 'backbone'},
            {'params': backbone_params_no_decay, 'lr': lr_backbone, 'weight_decay': 0.0, 'name': 'backbone_no_decay'},
            {'params': head_params, 'lr': lr_head, 'weight_decay': weight_decay, 'name': 'head'},
            {'params': head_params_no_decay, 'lr': lr_head, 'weight_decay': 0.0, 'name': 'head_no_decay'},
        ]
        
        # Remove empty groups
        param_groups = [g for g in param_groups if len(g['params']) > 0]
        
        return param_groups
    
    def load_pretrained_rgb(self, weights_path: str) -> None:
        """Load pretrained weights for RGB encoder."""
        self.rgb_encoder.load_pretrained_weights(weights_path)
    
    @torch.no_grad()
    def inference(
        self,
        rgb: torch.Tensor,
        nsst: torch.Tensor,
        flip_tta: bool = False
    ) -> torch.Tensor:
        """
        Inference with optional test-time augmentation.
        
        Args:
            rgb: (N, 3, H, W) RGB input
            nsst: (N, 27, H, W) NSST features
            flip_tta: If True, use horizontal flip TTA
        
        Returns:
            (N, num_classes, H, W) Averaged predictions
        """
        self.eval()
        
        # Forward pass
        main_out, _, _ = self.forward(rgb, nsst)
        
        if flip_tta:
            # Horizontal flip
            rgb_flip = torch.flip(rgb, dims=[-1])
            nsst_flip = torch.flip(nsst, dims=[-1])
            main_flip, _, _ = self.forward(rgb_flip, nsst_flip)
            main_flip = torch.flip(main_flip, dims=[-1])
            
            # Average
            main_out = (main_out + main_flip) / 2
        
        return main_out


def build_model(cfg: Config) -> NSSTMamba:
    """Build NSST-Mamba model from config."""
    model = NSSTMamba(
        num_classes=cfg.NUM_CLASSES,
        nsst_channels=cfg.NSST_CHANNELS,
        encoder_dims=cfg.VMAMBA_DIMS,
        decoder_channels=cfg.DECODER_CHANNELS,
        drop_path_rate=cfg.VMAMBA_DROP_PATH,
        pretrained_rgb=True,
        weights_path=cfg.WEIGHTS_PATH
    )
    return model


if __name__ == "__main__":
    # Test model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")
    
    # Create model
    print("\nBuilding NSSTMamba model...")
    model = NSSTMamba(
        num_classes=7,
        nsst_channels=27,
        encoder_dims=(96, 192, 384, 768),
        decoder_channels=256,
        pretrained_rgb=False  # Skip pretrained for test
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    rgb = torch.randn(2, 3, 640, 640).to(device)
    nsst = torch.randn(2, 27, 640, 640).to(device)
    
    with torch.cuda.amp.autocast(enabled=True):
        main_out, aux1, aux2 = model(rgb, nsst)
    
    print(f"RGB input: {rgb.shape}")
    print(f"NSST input: {nsst.shape}")
    print(f"Main output: {main_out.shape}")
    print(f"Aux1 output: {aux1.shape}")
    print(f"Aux2 output: {aux2.shape}")
    
    # Test parameter groups
    print("\nTesting parameter groups...")
    param_groups = model.get_param_groups(lr_backbone=6e-5, lr_head=3e-4)
    for group in param_groups:
        num_params = sum(p.numel() for p in group['params'])
        print(f"  {group['name']}: {num_params:,} params, lr={group['lr']}, wd={group['weight_decay']}")
    
    # Memory usage
    if device.type == 'cuda':
        print(f"\nGPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB allocated")
        print(f"GPU Memory: {torch.cuda.memory_reserved() / 1024**3:.2f} GB reserved")
    
    print("\nAll tests passed!")
