"""
NSST-Mamba Configuration
========================
Production-grade configuration for semantic segmentation on LOVEDA dataset.
Target: >60% mIoU on LOVEDA with Quadro GV100 (32GB).
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import os


@dataclass
class Config:
    """Master configuration for NSST-Mamba training."""
    
    # ============== Paths ==============
    DATA_ROOT: str = "/storage2/ChangeDetection/Datasets/Loveda"
    WEIGHTS_PATH: str = "/storage2/ChangeDetection/NSST-mamba/NSST_Mamba_v2/Vmamba_weights/vssmsmall_dp03_ckpt_epoch_238.pth"
    OUTPUT_DIR: str = "/storage2/ChangeDetection/NSST-mamba/NSST_Mamba_v2/outputs"
    VMAMBA_PATH: str = "/storage2/ChangeDetection/NSST-mamba/NSST_Mamba_v2/VMamba"
    
    # Train/Val paths (relative to DATA_ROOT)
    TRAIN_IMG_DIR: List[str] = field(default_factory=lambda: [
        "Train/Train/Urban/images_png",
        "Train/Train/Rural/images_png"
    ])
    TRAIN_NSST_DIR: List[str] = field(default_factory=lambda: [
        "NSST_27ch/Train/Urban/images_png",
        "NSST_27ch/Train/Rural/images_png"
    ])
    TRAIN_MASK_DIR: List[str] = field(default_factory=lambda: [
        "Train/Train/Urban/masks_png",
        "Train/Train/Rural/masks_png"
    ])
    
    VAL_IMG_DIR: List[str] = field(default_factory=lambda: [
        "Val/Val/Urban/images_png",
        "Val/Val/Rural/images_png"
    ])
    VAL_NSST_DIR: List[str] = field(default_factory=lambda: [
        "NSST_27ch/Val/Urban/images_png",
        "NSST_27ch/Val/Rural/images_png"
    ])
    VAL_MASK_DIR: List[str] = field(default_factory=lambda: [
        "Val/Val/Urban/masks_png",
        "Val/Val/Rural/masks_png"
    ])
    
    # ============== Training ==============
    BATCH_SIZE: int = 4  # Reduced for memory efficiency (can increase if more VRAM available)
    CROP_SIZE: int = 640  # Random crop size during training
    MAX_ITERS: int = 80000  # Total training iterations
    VAL_INTERVAL: int = 2000  # Validate every N iterations
    CHECKPOINT_INTERVAL: int = 5000  # Save checkpoint every N iterations
    NUM_WORKERS: int = 8  # DataLoader workers
    
    # ============== Model ==============
    NUM_CLASSES: int = 7  # LOVEDA: Background, Building, Road, Water, Barren, Forest, Agricultural
    NSST_CHANNELS: int = 27  # NSST frequency subbands
    IGNORE_INDEX: int = 255  # Label to ignore in loss computation
    
    # VMamba-Small architecture
    VMAMBA_DEPTHS: Tuple[int, ...] = (2, 2, 27, 2)
    VMAMBA_DIMS: Tuple[int, ...] = (96, 192, 384, 768)
    VMAMBA_DROP_PATH: float = 0.3
    
    # Decoder
    DECODER_CHANNELS: int = 256
    
    # ============== Optimization ==============
    LR_BACKBONE: float = 6e-5  # VMamba backbone learning rate
    LR_HEAD: float = 3e-4  # Decoder and other components learning rate
    WEIGHT_DECAY: float = 0.05
    WARMUP_ITERS: int = 1500
    WARMUP_RATIO: float = 0.1
    POLY_POWER: float = 0.9  # Polynomial LR decay power
    
    # Mixed Precision
    USE_AMP: bool = True
    
    # Gradient clipping
    GRAD_CLIP: float = 1.0
    
    # ============== Loss Weights ==============
    LOVASZ_WEIGHT: float = 1.0
    FOCAL_WEIGHT: float = 1.0
    BOUNDARY_WEIGHT: float = 0.5
    AUX_WEIGHT: float = 0.4  # Weight for auxiliary outputs
    
    # Focal Loss
    FOCAL_GAMMA: float = 2.0
    FOCAL_ALPHA: float = 0.25
    
    # ============== Data Augmentation ==============
    HORIZONTAL_FLIP_PROB: float = 0.5
    VERTICAL_FLIP_PROB: float = 0.5
    ROTATE_90_PROB: float = 0.5
    COLOR_JITTER: bool = True
    
    # ============== Normalization ==============
    # ImageNet stats for RGB
    RGB_MEAN: Tuple[float, ...] = (0.485, 0.456, 0.406)
    RGB_STD: Tuple[float, ...] = (0.229, 0.224, 0.225)
    
    # NSST standardization (pre-computed global stats)
    NSST_MEAN: float = 0.0
    NSST_STD: float = 1.0
    
    # ============== Class Names ==============
    CLASS_NAMES: Tuple[str, ...] = (
        "Background",
        "Building", 
        "Road",
        "Water",
        "Barren",
        "Forest",
        "Agricultural"
    )
    
    # ============== Device ==============
    DEVICE: str = "cuda"
    GPU_ID: int = 1  # Use GPU 1
    
    # ============== Logging ==============
    LOG_INTERVAL: int = 50
    TENSORBOARD: bool = True
    
    def __post_init__(self):
        """Create output directories."""
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(os.path.join(self.OUTPUT_DIR, "checkpoints"), exist_ok=True)
        os.makedirs(os.path.join(self.OUTPUT_DIR, "logs"), exist_ok=True)
        os.makedirs(os.path.join(self.OUTPUT_DIR, "tensorboard"), exist_ok=True)
        os.makedirs(os.path.join(self.OUTPUT_DIR, "val_preds"), exist_ok=True)
    
    def get_full_path(self, relative_path: str) -> str:
        """Get full path from relative path."""
        return os.path.join(self.DATA_ROOT, relative_path)
    
    def get_train_paths(self):
        """Get full training paths."""
        return (
            [self.get_full_path(p) for p in self.TRAIN_IMG_DIR],
            [self.get_full_path(p) for p in self.TRAIN_NSST_DIR],
            [self.get_full_path(p) for p in self.TRAIN_MASK_DIR]
        )
    
    def get_val_paths(self):
        """Get full validation paths."""
        return (
            [self.get_full_path(p) for p in self.VAL_IMG_DIR],
            [self.get_full_path(p) for p in self.VAL_NSST_DIR],
            [self.get_full_path(p) for p in self.VAL_MASK_DIR]
        )


# Global config instance
cfg = Config()


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 60)
    print("NSST-Mamba Configuration")
    print("=" * 60)
    print(f"Data Root: {cfg.DATA_ROOT}")
    print(f"Output Dir: {cfg.OUTPUT_DIR}")
    print(f"Batch Size: {cfg.BATCH_SIZE}")
    print(f"Crop Size: {cfg.CROP_SIZE}")
    print(f"Max Iterations: {cfg.MAX_ITERS}")
    print(f"Num Classes: {cfg.NUM_CLASSES}")
    print(f"NSST Channels: {cfg.NSST_CHANNELS}")
    print(f"LR Backbone: {cfg.LR_BACKBONE}")
    print(f"LR Head: {cfg.LR_HEAD}")
    print(f"Use AMP: {cfg.USE_AMP}")
    print("=" * 60)
