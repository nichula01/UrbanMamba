"""
NSST-Mamba Dataset
==================
LovedaDataset with synchronized augmentations for RGB and NSST features.
Uses albumentations for consistent spatial transforms.
"""

import os
import glob
from typing import Dict, List, Optional, Tuple, Callable, Any
import numpy as np
from PIL import Image
import cv2

import torch
from torch.utils.data import Dataset, DataLoader

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATIONS = True
except ImportError:
    HAS_ALBUMENTATIONS = False
    print("Warning: albumentations not installed. Using basic transforms.")

from config import Config


class LovedaDataset(Dataset):
    """
    LOVEDA Dataset with paired RGB, NSST, and Mask loading.
    
    Features:
    - Synchronized augmentations (RGB and NSST get same spatial transforms)
    - Pre-computed NSST features loaded from .npy files
    - Proper label remapping (LOVEDA: 0->ignore, 1-7->0-6)
    - ImageNet normalization for RGB
    - Standardization for NSST
    """
    
    def __init__(
        self,
        img_dirs: List[str],
        nsst_dirs: List[str],
        mask_dirs: List[str],
        crop_size: int = 640,
        is_train: bool = True,
        rgb_mean: Tuple[float, ...] = (0.485, 0.456, 0.406),
        rgb_std: Tuple[float, ...] = (0.229, 0.224, 0.225),
        nsst_mean: float = 0.0,
        nsst_std: float = 1.0,
        ignore_index: int = 255
    ):
        super().__init__()
        
        self.crop_size = crop_size
        self.is_train = is_train
        self.rgb_mean = np.array(rgb_mean, dtype=np.float32)
        self.rgb_std = np.array(rgb_std, dtype=np.float32)
        self.nsst_mean = nsst_mean
        self.nsst_std = nsst_std
        self.ignore_index = ignore_index
        
        # Collect all samples
        self.samples = []
        
        for img_dir, nsst_dir, mask_dir in zip(img_dirs, nsst_dirs, mask_dirs):
            # Find all images
            img_patterns = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
            img_files = []
            for pattern in img_patterns:
                img_files.extend(glob.glob(os.path.join(img_dir, pattern)))
            
            for img_path in img_files:
                # Get filename stem
                stem = os.path.splitext(os.path.basename(img_path))[0]
                
                # Find corresponding mask
                mask_path = None
                for ext in ['.png', '.tif', '.tiff']:
                    candidate = os.path.join(mask_dir, stem + ext)
                    if os.path.exists(candidate):
                        mask_path = candidate
                        break
                
                if mask_path is None:
                    continue
                
                # Find corresponding NSST file
                nsst_path = os.path.join(nsst_dir, stem + '.npy')
                
                self.samples.append({
                    'img_path': img_path,
                    'nsst_path': nsst_path,
                    'mask_path': mask_path,
                    'stem': stem
                })
        
        print(f"Found {len(self.samples)} samples (train={is_train})")
        
        # Build augmentation pipeline
        self.transform = self._build_transforms()
    
    def _build_transforms(self) -> Optional[Callable]:
        """Build albumentations transform pipeline."""
        if not HAS_ALBUMENTATIONS:
            return None
        
        if self.is_train:
            # Training augmentations
            # IMPORTANT: Color augmentations should only apply to RGB, not NSST
            # We handle this by doing spatial transforms first, then color on RGB only
            
            # Spatial transforms (apply to all: RGB, NSST, mask)
            spatial_transform = A.Compose([
                # Random crop
                A.RandomCrop(height=self.crop_size, width=self.crop_size, p=1.0),
                
                # Flips and rotations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ],
            additional_targets={'nsst': 'image'}  # NSST gets same spatial transforms
            )
            
            # Color transforms (RGB only, applied separately)
            self.color_transform = A.Compose([
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0),
                ], p=0.5),
                
                # Blur (RGB only)
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                    A.MedianBlur(blur_limit=3, p=1.0),
                ], p=0.2),
            ])
            
            return spatial_transform
        else:
            # Validation: no augmentation, just pass through
            # For full-resolution validation, we don't crop
            return None
    
    def _load_rgb(self, path: str) -> np.ndarray:
        """Load RGB image as HWC uint8."""
        img = Image.open(path).convert('RGB')
        return np.array(img)
    
    def _load_nsst(self, path: str, img_shape: Tuple[int, int]) -> np.ndarray:
        """Load NSST features from .npy file."""
        if os.path.exists(path):
            nsst = np.load(path).astype(np.float32)
            
            # Handle different shapes
            if nsst.ndim == 3:
                if nsst.shape[0] == 27:
                    # CHW -> HWC
                    nsst = np.transpose(nsst, (1, 2, 0))
                elif nsst.shape[2] != 27:
                    raise ValueError(f"Unexpected NSST shape: {nsst.shape}")
            
            # Resize if needed
            if nsst.shape[:2] != img_shape:
                nsst = cv2.resize(nsst, (img_shape[1], img_shape[0]), interpolation=cv2.INTER_LINEAR)
        else:
            # Fallback: create dummy NSST (zeros)
            print(f"Warning: NSST not found at {path}, using zeros")
            nsst = np.zeros((img_shape[0], img_shape[1], 27), dtype=np.float32)
        
        return nsst
    
    def _load_mask(self, path: str) -> np.ndarray:
        """Load mask and apply label remapping."""
        mask = np.array(Image.open(path))
        
        # LOVEDA label remapping:
        # Original: 0=NoData, 1=Background, 2=Building, ..., 7=Agricultural
        # Target: 0=Background, 1=Building, ..., 6=Agricultural, 255=ignore
        
        mask = mask.astype(np.int64)
        mask = np.clip(mask, 0, 7)
        
        # Shift: 0->-1, 1->0, 2->1, ..., 7->6
        mask = mask - 1
        
        # Map -1 (original 0) to ignore_index
        mask[mask == -1] = self.ignore_index
        
        return mask.astype(np.int64)
    
    def _normalize_rgb(self, img: np.ndarray) -> np.ndarray:
        """Normalize RGB with ImageNet stats."""
        img = img.astype(np.float32) / 255.0
        img = (img - self.rgb_mean) / self.rgb_std
        return img
    
    def _standardize_nsst(self, nsst: np.ndarray) -> np.ndarray:
        """Standardize NSST features."""
        nsst = (nsst - self.nsst_mean) / (self.nsst_std + 1e-8)
        return nsst
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # Load data
        img = self._load_rgb(sample['img_path'])
        nsst = self._load_nsst(sample['nsst_path'], img.shape[:2])
        mask = self._load_mask(sample['mask_path'])
        
        # Apply synchronized spatial augmentations (to RGB, NSST, and mask)
        if self.transform is not None:
            transformed = self.transform(image=img, nsst=nsst, mask=mask)
            img = transformed['image']
            nsst = transformed['nsst']
            mask = transformed['mask']
        
        # Apply color augmentations to RGB only (training only)
        if self.is_train and hasattr(self, 'color_transform') and self.color_transform is not None:
            color_transformed = self.color_transform(image=img)
            img = color_transformed['image']
        
        # Normalize
        img = self._normalize_rgb(img)
        nsst = self._standardize_nsst(nsst)
        
        # Convert to tensors (HWC -> CHW)
        img = torch.from_numpy(img.transpose(2, 0, 1)).float()
        nsst = torch.from_numpy(nsst.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask).long()
        
        return {
            'rgb': img,
            'nsst': nsst,
            'mask': mask,
            'stem': sample['stem']
        }


def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    """Build training and validation dataloaders."""
    
    img_dirs_train, nsst_dirs_train, mask_dirs_train = cfg.get_train_paths()
    img_dirs_val, nsst_dirs_val, mask_dirs_val = cfg.get_val_paths()
    
    train_dataset = LovedaDataset(
        img_dirs=img_dirs_train,
        nsst_dirs=nsst_dirs_train,
        mask_dirs=mask_dirs_train,
        crop_size=cfg.CROP_SIZE,
        is_train=True,
        rgb_mean=cfg.RGB_MEAN,
        rgb_std=cfg.RGB_STD,
        nsst_mean=cfg.NSST_MEAN,
        nsst_std=cfg.NSST_STD,
        ignore_index=cfg.IGNORE_INDEX
    )
    
    val_dataset = LovedaDataset(
        img_dirs=img_dirs_val,
        nsst_dirs=nsst_dirs_val,
        mask_dirs=mask_dirs_val,
        crop_size=cfg.CROP_SIZE,
        is_train=False,
        rgb_mean=cfg.RGB_MEAN,
        rgb_std=cfg.RGB_STD,
        nsst_mean=cfg.NSST_MEAN,
        nsst_std=cfg.NSST_STD,
        ignore_index=cfg.IGNORE_INDEX
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True if cfg.NUM_WORKERS > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.BATCH_SIZE // 2,  # Smaller batch for validation
        shuffle=False,
        num_workers=cfg.NUM_WORKERS // 2,
        pin_memory=True,
        persistent_workers=True if cfg.NUM_WORKERS > 0 else False
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Test dataset
    from config import cfg
    
    print("Testing LovedaDataset...")
    print(f"Data root: {cfg.DATA_ROOT}")
    
    # Get paths
    img_dirs, nsst_dirs, mask_dirs = cfg.get_train_paths()
    print(f"\nImage dirs: {img_dirs}")
    print(f"NSST dirs: {nsst_dirs}")
    print(f"Mask dirs: {mask_dirs}")
    
    # Create dataset
    dataset = LovedaDataset(
        img_dirs=img_dirs,
        nsst_dirs=nsst_dirs,
        mask_dirs=mask_dirs,
        crop_size=640,
        is_train=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    if len(dataset) > 0:
        # Load a sample
        sample = dataset[0]
        print(f"\nSample keys: {sample.keys()}")
        print(f"RGB shape: {sample['rgb'].shape}")
        print(f"NSST shape: {sample['nsst'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Mask unique values: {torch.unique(sample['mask'])}")
        print(f"Stem: {sample['stem']}")
        
        # Test dataloader
        loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
        batch = next(iter(loader))
        print(f"\nBatch RGB shape: {batch['rgb'].shape}")
        print(f"Batch NSST shape: {batch['nsst'].shape}")
        print(f"Batch Mask shape: {batch['mask'].shape}")
    
    print("\nDataset test complete!")
