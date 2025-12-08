import os
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from utils.nsst_transform import compute_nsst27

def _index_directory(root: str, extensions: List[str], subdir: str = "images_png") -> Dict[str, str]:
    """
    Index files in a specific subdirectory (default: images_png).
    Args:
        root: Base directory path
        extensions: List of file extensions to match
        subdir: Subdirectory name to search in (e.g., 'images_png', 'masks_png')
    """
    mapping: Dict[str, str] = {}
    target_dir = os.path.join(root, subdir)
    
    if not os.path.exists(target_dir):
        return mapping
    
    for fname in os.listdir(target_dir):
        if any(fname.lower().endswith(ext.lower()) for ext in extensions):
            stem, _ = os.path.splitext(fname)
            mapping[stem] = os.path.join(target_dir, fname)
    return mapping


class LoveDADataset(Dataset):
    """
    Dataset loader for the LoveDA dataset with paired RGB and NSST inputs.
    Supports both single directory and list of directories (e.g., Urban and Rural).
    """

    def __init__(
        self,
        image_dir,  # str or List[str]
        mask_dir,   # str or List[str]
        nsst_dir,   # str or List[str]
        transform: Optional[Callable] = None,
    ):
        self.transform = transform
        
        # Convert single directory to list
        image_dirs = [image_dir] if isinstance(image_dir, str) else image_dir
        mask_dirs = [mask_dir] if isinstance(mask_dir, str) else mask_dir
        nsst_dirs = [nsst_dir] if isinstance(nsst_dir, str) else nsst_dir
        
        self.samples = []
        
        # Process each directory triplet
        for img_dir, msk_dir, nst_dir in zip(image_dirs, mask_dirs, nsst_dirs):
            image_index = _index_directory(img_dir, [".png", ".jpg", ".jpeg", ".tif", ".tiff"], subdir="images_png")
            mask_index = _index_directory(msk_dir, [".png", ".tif", ".tiff"], subdir="masks_png")
            nsst_index = _index_directory(nst_dir, [".npy"], subdir="images_png") if nst_dir else {}
            
            for key, img_path in image_index.items():
                if key not in mask_index:
                    continue
                
                # Try to find cached NSST file
                nsst_path = nsst_index.get(key, None)
                if nsst_path is None:
                    # Fallback: construct path for saving computed NSST
                    stem = key
                    nsst_path = os.path.join(nst_dir, "images_png", f"{stem}.npy")
                
                self.samples.append((img_path, mask_index[key], nsst_path))

        if not self.samples:
            raise RuntimeError("No valid LoveDA samples found. Please check dataset paths for RGB and masks.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, mask_path, nsst_path = self.samples[idx]
        stem = os.path.splitext(os.path.basename(img_path))[0]

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))
        if nsst_path and os.path.isfile(nsst_path):
            # Load precomputed NSST
            nsst = np.load(nsst_path).astype(np.float32)
            if nsst.ndim == 3 and nsst.shape[0] == 27:
                nsst = np.transpose(nsst, (1, 2, 0))
        else:
            # Compute on-the-fly (fallback only)
            nsst = compute_nsst27(image).astype(np.float32)
            if nsst.ndim == 3 and nsst.shape[0] == 27:
                nsst_save = nsst
                nsst = np.transpose(nsst, (1, 2, 0))
            else:
                nsst_save = np.transpose(nsst, (2, 0, 1))
            os.makedirs(os.path.dirname(nsst_path), exist_ok=True)
            np.save(nsst_path, nsst_save.astype(np.float16))

        if mask.ndim == 3:
            mask = mask[..., 0]
        if self.transform is not None:
            image, nsst, mask = self.transform(image=image, nsst=nsst, mask=mask)  # type: ignore

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if nsst.ndim == 3 and nsst.shape[2] == 27:
            nsst = np.transpose(nsst, (2, 0, 1))
        nsst_tensor = torch.from_numpy(nsst.astype(np.float32)).float()
        
        # LoveDA Label Remapping: 0->255 (ignore), 1-7->0-6 (model classes)
        # Original: 0=NoData, 1=Background, 2=Building, 3=Road, 4=Water, 5=Barren, 6=Forest, 7=Agricultural
        # Remapped: 0=Background, 1=Building, 2=Road, 3=Water, 4=Barren, 5=Forest, 6=Agricultural, 255=Ignore
        mask = mask.astype(np.int64)
        mask = np.clip(mask, 0, 7)
        mask = mask - 1  # Shift: 0->-1, 1->0, 2->1, ..., 7->6
        mask[mask == -1] = 255  # Only map class 0 (now -1) to ignore
        mask_tensor = torch.from_numpy(mask).long()

        return {
            "rgb": image,
            "nsst": nsst_tensor,
            "mask": mask_tensor,
            "filename": stem,
        }


__all__ = ["LoveDADataset"]
