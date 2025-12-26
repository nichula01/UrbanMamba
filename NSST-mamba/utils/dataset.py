import os
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from utils.nsst_transform import compute_nsst27

def _index_directory(root: str, extensions: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if any(fname.lower().endswith(ext.lower()) for ext in extensions):
                stem, _ = os.path.splitext(fname)
                rel = os.path.relpath(os.path.join(dirpath, fname), root)
                parts = rel.split(os.sep)
                prefix = parts[0] if len(parts) > 1 else ""
                key = f"{prefix}_{stem}" if prefix else stem
                mapping[key] = os.path.join(dirpath, fname)
    return mapping


class LoveDADataset(Dataset):
    """
    Dataset loader for the LoveDA dataset with paired RGB and NSST inputs.
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        nsst_dir: str,
        transform: Optional[Callable] = None,
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.nsst_dir = nsst_dir
        self.transform = transform

        self.image_index = _index_directory(image_dir, [".png", ".jpg", ".jpeg", ".tif", ".tiff"])
        self.mask_index = _index_directory(mask_dir, [".png", ".tif", ".tiff"])
        self.samples = []

        for key, img_path in self.image_index.items():
            if key not in self.mask_index:
                continue
            rel = os.path.relpath(img_path, self.image_dir)
            rel_dir = os.path.dirname(rel)
            stem = os.path.splitext(os.path.basename(img_path))[0]
            nsst_path = os.path.join(self.nsst_dir, rel_dir, f"{stem}.npy")
            self.samples.append((img_path, self.mask_index[key], nsst_path))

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
            nsst = np.load(nsst_path)
            if nsst.ndim == 3 and nsst.shape[0] == 27:
                nsst = np.transpose(nsst, (1, 2, 0))
        else:
            nsst = compute_nsst27(image)
            if nsst.ndim == 3 and nsst.shape[0] == 27:
                nsst_save = nsst
                nsst = np.transpose(nsst, (1, 2, 0))
            else:
                nsst_save = np.transpose(nsst, (2, 0, 1))
            os.makedirs(os.path.dirname(nsst_path), exist_ok=True)
            np.save(nsst_path, nsst_save)

        if mask.ndim == 3:
            mask = mask[..., 0]
        if self.transform is not None:
            image, nsst, mask = self.transform(image=image, nsst=nsst, mask=mask)  # type: ignore

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if nsst.ndim == 3 and nsst.shape[2] == 27:
            nsst = np.transpose(nsst, (2, 0, 1))
        nsst_tensor = torch.from_numpy(nsst).float()
        mask_tensor = torch.from_numpy(mask.astype(np.int64)).long()

        return {
            "rgb": image,
            "nsst": nsst_tensor,
            "mask": mask_tensor,
            "filename": stem,
        }


__all__ = ["LoveDADataset"]
