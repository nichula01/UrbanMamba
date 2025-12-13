import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from utils.nsst_transform import compute_nsst27


def _validate_mask_values(mask: np.ndarray, num_classes: int, ignore_index: int) -> None:
    unique = np.unique(mask)
    allowed = set(range(num_classes))
    allowed.add(ignore_index)
    invalid = [int(v) for v in unique if int(v) not in allowed]
    if invalid:
        raise ValueError(
            f"Mask contains invalid labels {invalid}. Unique values: {unique.tolist()}; "
            f"allowed 0..{num_classes - 1} and ignore {ignore_index}."
        )


def _remap_loveda_mask(mask: np.ndarray, num_classes: int, ignore_index: int = 255) -> np.ndarray:
    label_map = {
        0: ignore_index,  # NoData -> ignore
        1: 0,  # Background
        2: 1,  # Building
        3: 2,  # Road
        4: 3,  # Water
        5: 4,  # Barren
        6: 5,  # Forest
        7: 6,  # Agricultural
        255: ignore_index,  # preserve provided ignore value
        ignore_index: ignore_index,
    }

    mask_int = mask.astype(np.int64, copy=False)
    uniques = np.unique(mask_int)
    unknown = [int(u) for u in uniques if int(u) not in label_map]
    if unknown:
        raise ValueError(f"Unexpected label values in mask: {unknown}. Unique values: {uniques.tolist()}")

    remapped = np.full(mask_int.shape, fill_value=ignore_index, dtype=np.int64)
    for src, dst in label_map.items():
        remapped[mask_int == src] = dst

    _validate_mask_values(remapped, num_classes=num_classes, ignore_index=ignore_index)
    return remapped


def _load_nsst_stats(stats_path: str) -> Tuple[np.ndarray, np.ndarray]:
    if not stats_path or not os.path.exists(stats_path):
        raise FileNotFoundError(f"NSST stats file not found: {stats_path}")
    loaded = np.load(stats_path, allow_pickle=True)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        if "mean" in loaded and "std" in loaded:
            mean = loaded["mean"]
            std = loaded["std"]
        else:
            raise ValueError(f"NSST stats file {stats_path} must contain 'mean' and 'std' keys.")
    else:
        arr = np.asarray(loaded)
        if arr.ndim == 2 and arr.shape[0] == 2:
            mean, std = arr[0], arr[1]
        else:
            raise ValueError(
                f"Unsupported NSST stats format in {stats_path}. Expected npz with mean/std or array shaped (2, C)."
            )
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    std = np.where(std > 0, std, 1e-6)
    return mean, std


def _normalize_nsst(
    nsst: np.ndarray,
    mode: str,
    eps: float = 1e-6,
    stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    mode = (mode or "per_sample").lower()
    nsst = nsst.astype(np.float32, copy=False)

    def _per_sample(channel_first: bool) -> np.ndarray:
        if channel_first:
            mean = nsst.mean(axis=(1, 2), keepdims=True)
            std = nsst.std(axis=(1, 2), keepdims=True)
        else:
            mean = nsst.mean(axis=(0, 1), keepdims=True)
            std = nsst.std(axis=(0, 1), keepdims=True)
        std = np.where(std > 0, std, eps)
        return (nsst - mean) / std

    if mode == "per_sample":
        if nsst.ndim != 3:
            raise ValueError(f"NSST array must be 3D for per-sample normalization, got shape {nsst.shape}")
        # heuristic: treat channel-first if first dim likely channels (e.g., 27)
        channel_first = nsst.shape[0] <= 64 and nsst.shape[0] < nsst.shape[-1]
        normalized = _per_sample(channel_first=channel_first)
    elif mode == "dataset":
        if stats is None:
            raise ValueError("Dataset-level NSST normalization requires provided mean/std stats.")
        mean, std = stats
        if nsst.ndim != 3:
            raise ValueError(f"NSST array must be 3D for dataset normalization, got shape {nsst.shape}")
        if nsst.shape[-1] == mean.shape[-1]:
            normalized = (nsst - mean.reshape((1, 1, -1))) / (std.reshape((1, 1, -1)) + eps)
        elif nsst.shape[0] == mean.shape[-1]:
            normalized = (nsst - mean.reshape((-1, 1, 1))) / (std.reshape((-1, 1, 1)) + eps)
        else:
            raise ValueError(
                f"NSST normalization: channel dimension mismatch between data {nsst.shape} and stats {mean.shape}."
            )
    else:
        raise ValueError(f"Unsupported NSST normalization mode '{mode}'. Use 'per_sample' or 'dataset'.")

    normalized = normalized.astype(np.float32, copy=False)
    if np.isnan(normalized).any():
        raise ValueError("NSST normalization produced NaNs.")
    return normalized


def random_crop_coords(h: int, w: int, crop_h: int, crop_w: int) -> Tuple[int, int]:
    if h == crop_h:
        top = 0
    else:
        top = np.random.randint(0, h - crop_h + 1)
    if w == crop_w:
        left = 0
    else:
        left = np.random.randint(0, w - crop_w + 1)
    return top, left


def crop_pair(
    image: np.ndarray,
    nsst: np.ndarray,
    mask: np.ndarray,
    top: int,
    left: int,
    crop_h: int,
    crop_w: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    image_c = image[top : top + crop_h, left : left + crop_w]
    nsst_c = nsst[top : top + crop_h, left : left + crop_w]
    mask_c = mask[top : top + crop_h, left : left + crop_w]
    return image_c, nsst_c, mask_c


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
        num_classes: int = 7,
        ignore_index: int = 255,
        nsst_normalization: str = "per_sample",
        nsst_stats_path: Optional[str] = None,
        nsst_norm_eps: float = 1e-6,
        nsst_channel_indices: Optional[List[int]] = None,
        class_aware_sampling: Optional[Dict[str, Any]] = None,
    ):
        self.transform = transform
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.nsst_normalization = nsst_normalization
        self.nsst_norm_eps = nsst_norm_eps
        self.nsst_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if self.nsst_normalization.lower() == "dataset":
            self.nsst_stats = _load_nsst_stats(nsst_stats_path or "")
        self.nsst_channel_indices = nsst_channel_indices
        self.raw_nsst_channels: Optional[int] = None
        self.selected_nsst_channels: Optional[int] = len(nsst_channel_indices) if nsst_channel_indices else None
        self.class_aware_cfg = class_aware_sampling or {}
        self.class_aware_enabled = bool(self.class_aware_cfg.get("enabled", False))
        if self.class_aware_enabled:
            self.oversample_prob = float(self.class_aware_cfg.get("oversample_prob", 0.0))
            self.min_rare_fraction = float(self.class_aware_cfg.get("min_rare_fraction", 0.0))
            self.max_tries = int(self.class_aware_cfg.get("max_tries", 1))
            self.fallback = self.class_aware_cfg.get("fallback", "random")
            self.class_aware_ignore_index = int(self.class_aware_cfg.get("ignore_index", self.ignore_index))
            # rare class ids are expected after remap
            self.rare_class_ids = set(self.class_aware_cfg.get("rare_class_ids", []))
            if not self.rare_class_ids:
                self.class_aware_enabled = False  # disable if no ids provided
            if self.class_aware_enabled:
                self._log_class_aware_config()
        self._debug_stats = {
            "samples": 0,
            "used_oversample": 0,
            "rare_fracs": [],
            "retries": [],
        }

    def _log_class_aware_config(self) -> None:
        logging.info(
            "Class-aware sampling enabled: oversample_prob=%.2f, min_rare_fraction=%.3f, max_tries=%d, fallback=%s, rare_class_ids=%s",
            self.class_aware_cfg.get("oversample_prob", 0.0),
            self.class_aware_cfg.get("min_rare_fraction", 0.0),
            self.class_aware_cfg.get("max_tries", 1),
            self.class_aware_cfg.get("fallback", "random"),
            self.class_aware_cfg.get("rare_class_ids", []),
        )
        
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
        else:
            # Compute on-the-fly (fallback only)
            nsst = compute_nsst27(image).astype(np.float32)
            if nsst_path:
                # store in same layout as compute_nsst27 (CHW)
                os.makedirs(os.path.dirname(nsst_path), exist_ok=True)
                np.save(nsst_path, nsst.astype(np.float16))

        # Record raw channels before slicing
        if nsst.ndim != 3:
            raise ValueError(f"NSST array must be 3D, got shape {nsst.shape}")
        is_chw = nsst.shape[0] <= 64 and nsst.shape[0] < nsst.shape[1] and nsst.shape[0] < nsst.shape[2]
        raw_channels = nsst.shape[0] if is_chw else nsst.shape[2]
        if self.raw_nsst_channels is None:
            self.raw_nsst_channels = raw_channels

        # Ensure HWC for Albumentations
        if is_chw:
            nsst = np.transpose(nsst, (1, 2, 0))

        if self.nsst_channel_indices:
            nsst = nsst[..., self.nsst_channel_indices]
            self.selected_nsst_channels = nsst.shape[2]

        nsst = _normalize_nsst(
            nsst,
            mode=self.nsst_normalization,
            eps=self.nsst_norm_eps,
            stats=self.nsst_stats,
        )

        if mask.ndim == 3:
            mask = mask[..., 0]

        remapped_mask = _remap_loveda_mask(mask, num_classes=self.num_classes, ignore_index=self.ignore_index)

        # Class-aware sampling
        if self.class_aware_enabled and np.random.rand() < self.oversample_prob:
            h, w = remapped_mask.shape
            crop_h = crop_w = self.class_aware_cfg.get("crop_size") or max(remapped_mask.shape[0], remapped_mask.shape[1])
            best_fraction = -1.0
            best_triplet = (image, nsst, remapped_mask)
            retries_used = 0
            for attempt in range(self.max_tries):
                retries_used = attempt + 1
                top, left = random_crop_coords(h, w, crop_h, crop_w)
                img_c, nsst_c, mask_c = crop_pair(image, nsst, remapped_mask, top, left, crop_h, crop_w)
                valid = mask_c != self.class_aware_ignore_index
                rare = np.isin(mask_c, list(self.rare_class_ids))
                rare_fraction = float(rare[valid].sum() / max(valid.sum(), 1))
                if rare_fraction >= self.min_rare_fraction:
                    image, nsst, remapped_mask = img_c, nsst_c, mask_c
                    best_fraction = rare_fraction
                    break
                if rare_fraction > best_fraction:
                    best_fraction = rare_fraction
                    best_triplet = (img_c, nsst_c, mask_c)
            else:
                if self.fallback == "best_effort":
                    image, nsst, remapped_mask = best_triplet
            self._debug_stats["used_oversample"] += 1
            self._debug_stats["retries"].append(retries_used)
            self._debug_stats["rare_fracs"].append(best_fraction if best_fraction >= 0 else 0.0)
        elif self.class_aware_enabled:
            self._debug_stats["rare_fracs"].append(0.0)
            self._debug_stats["retries"].append(1)
        self._debug_stats["samples"] += 1

        if self.transform is not None:
            image, nsst, remapped_mask = self.transform(image=image, nsst=nsst, mask=remapped_mask)  # type: ignore

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        if nsst.ndim == 3:
            nsst = np.transpose(nsst, (2, 0, 1))
        nsst_tensor = torch.from_numpy(nsst.astype(np.float32)).float()

        mask_tensor = torch.from_numpy(remapped_mask.astype(np.int64)).long()

        return {
            "rgb": image,
            "nsst": nsst_tensor,
            "mask": mask_tensor,
            "filename": stem,
        }


__all__ = ["LoveDADataset"]
