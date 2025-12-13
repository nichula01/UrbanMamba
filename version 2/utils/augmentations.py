from typing import Callable, Dict, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch


def _build_mask_validator(
    enabled: bool, valid_mask_values: Optional[Tuple[int, ...]]
) -> Optional[Callable[[np.ndarray], None]]:
    if not enabled:
        return None
    if not valid_mask_values:
        raise ValueError("valid_mask_values must be provided when validate_masks is True.")

    allowed = np.array(valid_mask_values, dtype=np.int64)

    def _validate(mask: np.ndarray) -> None:
        if not np.issubdtype(mask.dtype, np.integer):
            raise AssertionError(f"Mask dtype must be integer, got {mask.dtype}")
        unique = np.unique(mask)
        invalid = unique[~np.isin(unique, allowed)]
        if invalid.size > 0:
            raise AssertionError(
                f"Mask contains invalid class ids {invalid.tolist()}; allowed: {allowed.tolist()}"
            )

    return _validate


def _geometry_transform(base_size: int, crop_size: int) -> A.Compose:
    # Skip resize if crop_size already matches base_size for speed
    if base_size == crop_size:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
            ],
            additional_targets={"nsst": "image"},
        )
    
    return A.Compose(
        [
            A.Resize(
                height=base_size,
                width=base_size,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            ),
            # Note: cropping may be performed manually in dataset when class-aware sampling is enabled.
            # Keep this here for backward compatibility when class-aware sampling is disabled.
            A.RandomCrop(height=crop_size, width=crop_size),
            A.HorizontalFlip(p=0.5),
        ],
        additional_targets={"nsst": "image"},
    )


def build_train_augmentor(
    base_size: int,
    crop_size: int,
    color_jitter: bool = True,
    nsst_noise: bool = False,
    nsst_standardize: bool = False,
    nsst_noise_std: float = 0.05,
    validate_masks: bool = False,
    valid_mask_values: Optional[Tuple[int, ...]] = None,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    geom = _geometry_transform(base_size, crop_size)
    color_aug = (
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.8)
        if color_jitter
        else None
    )
    mask_validator = _build_mask_validator(validate_masks, valid_mask_values)
    eps = 1e-6

    def _apply(image: np.ndarray, nsst: np.ndarray, mask: np.ndarray):
        transformed = geom(image=image, nsst=nsst, mask=mask)
        image_t, nsst_t, mask_t = transformed["image"], transformed["nsst"], transformed["mask"]
        if color_aug:
            image_t = color_aug(image=image_t)["image"]
        if nsst_standardize:
            mean = float(np.mean(nsst_t))
            std = float(np.std(nsst_t))
            std = std if std > eps else eps
            nsst_t = (nsst_t - mean) / std
        if nsst_noise and nsst_noise_std > 0:
            nsst_t = nsst_t + np.random.normal(0.0, nsst_noise_std, size=nsst_t.shape).astype(nsst_t.dtype)
        if mask_validator:
            mask_validator(mask_t)
        return image_t, nsst_t, mask_t

    return _apply


def classmix_batch(
    images: torch.Tensor,
    nsst: torch.Tensor,
    masks: torch.Tensor,
    mix_ratio: float = 0.5,
    ignore_index: int = 255,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ClassMix augmentation on a batch of tensors.
    images: [B, 3, H, W], nsst: [B, Cn, H, W], masks: [B, H, W]
    """
    b, _, h, w = images.shape
    if b < 2:
        return images, nsst, masks

    perm = torch.randperm(b, device=images.device)
    mixed_images = images.clone()
    mixed_nsst = nsst.clone()
    mixed_masks = masks.clone()

    for i in range(b):
        donor_idx = perm[i]
        donor_mask = masks[donor_idx]
        donor_classes = torch.unique(donor_mask)
        donor_classes = donor_classes[donor_classes != ignore_index]
        if donor_classes.numel() == 0:
            continue

        num_select = max(1, int(donor_classes.numel() * mix_ratio))
        selected = donor_classes[torch.randperm(donor_classes.numel(), device=masks.device)[:num_select]]

        class_mask = torch.zeros((h, w), dtype=torch.bool, device=masks.device)
        for cls in selected:
            class_mask |= donor_mask == cls

        class_mask_3d = class_mask.unsqueeze(0)
        mixed_images[i] = torch.where(class_mask_3d, images[donor_idx], mixed_images[i])
        mixed_nsst[i] = torch.where(class_mask_3d, nsst[donor_idx], mixed_nsst[i])
        mixed_masks[i] = torch.where(class_mask, masks[donor_idx], mixed_masks[i])

    return mixed_images, mixed_nsst, mixed_masks


def build_val_augmentor(
    base_size: int,
    crop_size: int,
    nsst_standardize: bool = False,
    validate_masks: bool = False,
    valid_mask_values: Optional[Tuple[int, ...]] = None,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    resize = A.Compose(
        [
            A.Resize(
                height=crop_size,
                width=crop_size,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            )
        ],
        additional_targets={"nsst": "image"},
    )
    mask_validator = _build_mask_validator(validate_masks, valid_mask_values)
    eps = 1e-6

    def _apply(image: np.ndarray, nsst: np.ndarray, mask: np.ndarray):
        transformed = resize(image=image, nsst=nsst, mask=mask)
        if nsst_standardize:
            nsst_t = transformed["nsst"]
            mean = float(np.mean(nsst_t))
            std = float(np.std(nsst_t))
            std = std if std > eps else eps
            transformed["nsst"] = (nsst_t - mean) / std
        if mask_validator:
            mask_validator(transformed["mask"])
        return transformed["image"], transformed["nsst"], transformed["mask"]

    return _apply


__all__ = ["build_train_augmentor", "build_val_augmentor", "classmix_batch"]
