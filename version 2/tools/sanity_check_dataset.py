import argparse
import os
import random
import sys
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

from utils.augmentations import build_train_augmentor, build_val_augmentor
from utils.dataset import LoveDADataset


matplotlib.use("Agg")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def colorize_mask(mask: np.ndarray, num_classes: int, ignore_index: int) -> np.ndarray:
    """Map mask values to RGB colors for visualization."""
    # tab20 provides enough distinct colors for this use case
    cmap = plt.get_cmap("tab20")
    palette = (cmap(np.linspace(0, 1, num_classes))[:, :3] * 255).astype(np.uint8)
    lut = np.zeros((max(256, ignore_index + 1), 3), dtype=np.uint8)
    lut[:] = np.array([128, 128, 128], dtype=np.uint8)  # default/ignore color
    lut[:num_classes] = palette
    if ignore_index < lut.shape[0]:
        lut[ignore_index] = np.array([80, 80, 80], dtype=np.uint8)
    mask_safe = mask.astype(np.int64)
    mask_safe = np.clip(mask_safe, 0, lut.shape[0] - 1)
    return lut[mask_safe]


def print_stats(
    split: str,
    idx: int,
    sid: str,
    raw_unique: Sequence[int],
    proc_unique: Sequence[int],
    rgb: torch.Tensor,
    nsst: torch.Tensor,
) -> None:
    rgb_np = rgb.numpy()
    nsst_np = nsst.numpy()
    print(
        f"[{split}] idx={idx} id={sid} | raw_mask_unique={raw_unique} proc_mask_unique={proc_unique} "
        f"| rgb min/mean/max=({rgb_np.min():.4f}, {rgb_np.mean():.4f}, {rgb_np.max():.4f}) "
        f"| nsst min/mean/max=({nsst_np.min():.4f}, {nsst_np.mean():.4f}, {nsst_np.max():.4f})"
    )


def save_visualization(
    out_dir: str,
    split: str,
    sid: str,
    rgb: torch.Tensor,
    mask: torch.Tensor,
    nsst: torch.Tensor,
    num_classes: int,
    ignore_index: int,
    channel: int = 0,
) -> None:
    rgb_np = np.transpose(rgb.numpy(), (1, 2, 0))
    mask_np = mask.numpy()
    nsst_np = nsst.numpy()

    colored_mask = colorize_mask(mask_np, num_classes=num_classes, ignore_index=ignore_index)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(np.clip(rgb_np, 0.0, 1.0))
    axes[0].set_title("RGB")
    axes[1].imshow(colored_mask)
    axes[1].set_title("Mask")
    axes[2].imshow(nsst_np[channel], cmap="magma")
    axes[2].set_title(f"NSST ch{channel}")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    fname_safe = sid.replace("/", "_").replace("\\", "_")
    save_path = os.path.join(out_dir, f"{split}_{fname_safe}.png")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def validate_processed_mask(
    raw_mask: np.ndarray,
    processed_mask: np.ndarray,
    num_classes: int,
    ignore_index: int,
    errors: list,
    sid: str,
    split: str,
) -> None:
    allowed = set(range(num_classes))
    allowed.add(ignore_index)
    uniques = np.unique(processed_mask)
    invalid = [int(v) for v in uniques if int(v) not in allowed]
    if invalid:
        errors.append(
            f"[{split}] {sid}: processed mask has invalid labels {invalid}; allowed 0..{num_classes - 1} and {ignore_index}"
        )

    raw_has_ignore = np.any(raw_mask == ignore_index)
    proc_ignore_count = int(np.sum(processed_mask == ignore_index))
    if raw_has_ignore and proc_ignore_count == 0:
        errors.append(f"[{split}] {sid}: raw mask has ignore={ignore_index} but processed has none.")


def sample_dataset(
    name: str,
    dataset: LoveDADataset,
    num_samples: int,
    num_classes: int,
    ignore_index: int,
    out_dir: str,
    errors: list,
) -> None:
    n = min(num_samples, len(dataset))
    indices = random.sample(range(len(dataset)), k=n)
    for idx in indices:
        img_path, mask_path, _ = dataset.samples[idx]
        raw_mask = np.array(Image.open(mask_path))
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[..., 0]

        sample = dataset[idx]
        rgb_tensor: torch.Tensor = sample["rgb"]
        nsst_tensor: torch.Tensor = sample["nsst"]
        proc_mask_tensor: torch.Tensor = sample["mask"]
        sid: str = sample.get("filename", os.path.splitext(os.path.basename(img_path))[0])  # type: ignore

        raw_unique = np.unique(raw_mask).tolist()
        proc_unique = torch.unique(proc_mask_tensor).cpu().numpy().tolist()

        print_stats(name, idx, sid, raw_unique, proc_unique, rgb_tensor, nsst_tensor)
        save_visualization(
            out_dir=out_dir,
            split=name,
            sid=sid,
            rgb=rgb_tensor,
            mask=proc_mask_tensor,
            nsst=nsst_tensor,
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

        validate_processed_mask(
            raw_mask=raw_mask,
            processed_mask=proc_mask_tensor.cpu().numpy(),
            num_classes=num_classes,
            ignore_index=ignore_index,
            errors=errors,
            sid=sid,
            split=name,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run dataset sanity checks.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file.")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of samples per split.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_classes = int(cfg["data"]["num_classes"])
    ignore_index = int(cfg["data"].get("ignore_index", 255))
    nsst_normalization = cfg["data"].get("nsst_normalization", "per_sample")
    nsst_stats_path = cfg["data"].get("nsst_stats_path")

    out_dir = os.path.join(cfg["data"].get("output_dir", "./outputs"), "sanity")

    train_aug = build_train_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
        color_jitter=True,
        nsst_noise=bool(cfg["training"].get("nsst_noise", False)),
        nsst_standardize=bool(cfg["training"].get("nsst_standardize", False)),
        nsst_noise_std=float(cfg["training"].get("nsst_noise_std", 0.05)),
    )
    val_aug = build_val_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
        nsst_standardize=bool(cfg["training"].get("nsst_standardize", False)),
    )

    train_dataset = LoveDADataset(
        image_dir=cfg["data"]["train_image_dir"],
        mask_dir=cfg["data"]["train_mask_dir"],
        nsst_dir=cfg["data"]["train_nsst_dir"],
        transform=train_aug,
        num_classes=num_classes,
        ignore_index=ignore_index,
        nsst_normalization=nsst_normalization,
        nsst_stats_path=nsst_stats_path,
    )
    val_dataset = LoveDADataset(
        image_dir=cfg["data"]["val_image_dir"],
        mask_dir=cfg["data"]["val_mask_dir"],
        nsst_dir=cfg["data"]["val_nsst_dir"],
        transform=val_aug,
        num_classes=num_classes,
        ignore_index=ignore_index,
        nsst_normalization=nsst_normalization,
        nsst_stats_path=nsst_stats_path,
    )

    errors = []
    sample_dataset(
        name="train",
        dataset=train_dataset,
        num_samples=args.num_samples,
        num_classes=num_classes,
        ignore_index=ignore_index,
        out_dir=out_dir,
        errors=errors,
    )
    sample_dataset(
        name="val",
        dataset=val_dataset,
        num_samples=args.num_samples,
        num_classes=num_classes,
        ignore_index=ignore_index,
        out_dir=out_dir,
        errors=errors,
    )

    if errors:
        print("\nSanity check failed with the following issues:")
        for err in errors:
            print(f" - {err}")
        sys.exit(1)

    print("\nSanity check completed successfully.")


if __name__ == "__main__":
    main()
