import json
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch


def compute_class_histogram(
    dataloader,
    num_classes: int,
    ignore_index: int,
    max_batches: int = 200,
) -> np.ndarray:
    hist = np.zeros(num_classes, dtype=np.int64)
    for idx, batch in enumerate(dataloader):
        if idx >= max_batches:
            break
        mask = batch.get("mask")
        if mask is None:
            continue
        mask_np = mask.numpy()
        valid = mask_np != ignore_index
        flat = mask_np[valid].ravel()
        binc = np.bincount(flat, minlength=num_classes)
        hist[:num_classes] += binc[:num_classes]
    return hist


def make_class_weights(
    hist: np.ndarray,
    mode: str = "none",
    class_weights_path: Optional[str] = None,
    eps: float = 1e-8,
) -> Optional[torch.Tensor]:
    if class_weights_path:
        if class_weights_path.endswith(".npy"):
            weights_np = np.load(class_weights_path)
        else:
            with open(class_weights_path, "r") as f:
                weights_np = np.array(json.load(f), dtype=np.float32)
        weights_np = np.asarray(weights_np, dtype=np.float32)
    else:
        mode = (mode or "none").lower()
        total = hist.sum()
        if total == 0 or mode == "none":
            return None
        freq = hist.astype(np.float64) / float(total)
        if mode == "inverse_freq":
            weights_np = 1.0 / np.maximum(freq, eps)
        elif mode == "median_freq":
            median_freq = np.median(freq[freq > 0]) if np.any(freq > 0) else 0.0
            weights_np = median_freq / np.maximum(freq, eps)
        else:
            raise ValueError(f"Unsupported class_weighting mode: {mode}")
    weights_np = np.asarray(weights_np, dtype=np.float32)
    if weights_np.shape[0] != hist.shape[0]:
        raise ValueError(f"class weights length {weights_np.shape[0]} does not match num_classes {hist.shape[0]}")
    mean_w = weights_np.mean()
    if mean_w > 0:
        weights_np = weights_np / mean_w
    if not np.isfinite(weights_np).all():
        raise ValueError("Non-finite values found in class weights.")
    return torch.from_numpy(weights_np)
