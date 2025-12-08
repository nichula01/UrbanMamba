from typing import Tuple

import numpy as np
import torch


def pixel_accuracy(pred: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> float:
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    valid_mask = target != ignore_index
    correct = (pred == target) & valid_mask
    total = valid_mask.sum()
    return float(correct.sum() / (total + 1e-10))


def intersection_and_union(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> Tuple[np.ndarray, np.ndarray]:
    pred = pred.detach().cpu().numpy().astype(int)
    target = target.detach().cpu().numpy().astype(int)
    pred[target == ignore_index] = ignore_index
    intersection = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)
    for cls in range(num_classes):
        pred_c = pred == cls
        target_c = target == cls
        inter = np.logical_and(pred_c, target_c).sum()
        union_c = np.logical_or(pred_c, target_c).sum()
        intersection[cls] = inter
        union[cls] = union_c
    return intersection, union


def mean_iou(intersection: np.ndarray, union: np.ndarray) -> float:
    iou = (intersection + 1e-10) / (union + 1e-10)
    valid = union > 0  # skip classes absent in GT and predictions to avoid inflated IoU
    if not valid.any():
        return 0.0
    return float(iou[valid].mean())


__all__ = ["pixel_accuracy", "intersection_and_union", "mean_iou"]
