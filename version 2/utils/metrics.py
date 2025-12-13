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

    valid = target != ignore_index
    pred = pred[valid]
    target = target[valid]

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


def _test_ignore_handling() -> None:
    # target with ignore pixel
    target = torch.tensor([[0, 1], [255, 1]])
    pred_a = torch.tensor([[0, 1], [0, 1]])
    pred_b = torch.tensor([[0, 1], [2, 1]])  # differs only on ignore pixel

    inter_a, union_a = intersection_and_union(pred_a, target, num_classes=3, ignore_index=255)
    inter_b, union_b = intersection_and_union(pred_b, target, num_classes=3, ignore_index=255)
    assert np.allclose(inter_a, inter_b), f"Intersection differs on ignored pixels: {inter_a} vs {inter_b}"
    assert np.allclose(union_a, union_b), f"Union differs on ignored pixels: {union_a} vs {union_b}"

    acc_a = pixel_accuracy(pred_a, target, ignore_index=255)
    acc_b = pixel_accuracy(pred_b, target, ignore_index=255)
    assert np.isclose(acc_a, acc_b), f"Pixel accuracy differs on ignored pixels: {acc_a} vs {acc_b}"


if __name__ == "__main__":
    _test_ignore_handling()
    print("Ignore handling tests passed.")


__all__ = ["pixel_accuracy", "intersection_and_union", "mean_iou"]
