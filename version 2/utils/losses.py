from typing import Iterable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index: int = 255):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss(logits, target)


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-5, ignore_index: Optional[int] = 255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        preds = F.softmax(logits, dim=1)

        target_flat = target.view(-1)
        if self.ignore_index is not None:
            mask = target_flat != self.ignore_index
            preds = preds.permute(0, 2, 3, 1).reshape(-1, num_classes)[mask]
            target_flat = target_flat[mask]
        else:
            preds = preds.permute(0, 2, 3, 1).reshape(-1, num_classes)

        if target_flat.numel() == 0:
            return preds.sum() * 0.0

        target_one_hot = torch.zeros_like(preds).scatter(1, target_flat.unsqueeze(1), 1)
        intersection = (preds * target_one_hot).sum(dim=0)
        union = preds.sum(dim=0) + target_one_hot.sum(dim=0)
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


def _flatten_probas(
    probas: torch.Tensor, labels: torch.Tensor, ignore_index: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    if probas.dim() == 4:
        b, c, h, w = probas.shape
        probas = probas.permute(0, 2, 3, 1).reshape(-1, c)
    labels = labels.view(-1)
    if ignore_index is None:
        return probas, labels
    valid = labels != ignore_index
    return probas[valid], labels[valid]


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if jaccard.numel() == 0:
        return jaccard
    jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax_flat(
    probas: torch.Tensor, labels: torch.Tensor, classes: Union[str, Iterable[int]] = "present"
) -> torch.Tensor:
    """
    Multi-class Lovasz-Softmax for flattened predictions.
    probas: [N, C] class probabilities
    labels: [N] ground truth labels
    """
    if probas.numel() == 0:
        return probas.sum() * 0.0

    c = probas.size(1)
    losses = []
    class_iter: Iterable[int] = list(range(c)) if classes in {"all", "present"} else classes
    for cls in class_iter:
        fg = (labels == cls).float()
        if classes == "present" and fg.sum() == 0:
            continue
        errors = (fg - probas[:, cls]).abs()
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]
        grad = lovasz_grad(fg_sorted)
        if grad.numel() == 0:
            continue
        losses.append(torch.dot(F.relu(errors_sorted), grad))

    if not losses:
        return probas.sum() * 0.0
    return torch.mean(torch.stack(losses))


class LovaszSoftmaxLoss(nn.Module):
    def __init__(self, ignore_index: Optional[int] = 255, classes: Union[str, Iterable[int]] = "present"):
        super().__init__()
        self.ignore_index = ignore_index
        self.classes = classes

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probas = F.softmax(logits, dim=1)
        probas_flat, labels_flat = _flatten_probas(probas, target, ignore_index=self.ignore_index)
        return lovasz_softmax_flat(probas_flat, labels_flat, classes=self.classes)


class CombinedLoss(nn.Module):
    def __init__(
        self,
        ce_weight: float = 1.0,
        dice_weight: float = 0.2,
        lovasz_weight: float = 0.5,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.ce = CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.lovasz = LovaszSoftmaxLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.ce_weight * self.ce(logits, target)
            + self.dice_weight * self.dice(logits, target)
            + self.lovasz_weight * self.lovasz(logits, target)
        )


__all__ = [
    "CrossEntropyLoss",
    "DiceLoss",
    "CombinedLoss",
    "LovaszSoftmaxLoss",
    "lovasz_softmax_flat",
]
