from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, smooth: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4:
            raise ValueError(f"logits must be 4D [B,C,H,W], got {logits.shape}")
        if target.ndim != 3:
            raise ValueError(f"target must be 3D [B,H,W], got {target.shape}")
        if target.dtype != torch.long:
            target = target.long()

        probs = torch.softmax(logits, dim=1)
        with torch.no_grad():
            valid = (target != self.ignore_index).unsqueeze(1)
            target_clamped = target.clone()
            target_clamped[target_clamped == self.ignore_index] = 0
            target_onehot = F.one_hot(target_clamped, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        probs = probs * valid
        target_onehot = target_onehot * valid

        dims = (0, 2, 3)
        intersection = (probs * target_onehot).sum(dim=dims)
        union = probs.sum(dim=dims) + target_onehot.sum(dim=dims)
        dice = (2 * intersection + self.smooth) / (union + self.smooth + self.eps)
        return 1.0 - dice.mean()


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        ce_weight: float = 0.7,
        dice_weight: float = 0.3,
        class_weights: Optional[torch.Tensor] = None,
        dice_smooth: float = 1.0,
        dice_eps: float = 1e-6,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index, smooth=dice_smooth, eps=dice_eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        loss_ce = self.ce(logits, target)
        loss_dice = self.dice(logits, target)
        total = self.ce_weight * loss_ce + self.dice_weight * loss_dice
        return total, {"loss_ce": loss_ce, "loss_dice": loss_dice, "loss_total": total}
