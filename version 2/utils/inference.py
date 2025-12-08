from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def sliding_window_inference(model, rgb_full, nsst_full, crop_size=512, stride=384, num_classes=7):
    """
    Sliding-window inference without resizing for large inputs.

    Args:
        model: segmentation model taking (rgb, nsst) tensors.
        rgb_full: Tensor [1, 3, H, W].
        nsst_full: Tensor [1, C, H, W] (e.g., C=27).
        crop_size: int, window size.
        stride: int, stride between windows.
        num_classes: int, number of classes.
    Returns:
        Tensor [1, num_classes, H, W] averaged over overlaps.
    """
    device = next(model.parameters()).device
    _, _, H, W = rgb_full.shape

    preds = torch.zeros((1, num_classes, H, W), device=device)
    count_map = torch.zeros((1, 1, H, W), device=device)

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y1, x1 = y, x
            y2, x2 = min(y1 + crop_size, H), min(x1 + crop_size, W)
            y1, x1 = y2 - crop_size, x2 - crop_size  # keep fixed crop size

            rgb_crop = rgb_full[:, :, y1:y2, x1:x2].to(device)
            nsst_crop = nsst_full[:, :, y1:y2, x1:x2].to(device)

            logits = model(rgb_crop, nsst_crop)
            preds[:, :, y1:y2, x1:x2] += logits
            count_map[:, :, y1:y2, x1:x2] += 1

    preds = preds / count_map.clamp_min(1.0)
    return preds


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    rgb: torch.Tensor,
    nsst: Optional[torch.Tensor] = None,
    num_classes: int = 7,
) -> torch.Tensor:
    """
    Test-time augmentation: average predictions from
    [original, horizontal flip, scale 0.75x, scale 1.25x].
    """
    device = next(model.parameters()).device
    rgb = rgb.to(device)
    nsst = nsst.to(device) if nsst is not None else None
    h, w = rgb.shape[2:]

    def _forward(x_rgb: torch.Tensor, x_nsst: Optional[torch.Tensor]) -> torch.Tensor:
        logits = model(x_rgb, x_nsst) if x_nsst is not None else model(x_rgb)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)

    predictions = []

    # Original
    predictions.append(_forward(rgb, nsst))

    # Horizontal flip
    rgb_flip = torch.flip(rgb, dims=[3])
    nsst_flip = torch.flip(nsst, dims=[3]) if nsst is not None else None
    pred_flip = torch.flip(_forward(rgb_flip, nsst_flip), dims=[3])
    predictions.append(pred_flip)

    # Scales
    for scale in (0.75, 1.25):
        scaled_size = (int(h * scale), int(w * scale))
        rgb_scaled = F.interpolate(rgb, size=scaled_size, mode="bilinear", align_corners=False)
        nsst_scaled = (
            F.interpolate(nsst, size=scaled_size, mode="bilinear", align_corners=False) if nsst is not None else None
        )
        predictions.append(_forward(rgb_scaled, nsst_scaled))

    stacked = torch.stack(predictions, dim=0)
    return stacked.mean(dim=0)
