"""
Validation debugging helpers.

Usage (example):
    from train import load_config, set_device, create_dataloaders
    from model.dual_encoder_model import DualEncoderSegModel

    cfg = load_config("config.yaml")
    device = set_device(cfg)
    _, val_loader = create_dataloaders(cfg)
    model = DualEncoderSegModel(...).to(device)
    model.load_state_dict(torch.load("outputs/checkpoints/best.pth", map_location=device)["model"])
    model.eval()

    inspect_val_split(val_loader)
    compute_pixel_stats(val_loader, num_classes=cfg["data"]["num_classes"], ignore_index=cfg["data"].get("ignore_index", 255))
    run_gt_sanity_test(val_loader, num_classes=cfg["data"]["num_classes"], ignore_index=cfg["data"].get("ignore_index", 255))
    conf = compute_confusion_matrix(model, val_loader, num_classes=cfg["data"]["num_classes"], device=device, ignore_index=cfg["data"].get("ignore_index", 255), class_names=tuple(cfg["data"].get("class_names", [])))
    visualize_samples(model, val_loader, device=device, ignore_index=cfg["data"].get("ignore_index", 255), num_samples=5)
    compare_postprocess(model, val_loader, num_classes=cfg["data"]["num_classes"], device=device, ignore_index=cfg["data"].get("ignore_index", 255), postprocess_fn=None)
"""

import random
from typing import Callable, Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


def _unpack_batch(batch):
    """Extract image(s), mask, optional nsst, and sample id/path."""
    img = batch.get("image") or batch.get("img") or batch.get("rgb")
    nsst = batch.get("nsst")
    mask = batch.get("label") or batch.get("mask")
    sid = batch.get("id") or batch.get("path") or batch.get("filename")
    return img, nsst, mask, sid


@torch.no_grad()
def inspect_val_split(val_loader, n: int = 20):
    print(f"[Inspect] First {n} validation sample IDs/paths:")
    shown = 0
    for batch in val_loader:
        _, _, _, sid = _unpack_batch(batch)
        if isinstance(sid, (list, tuple)):
            for s in sid:
                print(s)
                shown += 1
                if shown >= n:
                    return
        else:
            print(sid)
            shown += 1
            if shown >= n:
                return


@torch.no_grad()
def compute_pixel_stats(val_loader, num_classes: int, ignore_index: int = 255):
    counts = torch.zeros(num_classes, dtype=torch.long)
    for batch in val_loader:
        _, _, mask, _ = _unpack_batch(batch)
        mask = mask.to(torch.long)
        valid = mask != ignore_index
        flat = mask[valid].view(-1)
        binc = torch.bincount(flat, minlength=num_classes)
        counts += binc[:num_classes]
    total = counts.sum().item()
    print("[Pixel Stats] Per-class pixel percentage:")
    for i, c in enumerate(counts.tolist()):
        pct = (c / total * 100.0) if total > 0 else 0.0
        print(f"  class {i}: {c} pixels ({pct:.2f}%)")
    print(f"  total labeled pixels: {total}")


@torch.no_grad()
def run_gt_sanity_test(val_loader, num_classes: int, ignore_index: int = 255, evaluator_path: str = "semanticsegmentation.utils_func.eval"):
    """Feed GT as both pred and target; mIoU and OA must be 1.0 if Evaluator is correct."""
    Evaluator = None
    try:
        import importlib

        Evaluator = importlib.import_module(evaluator_path).Evaluator
    except Exception as e:
        print(f"[GT Sanity] Could not import Evaluator from {evaluator_path}: {e}")
        return

    evaluator = Evaluator(num_classes)
    for batch in val_loader:
        _, _, mask, _ = _unpack_batch(batch)
        gt = mask.cpu().numpy()
        evaluator.add_batch(gt, gt)
    miou = evaluator.Mean_Intersection_over_Union()
    oa = evaluator.Pixel_Accuracy()
    print(f"[GT Sanity] mIoU={miou}, OA={oa} (expected both = 1.0)")
    if miou != 1.0 or oa != 1.0:
        print("[GT Sanity] ❌ Evaluator metric code is likely broken.")
    else:
        print("[GT Sanity] ✅ Evaluator passes GT-vs-GT test.")


def _forward_logits(model: nn.Module, batch, device: torch.device):
    img, nsst, _, _ = _unpack_batch(batch)
    if nsst is not None:
        logits = model(img.to(device), nsst.to(device))
    else:
        logits = model(img.to(device))
    return logits


@torch.no_grad()
def compute_confusion_matrix(
    model: nn.Module,
    val_loader,
    num_classes: int,
    device: torch.device,
    ignore_index: int = 255,
    class_names: Optional[Sequence[str]] = None,
):
    conf = torch.zeros((num_classes, num_classes), dtype=torch.long)
    model.eval()
    for batch in val_loader:
        logits = _forward_logits(model, batch, device)
        pred = logits.argmax(dim=1).cpu()
        _, _, mask, _ = _unpack_batch(batch)
        gt = mask.cpu()
        valid = gt != ignore_index
        gt = gt[valid].view(-1)
        pred = pred[valid].view(-1)
        k = gt * num_classes + pred
        binc = torch.bincount(k, minlength=num_classes * num_classes)
        conf += binc.view(num_classes, num_classes)
    conf_np = conf.numpy()
    print("[Confusion] Rows=GT, Cols=Pred")
    labels = class_names if class_names and len(class_names) == num_classes else [f"class_{i}" for i in range(num_classes)]
    header = "          " + " ".join([f"{lbl:>12}" for lbl in labels])
    print(header)
    for i, row in enumerate(conf_np):
        print(f"{labels[i]:>10} " + " ".join([f"{v:12d}" for v in row.tolist()]))
    return conf_np


@torch.no_grad()
def visualize_samples(
    model: nn.Module,
    val_loader,
    device: torch.device,
    ignore_index: int = 255,
    num_samples: int = 5,
    class_names: Optional[Sequence[str]] = None,
):
    model.eval()
    indices = set(random.sample(range(len(val_loader)), k=min(num_samples, len(val_loader))))
    for idx, batch in enumerate(val_loader):
        if idx not in indices:
            continue
        logits = _forward_logits(model, batch, device)
        pred = logits.argmax(dim=1).cpu().squeeze(0).numpy()
        img, _, mask, sid = _unpack_batch(batch)
        rgb = img[0].cpu().permute(1, 2, 0).numpy()
        gt = mask[0].cpu().numpy()
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(rgb)
        axes[0].set_title(f"RGB | {sid}")
        axes[1].imshow(gt, cmap="tab20")
        axes[1].set_title("GT")
        axes[2].imshow(pred, cmap="tab20")
        axes[2].set_title("Pred")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.show()


@torch.no_grad()
def compare_postprocess(
    model: nn.Module,
    val_loader,
    num_classes: int,
    device: torch.device,
    ignore_index: int = 255,
    postprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
):
    """Compute metrics with raw argmax vs postprocessed mask."""
    def _accum():
        inter = np.zeros(num_classes, dtype=np.float64)
        union = np.zeros(num_classes, dtype=np.float64)
        return inter, union

    def _update(inter, union, pred, gt):
        valid = gt != ignore_index
        pred = pred[valid]
        gt = gt[valid]
        for c in range(num_classes):
            p_c = pred == c
            g_c = gt == c
            inter[c] += np.logical_and(p_c, g_c).sum()
            union[c] += np.logical_or(p_c, g_c).sum()

    inter_raw, union_raw = _accum()
    inter_post, union_post = _accum()

    model.eval()
    for batch in val_loader:
        logits = _forward_logits(model, batch, device)
        raw = logits.argmax(dim=1).cpu().numpy()
        _, _, mask, _ = _unpack_batch(batch)
        gt = mask.cpu().numpy()
        _update(inter_raw, union_raw, raw, gt)
        if postprocess_fn:
            post = np.stack([postprocess_fn(p) for p in raw], axis=0)
        else:
            post = raw
        _update(inter_post, union_post, post, gt)

    def _miou(inter, union):
        iou = (inter + 1e-10) / (union + 1e-10)
        valid = union > 0
        return float(iou[valid].mean()) if valid.any() else 0.0

    miou_raw = _miou(inter_raw, union_raw)
    miou_post = _miou(inter_post, union_post)
    print(f"[Postprocess] Raw mIoU: {miou_raw:.4f} | Postprocessed mIoU: {miou_post:.4f}")
    if postprocess_fn is None:
        print("[Postprocess] No postprocess_fn provided; raw == post.")
