import logging
import os
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.dual_encoder_model import DualEncoderSegModel
from utils.augmentations import build_train_augmentor, build_val_augmentor
from utils.dataset import LoveDADataset
from utils.losses import WeightedLovaszCrossEntropy
from utils.metrics import intersection_and_union, mean_iou


def predict_tta(model: nn.Module, rgb: torch.Tensor, nsst: torch.Tensor) -> torch.Tensor:
    def _forward(x_rgb: torch.Tensor, x_nsst: torch.Tensor) -> torch.Tensor:
        out = model(x_rgb, x_nsst)
        if isinstance(out, tuple):
            out = out[0]
        return out

    preds = []
    # Original
    preds.append(_forward(rgb, nsst))

    # Horizontal flip
    rgb_flip = torch.flip(rgb, dims=[3])
    nsst_flip = torch.flip(nsst, dims=[3])
    flip_out = _forward(rgb_flip, nsst_flip)
    preds.append(torch.flip(flip_out, dims=[3]))

    # Scales
    for scale in (0.75, 1.25):
        size = (int(rgb.shape[2] * scale), int(rgb.shape[3] * scale))
        rgb_s = F.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        nsst_s = F.interpolate(nsst, size=size, mode="bilinear", align_corners=False)
        out_s = _forward(rgb_s, nsst_s)
        out_s = F.interpolate(out_s, size=rgb.shape[2:], mode="bilinear", align_corners=False)
        preds.append(out_s)

    return torch.stack(preds, dim=0).mean(dim=0)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_device(config: Dict[str, Any]) -> torch.device:
    device = config["device"].get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return torch.device(device)


def create_dataloaders(cfg: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    train_aug = build_train_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
        color_jitter=True,
        nsst_noise=True,
    )
    val_aug = build_val_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
    )
    train_dataset = LoveDADataset(
        image_dir=cfg["data"]["train_image_dir"],
        mask_dir=cfg["data"]["train_mask_dir"],
        nsst_dir=cfg["data"]["train_nsst_dir"],
        transform=train_aug,
    )
    val_dataset = LoveDADataset(
        image_dir=cfg["data"]["val_image_dir"],
        mask_dir=cfg["data"]["val_mask_dir"],
        nsst_dir=cfg["data"]["val_nsst_dir"],
        transform=val_aug,
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=max(1, cfg["training"]["num_workers"] // 2),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )
    return train_loader, val_loader


def create_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> optim.Optimizer:
    lr = cfg["training"]["lr"]
    weight_decay = cfg["training"]["weight_decay"]
    if cfg["training"]["optimizer"].lower() == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def save_checkpoint(state: Dict[str, Any], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def setup_logger(log_dir: str, log_file: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Tuple[str, ...],
    iteration: int,
    ignore_index: int,
    logger: logging.Logger,
    writer: SummaryWriter,
) -> float:
    model.eval()
    intersections = np.zeros(num_classes, dtype=np.float64)
    unions = np.zeros(num_classes, dtype=np.float64)
    correct_pixels = 0
    labeled_pixels = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            rgb = batch["rgb"].to(device)
            nsst = batch["nsst"].to(device)
            mask = batch["mask"].to(device)
            logits = predict_tta(model, rgb, nsst)
            pred = logits.argmax(dim=1)
            inter, uni = intersection_and_union(pred, mask, num_classes=num_classes, ignore_index=ignore_index)
            intersections += inter
            unions += uni
            valid = mask != ignore_index
            correct_pixels += ((pred == mask) & valid).sum().item()
            labeled_pixels += valid.sum().item()
    model.train()
    miou = mean_iou(intersections, unions)
    class_iou = (intersections + 1e-10) / (unions + 1e-10)
    class_f1 = (2 * intersections + 1e-10) / (intersections + unions + 1e-10)
    mf1 = float(class_f1.mean())
    oa = float(correct_pixels / (labeled_pixels + 1e-10))
    for idx, (f1, iou) in enumerate(zip(class_f1, class_iou)):
        name = class_names[idx] if idx < len(class_names) else f"class{idx}"
        logger.info(f"mF1_{name}:{f1:.4f}, IOU_{name}:{iou:.4f}")
    logger.info(f"mF1:{mf1:.4f}, mIOU:{miou:.4f}, OA:{oa:.4f}")
    writer.add_scalar("val/mIoU", miou, iteration)
    writer.add_scalar("val/mF1", mf1, iteration)
    writer.add_scalar("val/OA", oa, iteration)
    return miou


def main():
    config_path = os.environ.get("CONFIG_PATH", "config.yaml")
    cfg = load_config(config_path)
    device = set_device(cfg)

    os.makedirs(cfg["data"]["output_dir"], exist_ok=True)
    log_dir = cfg["logging"].get("log_dir", os.path.join(cfg["data"]["output_dir"], "logs"))
    tb_dir = cfg["logging"].get("tb_dir", os.path.join(cfg["data"]["output_dir"], "tensorboard"))
    ckpt_dir = cfg["logging"].get("checkpoint_dir", os.path.join(cfg["data"]["output_dir"], "checkpoints"))
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)
    logger = setup_logger(log_dir, cfg["logging"].get("log_file", "training.log"))
    writer = SummaryWriter(log_dir=tb_dir)

    ignore_index = int(cfg["data"].get("ignore_index", 255))
    model = DualEncoderSegModel(
        num_classes=cfg["data"]["num_classes"],
        backbone_name=cfg["model"].get("vmamba_backbone") or "",
        vmamba_family=cfg["model"].get("vmamba_family", "mambaout"),
        vmamba_variant=cfg["model"].get("vmamba_variant", "small"),
        fusion_type=cfg["model"]["fusion"],
        pretrained=cfg["model"]["pretrained"],
        nsst_channels=cfg["data"]["nsst_channels"],
        relation_prior_path=cfg["model"].get("relation_prior_path", ""),
    ).to(device)

    criterion = WeightedLovaszCrossEntropy(ignore_index=ignore_index, ce_weight=1.0, lovasz_weight=0.75)
    optimizer = create_optimizer(model, cfg)
    lambda_poly = lambda it: (1 - it / cfg["training"]["max_iters"]) ** cfg["training"].get("poly_power", 0.9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_poly)
    scaler = GradScaler(enabled=cfg["training"]["amp"])

    train_loader, val_loader = create_dataloaders(cfg)
    class_names = tuple(cfg["data"].get("class_names", []))

    start_iter = 0
    best_miou = 0.0
    if cfg["resume"]["checkpoint"]:
        checkpoint = torch.load(cfg["resume"]["checkpoint"], map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = checkpoint.get("iteration", 0)
        best_miou = checkpoint.get("best_miou", 0.0)
        scaler.load_state_dict(checkpoint.get("scaler", scaler.state_dict()))
        logger.info(f"Resumed from {cfg['resume']['checkpoint']} at iteration {start_iter}")

    accumulation_steps = max(1, cfg["training"].get("accumulation_steps", 1))
    print_interval = cfg["logging"]["print_interval"]
    val_interval = cfg["training"]["val_interval"]
    ckpt_interval = cfg["training"]["checkpoint_interval"]
    max_iters = cfg["training"]["max_iters"]

    train_iter = iter(train_loader)
    running_loss = 0.0
    pbar = tqdm(range(start_iter, max_iters), desc="Training", dynamic_ncols=True)
    for iteration in pbar:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        rgb = batch["rgb"].to(device, non_blocking=True)
        nsst = batch["nsst"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        
        # Debug: check mask values
        if iteration == 0:
            mask_vals = mask.unique()
            logging.info(f"First batch mask unique values: {mask_vals.cpu().numpy()}")
            logging.info(f"Mask min: {mask.min().item()}, max: {mask.max().item()}")

        with torch.amp.autocast('cuda', enabled=cfg["training"]["amp"]):
            outputs = model(rgb, nsst)
            if isinstance(outputs, tuple):
                logits, aux_logits = outputs
                loss_main = criterion(logits, mask)
                loss_aux = criterion(aux_logits, mask)
                loss = (loss_main + 0.4 * loss_aux) / accumulation_steps
            else:
                logits = outputs
                loss = criterion(logits, mask) / accumulation_steps

        scaler.scale(loss).backward()

        if (iteration + 1) % accumulation_steps == 0:
            if cfg["training"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        scheduler.step(iteration + 1)
        running_loss += loss.item()
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], iteration + 1)
        writer.add_scalar("train/loss", loss.item() * accumulation_steps, iteration + 1)

        if (iteration + 1) % print_interval == 0:
            avg_loss = running_loss / print_interval
            current_lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{current_lr:.6f}"})
            logger.info(f"Iter {iteration + 1}: loss={avg_loss:.4f}, lr={current_lr:.6f}")
            writer.add_scalar("train/loss_avg", avg_loss, iteration + 1)
            running_loss = 0.0

        if (iteration + 1) % val_interval == 0:
            miou = validate(
                model=model,
                val_loader=val_loader,
                device=device,
                num_classes=cfg["data"]["num_classes"],
                class_names=class_names,
                iteration=iteration + 1,
                ignore_index=ignore_index,
                logger=logger,
                writer=writer,
            )
            logger.info(f"Iteration {iteration + 1}: mIoU={miou:.4f}")
            if miou > best_miou:
                best_miou = miou
                save_checkpoint(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "iteration": iteration + 1,
                        "best_miou": best_miou,
                        "scaler": scaler.state_dict(),
                    },
                    os.path.join(ckpt_dir, "best.pth"),
                )

        if (iteration + 1) % ckpt_interval == 0:
            save_checkpoint(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iteration": iteration + 1,
                    "best_miou": best_miou,
                    "scaler": scaler.state_dict(),
                },
                os.path.join(ckpt_dir, f"iter_{iteration + 1}.pth"),
            )

    save_checkpoint(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": max_iters,
            "best_miou": best_miou,
            "scaler": scaler.state_dict(),
        },
        os.path.join(ckpt_dir, "last.pth"),
    )
    writer.close()


if __name__ == "__main__":
    main()
