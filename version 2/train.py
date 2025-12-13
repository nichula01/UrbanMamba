import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from model.dual_encoder_model import DualEncoderSegModel
from utils.augmentations import build_train_augmentor, build_val_augmentor
from utils.dataset import LoveDADataset
from utils.ema import ModelEMA
from utils.losses import CombinedLoss
from utils.class_weights import compute_class_histogram, make_class_weights
from utils.seg_loss import SegmentationLoss
from utils.metrics import intersection_and_union, mean_iou
from utils.nsst_transform import build_nsst_channel_indices


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_device(config: Dict[str, Any]) -> torch.device:
    device = config["device"].get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    return torch.device(device)


def build_param_groups(
    model: nn.Module,
    base_lr: float,
    backbone_lr_mult: float,
    weight_decay: float,
    no_decay_for_bias_norm: bool = True,
) -> List[Dict[str, Any]]:
    norm_layers = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.LayerNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    module_map = dict(model.named_modules())
    groups: Dict[str, List[torch.nn.Parameter]] = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    def is_backbone(name: str) -> bool:
        return name.startswith("rgb_encoder") or name.startswith("nsst_encoder")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        module_name = name.rsplit(".", 1)[0] if "." in name else ""
        module = module_map.get(module_name, None)
        is_norm = isinstance(module, norm_layers)
        is_bias = name.endswith(".bias")
        decay = not (is_norm or is_bias) if no_decay_for_bias_norm else True
        prefix = "backbone" if is_backbone(name) else "head"
        key = f"{prefix}_{'decay' if decay else 'no_decay'}"
        groups[key].append(param)

    param_groups: List[Dict[str, Any]] = []
    for key, params in groups.items():
        if not params:
            continue
        is_backbone_group = key.startswith("backbone")
        is_no_decay = key.endswith("no_decay")
        group_lr = base_lr * backbone_lr_mult if is_backbone_group else base_lr
        group_wd = 0.0 if is_no_decay and no_decay_for_bias_norm else weight_decay
        param_groups.append(
            {
                "params": params,
                "lr": group_lr,
                "weight_decay": group_wd,
                "name": key,
            }
        )
    return param_groups


class PolyWarmupLRScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_iters: int,
        warmup_iters: int,
        warmup_start_lr_mult: float,
        power: float,
        min_lr: float,
    ):
        self.optimizer = optimizer
        self.total_iters = total_iters
        self.warmup_iters = warmup_iters
        self.warmup_start_lr_mult = warmup_start_lr_mult
        self.power = power
        self.min_lr = min_lr
        self.initial_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self, cur_iter: int) -> List[float]:
        lrs: List[float] = []
        for base_lr, group in zip(self.initial_lrs, self.optimizer.param_groups):
            if cur_iter < self.warmup_iters:
                start_lr = base_lr * self.warmup_start_lr_mult
                end_lr = base_lr
                alpha = cur_iter / max(1, self.warmup_iters)
                lr = start_lr + (end_lr - start_lr) * alpha
            else:
                if self.total_iters <= self.warmup_iters:
                    lr = base_lr
                else:
                    t = min(1.0, (cur_iter - self.warmup_iters) / max(1, self.total_iters - self.warmup_iters))
                    lr = (base_lr - self.min_lr) * ((1 - t) ** self.power) + self.min_lr
            lr = max(lr, self.min_lr)
            group["lr"] = lr
            lrs.append(lr)
        return lrs


def create_dataloaders(
    cfg: Dict[str, Any],
    nsst_channel_indices: Optional[list] = None,
    nsst_channel_mode: str = "all",
) -> Tuple[DataLoader, DataLoader]:
    ignore_index = int(cfg["data"].get("ignore_index", 255))
    num_classes = int(cfg["data"]["num_classes"])
    nsst_noise = bool(cfg["training"].get("nsst_noise", False))
    nsst_standardize = bool(cfg["training"].get("nsst_standardize", False))
    nsst_noise_std = float(cfg["training"].get("nsst_noise_std", 0.05))
    nsst_normalization = cfg["data"].get("nsst_normalization", "per_sample")
    nsst_stats_path = cfg["data"].get("nsst_stats_path")
    class_aware_cfg = cfg["data"].get("class_aware_sampling", {})
    if class_aware_cfg.get("enabled"):
        class_aware_cfg["crop_size"] = cfg["data"]["crop_size"]
    train_aug = build_train_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
        color_jitter=True,
        nsst_noise=nsst_noise,
        nsst_standardize=nsst_standardize,
        nsst_noise_std=nsst_noise_std,
    )
    val_aug = build_val_augmentor(
        base_size=cfg["data"]["base_size"],
        crop_size=cfg["data"]["crop_size"],
        nsst_standardize=nsst_standardize,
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
        nsst_channel_indices=nsst_channel_indices,
        class_aware_sampling=class_aware_cfg,
    )
    train_dataset.nsst_channel_mode = nsst_channel_mode
    val_dataset = LoveDADataset(
        image_dir=cfg["data"]["val_image_dir"],
        mask_dir=cfg["data"]["val_mask_dir"],
        nsst_dir=cfg["data"]["val_nsst_dir"],
        transform=val_aug,
        num_classes=num_classes,
        ignore_index=ignore_index,
        nsst_normalization=nsst_normalization,
        nsst_stats_path=nsst_stats_path,
        nsst_channel_indices=nsst_channel_indices,
        class_aware_sampling=None,
    )
    val_dataset.nsst_channel_mode = nsst_channel_mode
    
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


def create_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    train_cfg = cfg["training"]
    base_lr = float(train_cfg.get("base_lr", train_cfg.get("lr", 1e-4)))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    betas = tuple(train_cfg.get("betas", (0.9, 0.999)))
    backbone_lr_mult = float(train_cfg.get("backbone_lr_mult", 0.1))
    no_decay = bool(train_cfg.get("no_decay_for_bias_norm", True))
    param_groups = build_param_groups(
        model,
        base_lr=base_lr,
        backbone_lr_mult=backbone_lr_mult,
        weight_decay=weight_decay,
        no_decay_for_bias_norm=no_decay,
    )
    logger = logging.getLogger("train_logger")
    if logger.handlers:
        counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in param_groups}
        total = sum(counts.values())
        logger.info(
            "Optimizer: AdamW | base_lr=%.6f backbone_lr_mult=%.3f weight_decay=%.4f | params total=%d backbone=%d head=%d",
            base_lr,
            backbone_lr_mult,
            weight_decay,
            total,
            counts.get("backbone_decay", 0) + counts.get("backbone_no_decay", 0),
            counts.get("head_decay", 0) + counts.get("head_no_decay", 0),
        )
        logger.info("Param groups (decay/no-decay): %s", counts)
    return torch.optim.AdamW(param_groups, lr=base_lr, betas=betas, weight_decay=weight_decay)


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
    output_dir: str,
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
    os.makedirs(output_dir, exist_ok=True)
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            rgb = batch["rgb"].to(device)
            nsst = batch["nsst"].to(device)
            mask = batch["mask"].to(device)
            logits = model(rgb, nsst)
            pred = logits.argmax(dim=1)
            inter, uni = intersection_and_union(pred, mask, num_classes=num_classes, ignore_index=ignore_index)
            intersections += inter
            unions += uni
            valid = mask != ignore_index
            correct_pixels += ((pred == mask) & valid).sum().item()
            labeled_pixels += valid.sum().item()

            # Save predictions (only save first image in batch)
            fname = batch["filename"][0]
            pred_np = pred[0].cpu().numpy().astype(np.uint8)
            save_path = os.path.join(output_dir, f"{fname}_it{iteration}.png")
            from PIL import Image  # local import

            Image.fromarray(pred_np).save(save_path)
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
    pred_dir = cfg["logging"].get("val_pred_dir", os.path.join(cfg["data"]["output_dir"], "val_preds"))
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)
    logger = setup_logger(log_dir, cfg["logging"].get("log_file", "training.log"))
    writer = SummaryWriter(log_dir=tb_dir)

    nsst_channel_mode = cfg["data"].get("nsst_channel_mode", "all")
    nsst_channel_indices_cfg = cfg["data"].get("nsst_channel_indices")
    raw_nsst_channels = int(cfg["data"].get("nsst_raw_channels", 27))
    nsst_channel_indices = build_nsst_channel_indices(
        mode=nsst_channel_mode,
        indices=nsst_channel_indices_cfg,
        raw_channels=raw_nsst_channels,
    )
    model_nsst_channels = len(nsst_channel_indices) if nsst_channel_indices else cfg["data"]["nsst_channels"]

    ignore_index = int(cfg["data"].get("ignore_index", 255))
    loss_cfg = cfg["training"].get("loss", {})
    loss_name = loss_cfg.get("name", "ce")
    model = DualEncoderSegModel(
        num_classes=cfg["data"]["num_classes"],
        backbone_name=cfg["model"].get("vmamba_backbone") or "",
        vmamba_family=cfg["model"].get("vmamba_family", "mambaout"),
        vmamba_variant=cfg["model"].get("vmamba_variant", "small"),
        fusion_type=cfg["model"]["fusion"],
        pretrained=cfg["model"]["pretrained"],
        pretrained_ckpt_path=cfg["model"].get("pretrained_ckpt_path"),
        strict_pretrained=cfg["model"].get("strict_pretrained", False),
        nsst_channels=model_nsst_channels,
    ).to(device)

    train_cfg = cfg["training"]
    base_lr = float(train_cfg.get("base_lr", train_cfg.get("lr", 1e-4)))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    backbone_lr_mult = float(train_cfg.get("backbone_lr_mult", 0.1))
    warmup_iters = int(train_cfg.get("warmup_iters", 0))
    max_iters = int(train_cfg["max_iters"])
    warmup_start_lr_mult = float(train_cfg.get("warmup_start_lr_mult", 0.1))
    poly_power = float(train_cfg.get("poly_power", 0.9))
    min_lr = float(train_cfg.get("min_lr", 1e-6))
    ema_cfg = train_cfg.get("ema", {})
    ema_enabled = bool(ema_cfg.get("enabled", False))
    ema_decay = float(ema_cfg.get("decay", 0.9999))
    ema_start = int(ema_cfg.get("start_iter", warmup_iters))

    assert max_iters > warmup_iters, "max_iters must be greater than warmup_iters"
    assert 0 < backbone_lr_mult <= 1.0, "backbone_lr_mult must be in (0,1]"
    assert 0 < min_lr < base_lr, "min_lr must be less than base_lr"

    logger.info(
        "Optimizer: AdamW | base_lr=%.6f backbone_lr_mult=%.3f weight_decay=%.4f warmup_iters=%d warmup_start_lr_mult=%.3f max_iters=%d poly_power=%.3f min_lr=%.2e",
        base_lr,
        backbone_lr_mult,
        weight_decay,
        warmup_iters,
        warmup_start_lr_mult,
        max_iters,
        poly_power,
        min_lr,
    )
    logger.info(
        "EMA enabled: %s | decay=%.5f | start_iter=%d",
        ema_enabled,
        ema_decay,
        ema_start,
    )

    optimizer = create_optimizer(model, cfg)
    scheduler = PolyWarmupLRScheduler(
        optimizer=optimizer,
        total_iters=max_iters,
        warmup_iters=warmup_iters,
        warmup_start_lr_mult=warmup_start_lr_mult,
        power=poly_power,
        min_lr=min_lr,
    )
    scaler = GradScaler(enabled=cfg["training"]["amp"])
    ema = ModelEMA(model, decay=ema_decay) if ema_enabled else None

    train_loader, val_loader = create_dataloaders(
        cfg,
        nsst_channel_indices=nsst_channel_indices,
        nsst_channel_mode=nsst_channel_mode,
    )
    class_names = tuple(cfg["data"].get("class_names", []))

    # Compute class weights if needed
    class_weights = None
    cw_mode = loss_cfg.get("class_weighting", "none")
    cw_path = loss_cfg.get("class_weights_path", "")
    if loss_name != "ce":
        cw_needed = cw_mode != "none" or cw_path
    else:
        cw_needed = cw_mode != "none" or cw_path
    if cw_needed:
        logger.info("Computing class weights with mode=%s", cw_mode)
        hist = compute_class_histogram(
            train_loader,
            num_classes=cfg["data"]["num_classes"],
            ignore_index=ignore_index,
            max_batches=200,
        )
        class_weights = make_class_weights(hist, mode=cw_mode, class_weights_path=cw_path)
        if class_weights is not None:
            logger.info("Class histogram: %s", hist.tolist())
            probs = hist / (hist.sum() + 1e-10)
            logger.info("Class probabilities: %s", probs.tolist())
            logger.info("Class weights (mean=%.4f): %s", class_weights.float().mean().item(), class_weights.tolist())
            class_weights = class_weights.to(device)
        else:
            logger.info("No class weights applied.")

    if loss_name == "ce":
        criterion = CombinedLoss(ignore_index=ignore_index)
    else:
        criterion = SegmentationLoss(
            num_classes=cfg["data"]["num_classes"],
            ignore_index=ignore_index,
            ce_weight=float(loss_cfg.get("ce_weight", 0.7)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.3)),
            class_weights=class_weights,
            dice_smooth=float(loss_cfg.get("dice_smooth", 1.0)),
            dice_eps=float(loss_cfg.get("dice_eps", 1e-6)),
        )

    start_iter = 0
    best_miou = 0.0
    if cfg["resume"]["checkpoint"]:
        checkpoint = torch.load(cfg["resume"]["checkpoint"], map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = checkpoint.get("iteration", 0)
        best_miou = checkpoint.get("best_miou", 0.0)
        scaler.load_state_dict(checkpoint.get("scaler", scaler.state_dict()))
        if ema is not None and "ema" in checkpoint:
            ema.load_state_dict(checkpoint["ema"])
            logger.info("Loaded EMA weights from checkpoint.")
        logger.info(f"Resumed from {cfg['resume']['checkpoint']} at iteration {start_iter}")

    accumulation_steps = max(1, cfg["training"].get("accumulation_steps", 1))
    print_interval = cfg["logging"]["print_interval"]
    val_interval = cfg["training"]["val_interval"]
    ckpt_interval = cfg["training"]["checkpoint_interval"]

    train_iter = iter(train_loader)
    running_loss = 0.0
    pbar = tqdm(range(start_iter, max_iters), desc="Training", dynamic_ncols=True)
    for iteration in pbar:
        scheduler.step(iteration)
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
            raw_ch = getattr(train_loader.dataset, "raw_nsst_channels", None)
            selected_ch = nsst.shape[1]
            expected_ch = getattr(model.nsst_encoder, "in_channels", selected_ch)
            logger.info(
                "NSST raw=%s, selected=%d, mode=%s, indices=%s",
                raw_ch if raw_ch is not None else "unknown",
                selected_ch,
                nsst_channel_mode,
                nsst_channel_indices if nsst_channel_indices is not None else "all",
            )
            if selected_ch != expected_ch:
                raise ValueError(
                    f"NSST channels mismatch: got {selected_ch} from dataset, expected {expected_ch} for model."
                )
            if getattr(train_loader.dataset, "class_aware_enabled", False):
                rare_fracs = getattr(train_loader.dataset, "_debug_stats", {}).get("rare_fracs", [])
                if rare_fracs:
                    logger.info(
                        "Class-aware sampling debug: rare_fracs_mean=%.4f samples=%d",
                        float(np.mean(rare_fracs)),
                        len(rare_fracs),
                    )
        if getattr(train_loader.dataset, "class_aware_enabled", False) and (iteration + 1) == 200:
            stats = getattr(train_loader.dataset, "_debug_stats", {})
            rare_fracs = np.array(stats.get("rare_fracs", []), dtype=np.float32)
            used = stats.get("used_oversample", 0)
            samples = stats.get("samples", 1)
            if rare_fracs.size > 0:
                logger.info(
                    "Class-aware sampling summary @200: mean=%.4f median=%.4f p90=%.4f >=min=%.2f%% oversample_used=%.2f%%",
                    float(np.mean(rare_fracs)),
                    float(np.median(rare_fracs)),
                    float(np.percentile(rare_fracs, 90)),
                    100.0 * float(np.mean(rare_fracs >= train_loader.dataset.min_rare_fraction))
                    if hasattr(train_loader.dataset, "min_rare_fraction")
                    else 0.0,
                    100.0 * used / max(samples, 1),
                )

        with torch.amp.autocast('cuda', enabled=cfg["training"]["amp"]):
            logits = model(rgb, nsst)
            if loss_name == "ce":
                loss = criterion(logits, mask) / accumulation_steps
                loss_ce = loss
                loss_dice = None
            else:
                loss_total, loss_dict = criterion(logits, mask)
                loss = loss_total / accumulation_steps
                loss_ce = loss_dict["loss_ce"]
                loss_dice = loss_dict["loss_dice"]

        scaler.scale(loss).backward()

        if (iteration + 1) % accumulation_steps == 0:
            if cfg["training"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if ema is not None and (iteration + 1) >= ema_start:
            ema.update(model)

        running_loss += loss.item()
        lr_backbone = next((g["lr"] for g in optimizer.param_groups if g.get("name") == "backbone_decay"), optimizer.param_groups[0]["lr"])
        lr_head = next((g["lr"] for g in optimizer.param_groups if g.get("name") == "head_decay"), optimizer.param_groups[0]["lr"])
        writer.add_scalar("train/lr_backbone", lr_backbone, iteration + 1)
        writer.add_scalar("train/lr_head", lr_head, iteration + 1)
        writer.add_scalar("train/loss", loss.item() * accumulation_steps, iteration + 1)
        if loss_dice is not None:
            writer.add_scalar("train/loss_ce", loss_ce.item(), iteration + 1)
            writer.add_scalar("train/loss_dice", loss_dice.item(), iteration + 1)

        if (iteration + 1) % print_interval == 0:
            avg_loss = running_loss / print_interval
            current_lr = lr_head
            pbar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{current_lr:.6f}"})
            logger.info(
                f"Iter {iteration + 1}: loss={avg_loss:.4f}, lr_head={lr_head:.6f}, lr_backbone={lr_backbone:.6f}"
            )
            writer.add_scalar("train/loss_avg", avg_loss, iteration + 1)
            running_loss = 0.0

        if (iteration + 1) % val_interval == 0:
            if ema is not None:
                logger.info("Evaluating with EMA weights at iter %d", iteration + 1)
                ema.apply_to(model)
            miou = validate(
                model=model,
                val_loader=val_loader,
                device=device,
                num_classes=cfg["data"]["num_classes"],
                class_names=class_names,
                output_dir=pred_dir,
                iteration=iteration + 1,
                ignore_index=ignore_index,
                logger=logger,
                writer=writer,
            )
            if ema is not None:
                ema.restore(model)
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
                        "ema": ema.state_dict() if ema is not None else None,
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
                    "ema": ema.state_dict() if ema is not None else None,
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
            "ema": ema.state_dict() if ema is not None else None,
        },
        os.path.join(ckpt_dir, "last.pth"),
    )
    writer.close()


if __name__ == "__main__":
    main()
