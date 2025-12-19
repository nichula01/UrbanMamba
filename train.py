"""
train.py — Iteration-based training loop for NSST-Mamba.

Features:
- AdamW with differential learning rates (backbone vs head)
- Polynomial decay scheduler
- Mixed precision training (AMP)
- Validation every VAL_INTERVAL iterations
- Checkpoint saving with best model tracking
- TensorBoard logging
"""

import os
import sys
import argparse
import logging
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

# Local imports
from config import Config, cfg
from model import NSSTMamba
from dataset import LovedaDataset, build_dataloaders
from losses import TriBraidLoss
from utils import (
    SegmentationEvaluator,
    AverageMeter,
    PolynomialDecay,
    create_optimizer_with_differential_lr,
    format_metrics_table,
    save_checkpoint,
    load_checkpoint
)


def setup_logging(output_dir: str) -> logging.Logger:
    """Setup logging to file and console."""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(output_dir, f"train_{timestamp}.log")
    
    # Create logger
    logger = logging.getLogger("NSSTMamba")
    logger.setLevel(logging.INFO)
    
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def create_dataloaders(config: Config) -> tuple:
    """Create training and validation dataloaders using build_dataloaders."""
    return build_dataloaders(config)


def infinite_dataloader(dataloader):
    """Create infinite iterator from dataloader."""
    while True:
        for batch in dataloader:
            yield batch


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    evaluator: SegmentationEvaluator,
    device: torch.device,
    logger: logging.Logger
) -> dict:
    """
    Run validation and compute metrics.
    
    Args:
        model: Model in eval mode
        val_loader: Validation dataloader
        criterion: Loss function
        evaluator: Segmentation evaluator
        device: Torch device
        logger: Logger instance
        
    Returns:
        Dictionary of metrics
    """
    model.eval()
    evaluator.reset()
    
    loss_meter = AverageMeter()
    
    for batch_idx, batch in enumerate(val_loader):
        rgb = batch['rgb'].to(device, non_blocking=True)
        nsst = batch['nsst'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        
        # Forward pass (no amp during validation for stability)
        with autocast(enabled=True):
            outputs = model(rgb, nsst)
            if isinstance(outputs, dict):
                main_out = outputs.get('main') or outputs.get('out') or outputs.get('logits')
            elif isinstance(outputs, (list, tuple)):
                main_out = outputs[0]
            else:
                main_out = outputs
            
            # Resize main output to match mask if needed
            if main_out.shape[-2:] != mask.shape[-2:]:
                main_out_resized = F.interpolate(
                    main_out,
                    size=mask.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            else:
                main_out_resized = main_out
        
        # Get predictions
        pred = main_out_resized.argmax(dim=1)
        
        # Update evaluator
        evaluator.update(pred, mask)
        
        # Compute loss for logging
        loss, _ = criterion(outputs, mask)
        loss_meter.update(loss.item())
    
    # Get metrics
    metrics = evaluator.get_metrics()
    metrics['val_loss'] = loss_meter.avg
    
    # Log formatted table
    logger.info("\n" + format_metrics_table(metrics))
    
    model.train()
    return metrics


def train(config: Config, args):
    """Main training function."""
    # Setup
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    
    # Create output directories
    output_dir = os.path.join(config.OUTPUT_DIR, args.exp_name)
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    tensorboard_dir = os.path.join(output_dir, 'tensorboard')
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    
    # Setup logging
    logger = setup_logging(output_dir)
    logger.info(f"Training NSST-Mamba on device: {device}")
    logger.info(f"Output directory: {output_dir}")
    
    # TensorBoard writer
    writer = SummaryWriter(tensorboard_dir)
    
    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(config)
    logger.info(f"Train samples: {len(train_loader.dataset)}")
    logger.info(f"Val samples: {len(val_loader.dataset)}")
    
    # Create model
    logger.info("Creating model...")
    model = NSSTMamba(
        num_classes=config.NUM_CLASSES,
        nsst_channels=config.NSST_CHANNELS,
        weights_path=config.WEIGHTS_PATH
    )
    model = model.to(device)
    
    # Log model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Create optimizer with differential LR
    optimizer = create_optimizer_with_differential_lr(
        model,
        lr_backbone=config.LR_BACKBONE,
        lr_head=config.LR_HEAD,
        weight_decay=config.WEIGHT_DECAY
    )
    
    # Create scheduler
    scheduler = PolynomialDecay(
        optimizer,
        max_iters=config.MAX_ITERS,
        power=0.9,
        min_lr=1e-6
    )
    
    # Create loss function
    criterion = TriBraidLoss(
        ignore_index=255,
        focal_gamma=2.0,
        boundary_weight=0.5,
        deep_supervision_weights=(1.0, config.AUX_WEIGHT, 0.0)
    )
    
    # Create evaluator
    evaluator = SegmentationEvaluator(
        num_classes=config.NUM_CLASSES,
        device=device
    )
    
    # AMP scaler
    scaler = GradScaler()
    
    # Resume from checkpoint if specified
    start_iter = 0
    best_miou = 0.0
    
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        start_iter, metrics = load_checkpoint(
            args.resume,
            model,
            optimizer,
            device
        )
        best_miou = metrics.get('mIoU', 0.0)
        logger.info(f"Resumed from iteration {start_iter}, best mIoU: {best_miou:.4f}")
    
    # Create infinite dataloader iterator
    train_iter = infinite_dataloader(train_loader)
    
    # Training meters
    loss_meter = AverageMeter()
    
    # Training loop
    logger.info(f"Starting training from iteration {start_iter}")
    logger.info(f"Max iterations: {config.MAX_ITERS}")
    logger.info(f"Validation interval: {config.VAL_INTERVAL}")
    
    model.train()
    
    for iteration in range(start_iter, config.MAX_ITERS):
        # Get next batch
        batch = next(train_iter)
        
        rgb = batch['rgb'].to(device, non_blocking=True)
        nsst = batch['nsst'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        
        # Update learning rate
        scheduler.step(iteration)
        
        # Forward pass with AMP
        optimizer.zero_grad()
        
        with autocast(enabled=True):
            outputs = model(rgb, nsst)
            loss, loss_dict = criterion(outputs, mask)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        
        # Update meters
        loss_meter.update(loss.item())
        
        # Logging
        if (iteration + 1) % config.LOG_INTERVAL == 0:
            current_lr = scheduler.get_lr()
            logger.info(
                f"Iter [{iteration + 1}/{config.MAX_ITERS}] "
                f"Loss: {loss_meter.avg:.4f} "
                f"LR_backbone: {current_lr[0]:.2e} "
                f"LR_head: {current_lr[1]:.2e}"
            )
            
            # TensorBoard logging
            writer.add_scalar('train/loss', loss_meter.avg, iteration + 1)
            writer.add_scalar('train/loss_lovasz', loss_dict['lovasz'], iteration + 1)
            writer.add_scalar('train/loss_focal', loss_dict['focal'], iteration + 1)
            writer.add_scalar('train/loss_boundary', loss_dict['boundary'], iteration + 1)
            writer.add_scalar('train/lr_backbone', current_lr[0], iteration + 1)
            writer.add_scalar('train/lr_head', current_lr[1], iteration + 1)
            
            loss_meter.reset()
        
        # Validation
        if (iteration + 1) % config.VAL_INTERVAL == 0:
            logger.info(f"\n{'='*60}")
            logger.info(f"Validation at iteration {iteration + 1}")
            logger.info(f"{'='*60}")
            
            metrics = validate(
                model, val_loader, criterion,
                evaluator, device, logger
            )
            
            # TensorBoard logging
            writer.add_scalar('val/mIoU', metrics['mIoU'], iteration + 1)
            writer.add_scalar('val/mF1', metrics['mF1'], iteration + 1)
            writer.add_scalar('val/OA', metrics['OA'], iteration + 1)
            writer.add_scalar('val/loss', metrics['val_loss'], iteration + 1)
            
            for i, class_name in enumerate(config.CLASS_NAMES):
                writer.add_scalar(
                    f'val_iou/{class_name}',
                    metrics['per_class_iou'][i],
                    iteration + 1
                )
            
            # Save checkpoint
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'checkpoint_iter_{iteration + 1}.pth'
            )
            save_checkpoint(
                model, optimizer, iteration + 1, metrics, checkpoint_path
            )
            logger.info(f"Saved checkpoint: {checkpoint_path}")
            
            # Save best model
            if metrics['mIoU'] > best_miou:
                best_miou = metrics['mIoU']
                best_path = os.path.join(checkpoint_dir, 'best.pth')
                save_checkpoint(
                    model, optimizer, iteration + 1, metrics, best_path
                )
                logger.info(f"New best mIoU: {best_miou:.4f}, saved to {best_path}")
            
            model.train()
    
    # Final save
    final_path = os.path.join(checkpoint_dir, 'final.pth')
    save_checkpoint(model, optimizer, config.MAX_ITERS, metrics, final_path)
    logger.info(f"Training complete. Final model saved to {final_path}")
    logger.info(f"Best mIoU achieved: {best_miou:.4f}")
    
    writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train NSST-Mamba')
    parser.add_argument(
        '--gpu', type=int, default=0,
        help='GPU device ID (default: 0)'
    )
    parser.add_argument(
        '--exp-name', type=str, default='exp1',
        help='Experiment name for output directory'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--data-root', type=str, default=None,
        help='Override data root directory'
    )
    
    args = parser.parse_args()
    
    # Load config
    config = Config()
    
    # Override config if arguments provided
    if args.data_root:
        config.DATA_ROOT = args.data_root
    
    # Validate paths
    if not os.path.exists(config.DATA_ROOT):
        raise ValueError(f"Data root not found: {config.DATA_ROOT}")
    
    if not os.path.exists(config.WEIGHTS_PATH):
        print(f"Warning: Pretrained weights not found: {config.WEIGHTS_PATH}")
        print("Training will start from scratch.")
    
    # Start training
    train(config, args)


if __name__ == '__main__':
    main()
