"""
NSST-Mamba v2 — Production-grade Semantic Segmentation System

This package implements the NSST-Mamba architecture for remote sensing
image segmentation on the LOVEDA dataset.
"""

from .config import Config
from .model import NSSTMamba
from .dataset import LovedaDataset, get_train_transforms, get_val_transforms
from .losses import TriBraidLoss, LovaszSoftmaxV1, FocalLoss, BoundaryLoss
from .utils import (
    SegmentationEvaluator,
    PolynomialDecay,
    AverageMeter,
    create_optimizer_with_differential_lr,
    format_metrics_table,
    save_checkpoint,
    load_checkpoint
)

__all__ = [
    'Config',
    'NSSTMamba',
    'LovedaDataset',
    'get_train_transforms',
    'get_val_transforms',
    'TriBraidLoss',
    'LovaszSoftmaxV1',
    'FocalLoss',
    'BoundaryLoss',
    'SegmentationEvaluator',
    'PolynomialDecay',
    'AverageMeter',
    'create_optimizer_with_differential_lr',
    'format_metrics_table',
    'save_checkpoint',
    'load_checkpoint',
]

__version__ = '2.0.0'
