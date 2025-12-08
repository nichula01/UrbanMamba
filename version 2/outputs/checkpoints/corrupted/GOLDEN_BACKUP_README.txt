╔══════════════════════════════════════════════════════════════════╗
║                    GOLDEN BACKUP CHECKPOINT                       ║
╚══════════════════════════════════════════════════════════════════╝

File: GOLDEN_BACKUP_iter_5000_mIoU_66.96.pth
Created: December 7, 2025
Size: 1.2 GB

TRAINING DETAILS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Iteration: 5,000 / 25,000
• Training Loss: 0.3342
• Validation mIoU: 66.96%
• Overall Accuracy: 92.92%

PER-CLASS PERFORMANCE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Class           │  mF1    │  IoU     │  Performance
────────────────┼─────────┼──────────┼────────────────────
Background      │ 96.40%  │ 93.04%   │ ✅ Excellent
Building        │ 85.57%  │ 74.78%   │ ✅ Very Good
Road            │ 77.95%  │ 63.87%   │ ✅ Good
Water           │ 68.24%  │ 51.79%   │ ⚠️  Moderate
Barren          │ 57.13%  │ 39.98%   │ ⚠️  Moderate (rare)
Forest          │ 64.97%  │ 48.12%   │ ⚠️  Moderate
Agricultural    │ 98.54%  │ 97.13%   │ ✅ Excellent

CONFIGURATION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Model: Dual Encoder (VMamba Small + NSST CNN)
• Fusion: Gated fusion with SE attention
• Decoder: UPerNet
• Classes: 7 (Background, Building, Road, Water, Barren, Forest, Agricultural)
• Input: 512×512 RGB + 27-channel NSST
• Batch Size: 12
• Workers: 6
• Learning Rate: 0.000095
• Loss: Combined CE + Dice (ignore_index=255)

DATASET:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Train: 5,044 samples (Urban + Rural)
• Val: 3,338 samples (Urban + Rural)
• Label Remapping: LoveDA 0→255 (ignored), 1-7→0-6

WHY THIS IS "GOLDEN":
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ Proper 7-class configuration (fixed from 8)
✓ Correct label remapping (NoData → ignore)
✓ Strong validation performance (67% mIoU)
✓ Stable training (smooth loss curve)
✓ Competitive results for LoveDA benchmark
✓ Before any experimental changes

USAGE:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Load for inference:
python sliding_window_inference.py \
    --image large_image.png \
    --checkpoint outputs/checkpoints/GOLDEN_BACKUP_iter_5000_mIoU_66.96.pth \
    --num-classes 7

# Resume training:
CUDA_VISIBLE_DEVICES=1 python train.py \
    --resume outputs/checkpoints/GOLDEN_BACKUP_iter_5000_mIoU_66.96.pth

# Validate on test set:
python validate.py \
    --checkpoint outputs/checkpoints/GOLDEN_BACKUP_iter_5000_mIoU_66.96.pth

CHECKSUM:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MD5: 3620a1ed720cde3984e04e2ff6d00d48

NOTES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Keep this backup safe - it represents a stable baseline
• Do not overwrite this file
• Use for comparisons with future experiments
• Good starting point for fine-tuning or transfer learning

