"""
Sliding Window Inference for Large Satellite Images

This script performs inference on high-resolution satellite images using sliding window
approach to preserve spatial detail without resizing. Patches are processed with overlap
and predictions are stitched together with proper blending.

Usage:
    python sliding_window_inference.py --image path/to/image.png --checkpoint path/to/model.pth
"""

import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model.dual_encoder_model import DualEncoderSegModel
from utils.nsst_transform import compute_nsst27


def sliding_window_inference(
    image: np.ndarray,
    model: torch.nn.Module,
    window_size: int = 512,
    stride: int = 384,
    num_classes: int = 8,
    device: str = "cuda",
) -> np.ndarray:
    """
    Perform sliding window inference on a large image.
    
    Args:
        image: Input RGB image (H, W, 3) in range [0, 255]
        model: Trained segmentation model
        window_size: Size of sliding window (default: 512)
        stride: Stride for sliding window (default: 384, gives 25% overlap)
        num_classes: Number of segmentation classes
        device: Device to run inference on
    
    Returns:
        Prediction mask (H, W) with class indices
    """
    h, w = image.shape[:2]
    
    # Initialize accumulation arrays
    pred_sum = np.zeros((h, w, num_classes), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)
    
    # Generate window positions
    y_positions = list(range(0, h - window_size + 1, stride))
    if y_positions[-1] + window_size < h:
        y_positions.append(h - window_size)
    
    x_positions = list(range(0, w - window_size + 1, stride))
    if x_positions[-1] + window_size < w:
        x_positions.append(w - window_size)
    
    total_windows = len(y_positions) * len(x_positions)
    print(f"Processing {total_windows} windows ({len(y_positions)}x{len(x_positions)})...")
    
    model.eval()
    with torch.no_grad():
        for i, y in enumerate(y_positions):
            for j, x in enumerate(x_positions):
                # Extract window
                window = image[y:y+window_size, x:x+window_size]
                
                # Compute NSST features for window
                nsst = compute_nsst27(window)  # (27, H, W)
                
                # Prepare tensors
                rgb_tensor = torch.from_numpy(window).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
                nsst_tensor = torch.from_numpy(nsst).float().unsqueeze(0).to(device)
                
                # Predict
                logits = model(rgb_tensor, nsst_tensor)  # (1, num_classes, H, W)
                probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()  # (num_classes, H, W)
                probs = probs.transpose(1, 2, 0)  # (H, W, num_classes)
                
                # Accumulate predictions with Gaussian weighting for smooth blending
                weight = create_gaussian_weight(window_size, window_size)
                pred_sum[y:y+window_size, x:x+window_size] += probs * weight[..., None]
                count_map[y:y+window_size, x:x+window_size] += weight
                
                if (i * len(x_positions) + j + 1) % 10 == 0:
                    print(f"  Progress: {i * len(x_positions) + j + 1}/{total_windows}")
    
    # Average predictions
    pred_sum /= np.maximum(count_map[..., None], 1e-8)
    prediction = np.argmax(pred_sum, axis=-1).astype(np.uint8)
    
    return prediction


def create_gaussian_weight(h: int, w: int, sigma: float = 0.3) -> np.ndarray:
    """
    Create a 2D Gaussian weight map for smooth blending.
    
    Args:
        h: Height of weight map
        w: Width of weight map
        sigma: Standard deviation relative to size (default: 0.3)
    
    Returns:
        Gaussian weight map (H, W) with values in [0, 1]
    """
    center_y, center_x = h // 2, w // 2
    sigma_y, sigma_x = sigma * h, sigma * w
    
    y = np.arange(h)
    x = np.arange(w)
    yy, xx = np.meshgrid(y, x, indexing='ij')
    
    weight = np.exp(-((yy - center_y)**2 / (2 * sigma_y**2) + (xx - center_x)**2 / (2 * sigma_x**2)))
    return weight


def visualize_prediction(
    image: np.ndarray,
    prediction: np.ndarray,
    save_path: str,
    alpha: float = 0.5
):
    """
    Visualize prediction overlayed on original image.
    
    Args:
        image: Original RGB image (H, W, 3)
        prediction: Prediction mask (H, W)
        save_path: Path to save visualization
        alpha: Transparency of overlay (0=transparent, 1=opaque)
    """
    # Color map for 8 classes (LOVEDA)
    color_map = np.array([
        [128, 128, 128],  # 0: Background - Gray
        [255, 0, 0],      # 1: Building - Red
        [255, 255, 0],    # 2: Road - Yellow
        [0, 0, 255],      # 3: Water - Blue
        [139, 69, 19],    # 4: Barren - Brown
        [0, 128, 0],      # 5: Forest - Dark Green
        [144, 238, 144],  # 6: Agricultural - Light Green
        [0, 0, 0],        # 7: Boundary/Other - Black
    ], dtype=np.uint8)
    
    # Create colored mask
    colored_mask = color_map[prediction]
    
    # Blend with original image
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    
    # Save
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Visualization saved to: {save_path}")
    
    # Also save raw prediction
    pred_path = save_path.replace('.png', '_raw.png')
    cv2.imwrite(pred_path, prediction)
    print(f"Raw prediction saved to: {pred_path}")


def main():
    parser = argparse.ArgumentParser(description="Sliding Window Inference for Satellite Images")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output", type=str, default=None, help="Output path (default: input_name_pred.png)")
    parser.add_argument("--window-size", type=int, default=512, help="Window size (default: 512)")
    parser.add_argument("--stride", type=int, default=384, help="Stride for sliding window (default: 384)")
    parser.add_argument("--num-classes", type=int, default=8, help="Number of classes (default: 8)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (default: cuda)")
    parser.add_argument("--vmamba-variant", type=str, default="small", help="VMamba variant (default: small)")
    parser.add_argument("--fusion-type", type=str, default="gated", help="Fusion type (default: gated)")
    parser.add_argument("--alpha", type=float, default=0.5, help="Overlay transparency (default: 0.5)")
    
    args = parser.parse_args()
    
    # Load image
    print(f"Loading image: {args.image}")
    image = cv2.imread(args.image)
    if image is None:
        raise ValueError(f"Failed to load image: {args.image}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    print(f"Image size: {w}x{h}")
    
    # Initialize model
    print("Initializing model...")
    model = DualEncoderSegModel(
        num_classes=args.num_classes,
        vmamba_family="vmamba",
        vmamba_variant=args.vmamba_variant,
        fusion_type=args.fusion_type,
        pretrained=False
    ).to(args.device)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
        print(f"Loaded checkpoint from iteration {checkpoint.get('iteration', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    # Run inference
    print("Running sliding window inference...")
    prediction = sliding_window_inference(
        image=image,
        model=model,
        window_size=args.window_size,
        stride=args.stride,
        num_classes=args.num_classes,
        device=args.device
    )
    
    # Save results
    if args.output is None:
        base_name = os.path.splitext(os.path.basename(args.image))[0]
        args.output = f"{base_name}_pred.png"
    
    print("Saving results...")
    visualize_prediction(image, prediction, args.output, alpha=args.alpha)
    
    print("Done!")


if __name__ == "__main__":
    main()
