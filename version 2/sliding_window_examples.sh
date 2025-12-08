"""
Example usage script for sliding window inference
"""

# Example 1: Inference on a single large image
python sliding_window_inference.py \
    --image /path/to/large_satellite_image.png \
    --checkpoint outputs/checkpoints/best_model.pth \
    --window-size 512 \
    --stride 384 \
    --output results/prediction.png

# Example 2: Custom overlap (stride=256 gives 50% overlap)
python sliding_window_inference.py \
    --image test_image.tif \
    --checkpoint outputs/checkpoints/checkpoint_iter_20000.pth \
    --window-size 512 \
    --stride 256 \
    --alpha 0.6

# Example 3: Using GPU 1
CUDA_VISIBLE_DEVICES=1 python sliding_window_inference.py \
    --image /storage2/test_data/scene_001.png \
    --checkpoint outputs/checkpoints/best_model.pth \
    --device cuda

# Why Sliding Window?
# - 1024x1024 image → resizing to 512x512 loses 75% of pixels
# - Small objects (cars, narrow roads) disappear
# - Sliding window preserves full resolution
# - Overlap + Gaussian blending = smooth predictions
