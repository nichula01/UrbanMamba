"""
Lightweight NSST-inspired 27-channel transform.
Approximates multi-scale, multi-orientation responses with fixed filters.
"""

from typing import Iterable, List, Optional, Sequence

import numpy as np
try:
    import cv2
except ImportError as exc:  # pragma: no cover
    cv2 = None
    _cv2_import_error = exc
else:
    _cv2_import_error = None


def _directional_kernels() -> List[np.ndarray]:
    # 3x3 directional edge kernels
    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    k45 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float32)
    k135 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], dtype=np.float32)
    k_lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    k_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    k_emboss = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
    k_prex = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    k_prey = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    return [kx, ky, k45, k135, k_lap, k_sharp, k_emboss, k_prex, k_prey]


def compute_nsst27(rgb: np.ndarray, scales: Iterable[float] = (1.0, 2.0, 4.0)) -> np.ndarray:
    """
    Compute a 27-channel NSST-like feature stack from an RGB image.

    Args:
        rgb: HWC uint8 or float image in range [0, 255] or [0, 1].
        scales: Gaussian blur sigmas per scale.

    Returns:
        np.ndarray of shape (27, H, W) float32.
    """
    if cv2 is None:
        raise ImportError("opencv-python is required for NSST pre-computation") from _cv2_import_error
    if rgb.dtype != np.float32:
        rgb_f = rgb.astype(np.float32)
    else:
        rgb_f = rgb
    if rgb_f.max() > 1.5:
        rgb_f = rgb_f / 255.0
    gray = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2GRAY)
    kernels = _directional_kernels()
    features: List[np.ndarray] = []
    for sigma in scales:
        blurred = cv2.GaussianBlur(gray, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        for k in kernels:
            resp = cv2.filter2D(blurred, -1, k, borderType=cv2.BORDER_REFLECT)
            features.append(resp)
    nsst = np.stack(features, axis=0).astype(np.float32)
    return nsst


def build_nsst_channel_indices(
    mode: str = "all",
    indices: Optional[Sequence[int]] = None,
    raw_channels: int = 27,
) -> Optional[List[int]]:
    """
    Build a list of NSST channel indices based on a mode or explicit indices.

    Modes:
        - "all": return None (no slicing)
        - "edge12": select 4 edge-like kernels per scale -> 12 channels total
    If `indices` is provided, it takes precedence over `mode`.
    """
    if indices is not None:
        idx_list = list(indices)
    else:
        mode = (mode or "all").lower()
        if mode == "all":
            return None
        if mode == "edge12":
            # 4 edge-ish kernels per scale: kx, ky, k45, k135
            idx_list = [0, 1, 2, 3, 9, 10, 11, 12, 18, 19, 20, 21]
        else:
            raise ValueError(f"Unsupported nsst channel mode '{mode}'.")

    if len(idx_list) != len(set(idx_list)):
        raise ValueError(f"NSST channel indices must be unique; got {idx_list}")
    if any(i < 0 or i >= raw_channels for i in idx_list):
        raise ValueError(f"NSST channel indices {idx_list} out of range [0, {raw_channels - 1}]")
    idx_list = sorted(idx_list)
    return idx_list


__all__ = ["compute_nsst27", "build_nsst_channel_indices"]
