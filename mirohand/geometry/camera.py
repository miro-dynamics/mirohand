"""Camera intrinsics for image resizing and padding."""

from __future__ import annotations

import numpy as np


def resize_and_pad_intrinsics(
    K: np.ndarray,
    source_hw: tuple[int, int],
    resized_hw: tuple[int, int],
    pad_left_top: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Update K for anisotropic resize followed by left/top pixel padding."""

    source_h, source_w = source_hw
    resized_h, resized_w = resized_hw
    pad_left, pad_top = pad_left_top
    if min(source_h, source_w, resized_h, resized_w) <= 0:
        raise ValueError("Image sizes must be positive")
    out = np.asarray(K, dtype=np.float32).copy()
    sx = resized_w / source_w
    sy = resized_h / source_h
    out[0, 0] *= sx
    out[0, 2] = out[0, 2] * sx + pad_left
    out[1, 1] *= sy
    out[1, 2] = out[1, 2] * sy + pad_top
    return out
