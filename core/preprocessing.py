"""Turns RGB face crops into normalised model input tensors (shared by evaluation and the app)."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

import config


def center_crop(rgb: np.ndarray, size: int, crop_size: int = config.CROP_SIZE) -> np.ndarray:
    """Resize so the short side equals `crop_size`, then take the central `size` x `size` patch."""
    h, w = rgb.shape[:2]
    if min(h, w) != crop_size:
        scale = crop_size / min(h, w)
        rgb = cv2.resize(rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
        h, w = rgb.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return rgb[top:top + size, left:left + size]


def to_tensor(
    rgb: np.ndarray,
    input_size: int = config.INPUT_SIZE,
    crop_size: int = config.CROP_SIZE,
    mean: Sequence[float] = config.IMAGENET_MEAN,
    std: Sequence[float] = config.IMAGENET_STD,
) -> torch.Tensor:
    """RGB uint8 face crop (any size) -> normalised float tensor of shape (3, input_size, input_size)."""
    arr = center_crop(rgb, input_size, crop_size).astype(np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def batch_tensors(crops: Sequence[np.ndarray], **kwargs) -> torch.Tensor:
    return torch.stack([to_tensor(c, **kwargs) for c in crops])
