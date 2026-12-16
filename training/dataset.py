"""PyTorch datasets and augmentations for face-crop training."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

import config
from core.preprocessing import to_tensor


def read_manifest(data_dir: Path | str) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "manifest.csv", dtype={"video_id": str})
    # Validate labels: originals are real (0), everything else is fake (1).
    expected = (~df["method"].isin(["original", "DFD_original"])).astype(int)
    bad = df["label"] != expected
    if bad.any():
        raise ValueError(f"{int(bad.sum())} manifest rows have labels that do not match their method")
    df["video_key"] = df["source"] + "/" + df["method"] + "/" + df["video_id"]
    return df


class RandomJPEG:
    """Re-encode with a random JPEG quality to simulate social-media compression."""

    def __init__(self, quality=(30, 95), p=0.5):
        self.quality, self.p = quality, p

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return rgb
        q = random.randint(*self.quality)
        ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, q])
        return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if ok else rgb


class RandomDownscale:
    """Downscale then upscale back, simulating low-resolution uploads."""

    def __init__(self, scale=(0.35, 0.8), p=0.2):
        self.scale, self.p = scale, p

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return rgb
        h, w = rgb.shape[:2]
        s = random.uniform(*self.scale)
        small = cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def build_train_transform(input_size: int = config.INPUT_SIZE, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
    """Augmentations: compression, resolution loss, blur, colour, flip, random crop."""
    numpy_ops = [RandomDownscale(), RandomJPEG()]
    tensor_ops = v2.Compose([
        v2.RandomResizedCrop(input_size, scale=(0.65, 1.0), ratio=(0.85, 1.18), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.ColorJitter(0.25, 0.25, 0.15, 0.03)], p=0.7),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.8))], p=0.2),
        v2.RandomGrayscale(p=0.05),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])

    def transform(rgb: np.ndarray) -> torch.Tensor:
        for op in numpy_ops:
            rgb = op(rgb)
        return tensor_ops(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1))

    return transform


def build_eval_transform(input_size: int = config.INPUT_SIZE, crop_size: int = config.CROP_SIZE,
                         mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD):
    """Identical to the app's preprocessing (core.preprocessing.to_tensor)."""
    return lambda rgb: to_tensor(rgb, input_size=input_size, crop_size=crop_size, mean=mean, std=std)


class FaceCropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, root: Path | str, transform) -> None:
        self.paths = [str(Path(root) / p) for p in df["path"]]
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        bgr = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(self.paths[i])
        return self.transform(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), torch.tensor(self.labels[i]), i
