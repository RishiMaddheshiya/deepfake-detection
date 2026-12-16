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
    if "compression" not in df:
        df["compression"] = "c23"   # manifests written before c40 support
    # The same clip at two compression levels counts as two videos for video-level metrics.
    df["video_key"] = df["source"] + "/" + df["method"] + "/" + df["compression"] + "/" + df["video_id"]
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


def shrink_face(rgb: np.ndarray, face_px: float, jpeg_quality: int | None,
                margin: float = config.FACE_MARGIN) -> np.ndarray:
    """Re-render a face crop as if the face had been `face_px` pixels wide in the frame.

    Mirrors what the app does with a small face: the crop (face x margin) exists at low resolution, is
    compressed, and is then upscaled with linear interpolation (core.face_detection.crop_face).
    """
    h, w = rgb.shape[:2]
    side = max(8, int(round(face_px * margin)))
    if side >= min(h, w):
        return rgb
    small = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
    if jpeg_quality is not None:
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        if ok:
            small = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class RandomSmallFace:
    """Small, compressed faces from phone / messaging-app video: face size log-uniform in `face_px`,
    JPEG-compressed at that size with probability `p_jpeg`, then upscaled back."""

    def __init__(self, face_px=(40, 160), quality=(25, 85), p=0.4, p_jpeg=0.7):
        self.face_px, self.quality, self.p, self.p_jpeg = face_px, quality, p, p_jpeg

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return rgb
        lo, hi = np.log(self.face_px[0]), np.log(self.face_px[1])
        face = float(np.exp(random.uniform(lo, hi)))
        q = random.randint(*self.quality) if random.random() < self.p_jpeg else None
        return shrink_face(rgb, face, q)


class Degrade:
    """Deterministic version of RandomSmallFace for evaluation."""

    def __init__(self, face_px: int, jpeg_quality: int | None):
        self.face_px, self.jpeg_quality = face_px, jpeg_quality

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return shrink_face(rgb, self.face_px, self.jpeg_quality)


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


AUGMENT_VERSIONS = ("v1", "small-faces")


def build_train_transform(input_size: int = config.INPUT_SIZE, mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD,
                          augment: str = "small-faces"):
    """Augmentations: compression, resolution loss, blur, colour, flip, random crop.

    "v1": the first model's recipe (mild downscaling, p=0.2). "small-faces": adds RandomSmallFace, which
    renders faces as small as 40 px, compresses them and upscales them like the app does.
    """
    if augment not in AUGMENT_VERSIONS:
        raise ValueError(f"augment must be one of {AUGMENT_VERSIONS}")
    numpy_ops = [RandomDownscale(), RandomJPEG()] if augment == "v1" else [RandomSmallFace(), RandomDownscale(), RandomJPEG()]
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
                         mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD, degrade: Degrade | None = None):
    """Identical to the app's preprocessing (core.preprocessing.to_tensor), optionally after a fixed degradation."""
    if degrade is None:
        return lambda rgb: to_tensor(rgb, input_size=input_size, crop_size=crop_size, mean=mean, std=std)
    return lambda rgb: to_tensor(degrade(rgb), input_size=input_size, crop_size=crop_size, mean=mean, std=std)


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
