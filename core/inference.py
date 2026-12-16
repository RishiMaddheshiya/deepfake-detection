"""Batched, device-aware inference for the real/fake face classifier."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from safetensors.torch import load_file

import config
from core.model import build_model, count_parameters
from core.preprocessing import batch_tensors


def available_cpus() -> int:
    """CPUs this process may really use. os.cpu_count() reports the whole host, which on a shared host such as
    Streamlit Community Cloud is far more than the container's CPU quota; that many threads then fight over
    the quota. Reads the cgroup quota (v2 cpu.max, or v1 cfs_quota_us / cfs_period_us) and the CPU affinity."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    quota = None
    try:
        q, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max":
            quota = int(q) / int(period)
    except (OSError, ValueError):
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0:
                quota = q / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def set_cpu_threads() -> int:
    n = available_cpus()
    torch.set_num_threads(n)
    print(f"[inference] using {n} CPU thread(s); os.cpu_count()={os.cpu_count()}", flush=True)
    return n


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DeepfakeClassifier:
    """Loads a trained checkpoint (safetensors + metadata) and returns P(fake) for face crops."""

    def __init__(self, weights_path: Path | str, meta: dict, device: torch.device | None = None) -> None:
        self.meta = meta
        self.device = device or pick_device()
        if self.device.type == "cpu":
            set_cpu_threads()
        self.input_size = int(meta.get("input_size", config.INPUT_SIZE))
        self.crop_size = int(meta.get("crop_size", config.CROP_SIZE))
        self.mean = tuple(meta.get("mean", config.IMAGENET_MEAN))
        self.std = tuple(meta.get("std", config.IMAGENET_STD))
        self.threshold = float(meta.get("threshold", 0.5))

        model = build_model(meta["arch"], pretrained=False, drop_rate=0.0, drop_path_rate=0.0)
        state = load_file(str(weights_path), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint does not match architecture {meta['arch']}: "
                f"{len(missing)} missing and {len(unexpected)} unexpected keys"
            )
        self.model = model.eval().to(self.device)
        self.num_parameters = count_parameters(model)

    def uses_small_model(self, face_px: Sequence[float]) -> list[bool]:
        return [False] * len(face_px)

    @torch.inference_mode()
    def predict(self, crops: Sequence[np.ndarray], face_px: Sequence[float] | None = None,
                batch_size: int = config.BATCH_SIZE) -> np.ndarray:
        """RGB uint8 face crops -> array of fake probabilities in [0, 1]. `face_px` is ignored here."""
        if len(crops) == 0:
            return np.zeros(0, dtype=np.float32)
        out: list[np.ndarray] = []
        for start in range(0, len(crops), batch_size):
            batch = batch_tensors(
                crops[start:start + batch_size],
                input_size=self.input_size, crop_size=self.crop_size, mean=self.mean, std=self.std,
            ).to(self.device)
            logits = self.model(batch).float().squeeze(1)
            out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class SizeRoutedClassifier:
    """Two face-swap models, chosen per face by its size in the original image.

    Faces with a longer side under `max_px` go to `small` (trained on compressed and small faces); the rest go
    to `main`. A small-model probability is moved onto the main model's scale with a logit shift, so that its
    own threshold lands on the main threshold: one threshold and one uncertainty band then serve both models.
    """

    def __init__(self, main: DeepfakeClassifier, small: DeepfakeClassifier, max_px: int = config.SMALL_FACE_MAX_PX):
        for key in ("input_size", "crop_size", "mean", "std"):
            if getattr(main, key) != getattr(small, key):
                raise ValueError(f"The two face-swap models need the same preprocessing ({key} differs)")
        self.main, self.small, self.max_px = main, small, int(max_px)
        self.meta, self.threshold, self.device = main.meta, main.threshold, main.device
        self.input_size, self.crop_size, self.mean, self.std = main.input_size, main.crop_size, main.mean, main.std
        self.num_parameters = main.num_parameters
        self._shift = float(_logit(np.array(main.threshold)) - _logit(np.array(small.threshold)))

    def uses_small_model(self, face_px: Sequence[float]) -> list[bool]:
        return [float(px) < self.max_px for px in face_px]

    def predict(self, crops: Sequence[np.ndarray], face_px: Sequence[float] | None = None,
                batch_size: int = config.BATCH_SIZE) -> np.ndarray:
        if face_px is None:
            return self.main.predict(crops, batch_size=batch_size)
        small = np.array(self.uses_small_model(face_px), dtype=bool)
        out = np.zeros(len(crops), dtype=np.float32)
        if (~small).any():
            out[~small] = self.main.predict([c for c, s in zip(crops, small) if not s], batch_size=batch_size)
        if small.any():
            p = self.small.predict([c for c, s in zip(crops, small) if s], batch_size=batch_size)
            out[small] = 1.0 / (1.0 + np.exp(-(_logit(p) + self._shift)))
        return out
