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
            torch.set_num_threads(max(1, os.cpu_count() or 1))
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

    @torch.inference_mode()
    def predict(self, crops: Sequence[np.ndarray], batch_size: int = config.BATCH_SIZE) -> np.ndarray:
        """RGB uint8 face crops -> array of fake probabilities in [0, 1]."""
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
