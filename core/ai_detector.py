"""Detector for fully AI-generated images and video frames.

A frozen CLIP vision transformer (Hugging Face Transformers) turns the whole image into a
feature vector, and a logistic-regression head trained on real vs. generated images scores it.
Frozen CLIP features are known to generalise to unseen generators far better than CNNs trained
end to end (Ojha et al., CVPR 2023; Cozzolino et al., CVPRW 2024).

The same `clip_preprocess` is used when extracting training features and in the app.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import CLIPVisionConfig, CLIPVisionModel

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def clip_preprocess(rgb: np.ndarray | Image.Image, size: int = 224) -> torch.Tensor:
    """Resize the short side to `size` (bicubic), centre-crop, normalise. Matches CLIPImageProcessor."""
    img = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.ascontiguousarray(rgb))
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    arr = np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.float32) / 255.0
    arr = (arr - np.asarray(CLIP_MEAN, np.float32)) / np.asarray(CLIP_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


@torch.inference_mode()
def clip_features(model: CLIPVisionModel, batch: torch.Tensor) -> torch.Tensor:
    """L2-normalised pooled CLIP features, float32 on CPU."""
    pooled = model(pixel_values=batch).pooler_output.float()
    return torch.nn.functional.normalize(pooled, dim=-1).cpu()


@torch.inference_mode()
def clip_layer_features(model: CLIPVisionModel, batch: torch.Tensor) -> torch.Tensor:
    """CLS token of every transformer block plus the pooled output, each L2-normalised.

    Shape (batch, num_layers + 1, hidden): index i < num_layers is block i+1, the last index
    is the pooled (post-layernorm) output used by the first model version. Intermediate blocks
    carry lower-level detail that helps synthetic-image detection (Koutlis & Papadopoulos, ECCV 2024).
    """
    out = model(pixel_values=batch, output_hidden_states=True)
    cls = torch.stack([h[:, 0] for h in out.hidden_states[1:]] + [out.pooler_output], dim=1).float()
    return torch.nn.functional.normalize(cls, dim=-1).cpu()


def select_layers(layer_feats: torch.Tensor, layers: list[int]) -> torch.Tensor:
    """(batch, L+1, hidden) -> (batch, len(layers) * hidden); -1 is the pooled output."""
    return layer_feats[:, layers].flatten(1)


class AIImageDetector:
    """P(image is AI-generated) for whole images or video frames."""

    def __init__(self, vision_weights: Path | str, head_path: Path | str, meta: dict) -> None:
        self.meta = meta
        self.threshold = float(meta["threshold"])
        self.input_size = int(meta.get("input_size", 224))
        if not torch.cuda.is_available():
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        model = CLIPVisionModel(CLIPVisionConfig(**meta["vision_config"]))
        state = {k: v.float() for k, v in load_file(str(vision_weights)).items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        if missing or unexpected:
            raise RuntimeError(f"CLIP weights do not match the config: {len(missing)} missing, {len(unexpected)} unexpected")
        self.model = model.eval()
        head = json.loads(Path(head_path).read_text())
        self.w = torch.tensor(head["coef"], dtype=torch.float32)
        self.b = float(head["intercept"])
        self.layers = head.get("layers")  # None: first version (pooled output only)
        self.num_parameters = sum(p.numel() for p in model.parameters())

    @torch.inference_mode()
    def predict(self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 8) -> np.ndarray:
        if len(images) == 0:
            return np.zeros(0, dtype=np.float32)
        out = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([clip_preprocess(im, self.input_size) for im in images[i:i + batch_size]])
            if self.layers is None:
                feats = clip_features(self.model, batch)
            else:
                feats = select_layers(clip_layer_features(self.model, batch), self.layers)
            out.append(torch.sigmoid(feats @ self.w + self.b).numpy())
        return np.concatenate(out).astype(np.float32)


FAKE_LABEL_WORDS = ("fake", "ai", "artificial", "generated", "synthetic")
REAL_LABEL_WORDS = ("real", "human", "hum", "natural", "authentic")


class PretrainedImageAIDetector:
    """A pretrained Hugging Face image classifier used for still images (see config.IMAGE_AI_MODEL_REPO_ID).

    Same interface as AIImageDetector: predict(RGB images) -> P(AI-generated), plus `threshold`. The fake class is
    found from the model's label names. Images are passed as PIL images, as in training/compare_pretrained.py.
    """

    def __init__(self, repo: str, revision: str | None = None, threshold: float = 0.5) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if not torch.cuda.is_available():
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.processor = AutoImageProcessor.from_pretrained(repo, revision=revision)
        self.model = AutoModelForImageClassification.from_pretrained(repo, revision=revision).eval()
        labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        fake = [i for i, n in labels.items()
                if any(w in n for w in FAKE_LABEL_WORDS) and not any(r in n for r in REAL_LABEL_WORDS)]
        if len(fake) != 1:
            raise ValueError(f"cannot tell which class is AI-generated from the labels {labels}")
        self.fake_index = fake[0]
        self.threshold = float(threshold)
        self.num_parameters = sum(p.numel() for p in self.model.parameters())
        self.name = repo
        self.meta = {"repo": repo, "revision": revision, "labels": labels, "fake_index": self.fake_index,
                     "threshold": self.threshold, "architecture": type(self.model).__name__}

    @torch.inference_mode()
    def predict(self, images: Sequence[np.ndarray | Image.Image], batch_size: int = 4) -> np.ndarray:
        if len(images) == 0:
            return np.zeros(0, dtype=np.float32)
        pil = [im.convert("RGB") if isinstance(im, Image.Image) else Image.fromarray(np.ascontiguousarray(im)).convert("RGB")
               for im in images]
        out = []
        for i in range(0, len(pil), batch_size):
            inputs = self.processor(images=pil[i:i + batch_size], return_tensors="pt")
            logits = self.model(**inputs).logits.float()
            out.append(torch.softmax(logits, dim=1)[:, self.fake_index].numpy())
        return np.concatenate(out).astype(np.float32)
