"""Finds trained checkpoints (local folder first, then a Hugging Face model repo) and builds the detectors.

Two models are supported:
  * face-swap classifier (EfficientNet-B0):  model.safetensors + model_meta.json
  * AI-generated detector (CLIP + head):      clip_vision.safetensors + ai_head.json + ai_meta.json
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import config
from core.inference import DeepfakeClassifier


class ModelUnavailableError(RuntimeError):
    """Raised when no trained checkpoint can be found or downloaded."""


@dataclass
class Spec:
    name: str
    files: tuple[str, ...]
    local_dir: Path
    repo_id: str
    meta_file: str
    required_meta: tuple[str, ...]


FACE_SWAP = Spec("face-swap model", (config.WEIGHTS_FILENAME, config.META_FILENAME), config.WEIGHTS_DIR,
                 config.MODEL_REPO_ID, config.META_FILENAME, ("arch", "threshold"))
SMALL_FACE = Spec("small-face model", (config.WEIGHTS_FILENAME, config.META_FILENAME), config.SMALL_FACE_WEIGHTS_DIR,
                  config.SMALL_FACE_MODEL_REPO_ID, config.META_FILENAME, ("arch", "threshold"))
AI_GENERATED = Spec("AI-generated detector", config.AI_FILES, config.AI_WEIGHTS_DIR, config.AI_MODEL_REPO_ID,
                    "ai_meta.json", ("vision_config", "threshold"))


def _locate(spec: Spec, download: bool) -> tuple[dict[str, Path], str]:
    local = {f: spec.local_dir / f for f in spec.files}
    if all(p.is_file() for p in local.values()):
        return local, "local"
    if not spec.repo_id:
        raise ModelUnavailableError(f"No {spec.name} found in '{spec.local_dir}' and no Hugging Face repo configured.")
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    token = os.environ.get(config.HF_TOKEN_ENV) or None
    paths = {}
    try:
        for f in spec.files:
            if download:
                paths[f] = Path(hf_hub_download(spec.repo_id, f, revision=config.MODEL_REVISION, token=token))
            else:
                cached = try_to_load_from_cache(spec.repo_id, f, revision=config.MODEL_REVISION)
                if not isinstance(cached, str):
                    raise ModelUnavailableError("not cached")
                paths[f] = Path(cached)
    except ModelUnavailableError:
        raise
    except Exception as exc:  # network errors, missing files, auth errors
        raise ModelUnavailableError(f"Could not download the {spec.name} from '{spec.repo_id}': {exc}") from exc
    return paths, f"huggingface:{spec.repo_id}"


def _read_meta(spec: Spec, path: Path) -> dict:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in spec.required_meta if k not in meta]
    if missing:
        raise ModelUnavailableError(f"{spec.meta_file} is missing {missing}")
    return meta


def _status(spec: Spec) -> dict:
    """Cheap check for the dashboard: never downloads or loads weights."""
    try:
        paths, source = _locate(spec, download=False)
        return {"available": True, "source": source, "meta": _read_meta(spec, paths[spec.meta_file])}
    except ModelUnavailableError as exc:
        if spec.repo_id:
            return {"available": True, "source": f"huggingface:{spec.repo_id}", "meta": None,
                    "note": "Downloads on first analysis"}
        return {"available": False, "source": None, "meta": None, "note": str(exc)}


def model_status() -> dict:
    return _status(FACE_SWAP)


def ai_model_status() -> dict:
    return _status(AI_GENERATED)


def small_face_model_status() -> dict:
    return _status(SMALL_FACE)


def _load(spec: Spec) -> DeepfakeClassifier:
    paths, _ = _locate(spec, download=True)
    return DeepfakeClassifier(paths[config.WEIGHTS_FILENAME], _read_meta(spec, paths[config.META_FILENAME]))


def load_classifier():
    """The face-swap classifier: two models routed by face size, or the main model alone when the small-face
    model is switched off or cannot be loaded (the app keeps working with one model)."""
    main = _load(FACE_SWAP)
    if not (config.SMALL_FACE_MODEL_REPO_ID or SMALL_FACE.local_dir.is_dir()):
        return main
    try:
        small = _load(SMALL_FACE)
    except ModelUnavailableError as exc:
        print(f"[model_loader] small-face model unavailable, using one model for all faces: {exc}", flush=True)
        return main
    from core.inference import SizeRoutedClassifier

    return SizeRoutedClassifier(main, small, config.SMALL_FACE_MAX_PX)


def load_ai_detector():
    from core.ai_detector import AIImageDetector

    paths, _ = _locate(AI_GENERATED, download=True)
    return AIImageDetector(paths["clip_vision.safetensors"], paths["ai_head.json"],
                           _read_meta(AI_GENERATED, paths["ai_meta.json"]))
