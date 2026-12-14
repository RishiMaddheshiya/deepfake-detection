"""Finds the trained checkpoint (local folder or Hugging Face model repo) and builds the classifier."""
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
class CheckpointLocation:
    weights: Path
    meta: Path
    source: str  # "local" or "huggingface:<repo>"


def _local_checkpoint() -> CheckpointLocation | None:
    weights = config.WEIGHTS_DIR / config.WEIGHTS_FILENAME
    meta = config.WEIGHTS_DIR / config.META_FILENAME
    if weights.is_file() and meta.is_file():
        return CheckpointLocation(weights, meta, "local")
    return None


def _hub_checkpoint(download: bool) -> CheckpointLocation | None:
    if not config.MODEL_REPO_ID:
        return None
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    token = os.environ.get(config.HF_TOKEN_ENV) or None
    paths = []
    for name in (config.WEIGHTS_FILENAME, config.META_FILENAME):
        if download:
            paths.append(Path(hf_hub_download(config.MODEL_REPO_ID, name, revision=config.MODEL_REVISION, token=token)))
        else:
            cached = try_to_load_from_cache(config.MODEL_REPO_ID, name, revision=config.MODEL_REVISION)
            if not isinstance(cached, str):
                return None
            paths.append(Path(cached))
    return CheckpointLocation(paths[0], paths[1], f"huggingface:{config.MODEL_REPO_ID}")


def locate_checkpoint(download: bool = True) -> CheckpointLocation:
    location = _local_checkpoint()
    if location is None:
        try:
            location = _hub_checkpoint(download)
        except Exception as exc:  # network errors, missing files, auth errors
            raise ModelUnavailableError(f"Could not download the model from '{config.MODEL_REPO_ID}': {exc}") from exc
    if location is None:
        raise ModelUnavailableError(
            "No trained model found. Put model.safetensors and model_meta.json in the 'weights/' folder, "
            "or set the MODEL_REPO_ID environment variable to the Hugging Face repo that holds them."
        )
    return location


def read_meta(path: Path) -> dict:
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("arch", "threshold"):
        if key not in meta:
            raise ModelUnavailableError(f"model_meta.json is missing the '{key}' field")
    return meta


def model_status() -> dict:
    """Cheap status check for the dashboard: never downloads or loads weights."""
    try:
        loc = locate_checkpoint(download=False)
        return {"available": True, "source": loc.source, "meta": read_meta(loc.meta)}
    except ModelUnavailableError as exc:
        if config.MODEL_REPO_ID:
            return {"available": True, "source": f"huggingface:{config.MODEL_REPO_ID}", "meta": None,
                    "note": "Downloads on first analysis"}
        return {"available": False, "source": None, "meta": None, "note": str(exc)}


def load_classifier() -> DeepfakeClassifier:
    loc = locate_checkpoint(download=True)
    return DeepfakeClassifier(loc.weights, read_meta(loc.meta))
