"""Upload validation: file type, size, dimensions and decodability."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


class ValidationError(ValueError):
    """Raised with a user-facing message when an upload is rejected."""


def _check_name_and_size(name: str, size: int, allowed: tuple[str, ...], max_mb: int) -> None:
    ext = Path(name).suffix.lower().lstrip(".")
    if ext not in allowed:
        raise ValidationError(f"Unsupported file type '.{ext}'. Allowed: {', '.join(allowed).upper()}.")
    if size == 0:
        raise ValidationError("The file is empty.")
    if size > max_mb * 1024 * 1024:
        raise ValidationError(f"File is {size / 1024 / 1024:.1f} MB; the limit is {max_mb} MB.")


def load_image(name: str, data: bytes) -> np.ndarray:
    """Validate an uploaded image and return it as a BGR uint8 array (EXIF rotation applied)."""
    _check_name_and_size(name, len(data), config.ALLOWED_IMAGE_EXT, config.MAX_IMAGE_MB)
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > config.MAX_IMAGE_PIXELS:
                raise ValidationError(f"Image is too large ({img.width}x{img.height}).")
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.asarray(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValidationError("The file could not be read as an image.") from exc
    if min(rgb.shape[:2]) < config.MIN_IMAGE_SIDE:
        raise ValidationError(f"Image is too small ({rgb.shape[1]}x{rgb.shape[0]}); "
                              f"the short side must be at least {config.MIN_IMAGE_SIDE}px.")
    return np.ascontiguousarray(rgb[:, :, ::-1])


def check_video(name: str, size: int) -> str:
    """Validate a video's name and size; returns the lower-case extension."""
    _check_name_and_size(name, size, config.ALLOWED_VIDEO_EXT, config.MAX_VIDEO_MB)
    return Path(name).suffix.lower().lstrip(".")
