"""Video metadata and evenly spaced frame sampling with OpenCV."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def read_video_info(path: Path | str) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("The video could not be opened. It may be corrupted or use an unsupported codec.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if count <= 0:  # some containers do not store a frame count
            count = 0
            while cap.grab():
                count += 1
        if fps <= 0 or fps > 240:
            fps = 25.0
    finally:
        cap.release()
    if count == 0 or width == 0 or height == 0:
        raise ValueError("The video contains no readable frames.")
    return VideoInfo(str(path), fps, count, width, height)


def sample_indices(frame_count: int, num_frames: int, max_span: int | None = None) -> list[int]:
    """`num_frames` evenly spaced indices across the video (or its first `max_span` frames)."""
    span = frame_count if max_span is None else min(frame_count, max_span)
    num_frames = max(1, min(num_frames, span))
    return sorted(set(np.linspace(0, span - 1, num_frames).round().astype(int).tolist()))


def iter_frames(path: Path | str, indices: list[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) for the requested indices.

    Reads sequentially with grab()/retrieve(), which is reliable for every codec
    (seeking with CAP_PROP_POS_FRAMES is not frame-accurate for many MP4 files).
    """
    wanted = set(indices)
    last = max(indices)
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while idx <= last and cap.grab():
            if idx in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield idx, frame
            idx += 1
    finally:
        cap.release()
