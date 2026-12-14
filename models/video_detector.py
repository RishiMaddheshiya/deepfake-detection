"""Video pipeline: sample frames -> detect faces -> classify -> per-frame scores -> video verdict."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

import config
from core.aggregation import VideoSummary, summarise_video
from core.face_detection import FaceDetector
from core.frame_extraction import VideoInfo, iter_frames, read_video_info, sample_indices
from core.inference import DeepfakeClassifier
from models.image_detector import FaceResult, annotate, build_face_results, crop_faces

THUMB_WIDTH = 480
CHUNK_FRAMES = 8  # frames whose faces are classified together in one batch


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    faces: list[FaceResult]
    thumbnail: np.ndarray  # annotated RGB frame, downscaled

    @property
    def score(self) -> float | None:
        """Highest fake probability among the faces in this frame."""
        return max((f.p_fake for f in self.faces), default=None)


@dataclass
class VideoResult:
    info: VideoInfo
    frames: list[FrameResult]
    summary: VideoSummary
    threshold: float
    margin: float
    seconds: float

    @property
    def total_faces(self) -> int:
        return sum(len(f.faces) for f in self.frames)

    def suspicious_frames(self) -> list[FrameResult]:
        cut = self.threshold + self.margin
        return sorted((f for f in self.frames if f.score is not None and f.score >= cut),
                      key=lambda f: f.score, reverse=True)


def _thumbnail(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= THUMB_WIDTH:
        return rgb
    return cv2.resize(rgb, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)


class VideoDetector:
    def __init__(self, classifier: DeepfakeClassifier, face_detector: FaceDetector) -> None:
        self.classifier = classifier
        self.face_detector = face_detector

    def analyze(
        self,
        path: Path | str,
        num_frames: int = config.DEFAULT_SAMPLED_FRAMES,
        margin: float = config.UNCERTAINTY_MARGIN,
        min_fraction: float = config.MIN_SUSPICIOUS_FRACTION,
        progress: Callable[[float, str], None] | None = None,
    ) -> VideoResult:
        start = time.perf_counter()
        info = read_video_info(path)
        if info.duration > config.MAX_VIDEO_SECONDS:
            raise ValueError(f"Video is {info.duration:.0f}s long; the limit is {config.MAX_VIDEO_SECONDS}s.")
        indices = sample_indices(info.frame_count, min(num_frames, config.MAX_SAMPLED_FRAMES))

        frames: list[FrameResult] = []
        pending: list[tuple[int, np.ndarray, list, list]] = []  # (index, frame, boxes, crops)

        def flush() -> None:
            all_crops = [c for _, _, _, crops in pending for c in crops]
            probs = self.classifier.predict(all_crops).tolist()
            pos = 0
            for idx, frame, boxes, crops in pending:
                faces = build_face_results(boxes, crops, probs[pos:pos + len(crops)], self.classifier.threshold, margin)
                pos += len(crops)
                frames.append(FrameResult(idx, idx / info.fps, faces, _thumbnail(annotate(frame, faces))))
            pending.clear()

        for n, (idx, frame) in enumerate(iter_frames(path, indices), start=1):
            boxes = self.face_detector.detect(frame)
            pending.append((idx, frame, boxes, crop_faces(frame, boxes, self.classifier)))
            if len(pending) == CHUNK_FRAMES:
                flush()
            if progress:
                progress(n / len(indices), f"Analysed frame {n}/{len(indices)}")
        if pending:
            flush()

        if not frames:
            raise ValueError("No frames could be decoded from this video.")
        summary = summarise_video([f.score for f in frames], self.classifier.threshold, margin, min_fraction)
        return VideoResult(info, frames, summary, self.classifier.threshold, margin, time.perf_counter() - start)
