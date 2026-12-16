"""Video pipeline: sample frames -> detect faces -> classify -> per-frame scores -> video verdict."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

import config
from core.aggregation import OverallVerdict, VideoSummary, combine, summarise_video
from core.face_detection import FaceDetector
from core.frame_extraction import VideoInfo, iter_frames, read_video_info, sample_indices
from core.inference import DeepfakeClassifier
from models.image_detector import FaceResult, annotate, build_face_results, crop_faces, face_sizes

THUMB_WIDTH = 480
CHUNK_FRAMES = 8  # frames whose faces are classified together in one batch


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    faces: list[FaceResult]
    thumbnail: np.ndarray  # annotated RGB frame, downscaled
    ai_score: float | None = None  # P(frame is AI-generated), whole frame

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
    ai_summary: VideoSummary | None = None
    ai_threshold: float | None = None
    overall: OverallVerdict | None = None

    @property
    def total_faces(self) -> int:
        return sum(len(f.faces) for f in self.frames)

    def suspicious_frames(self) -> list[FrameResult]:
        """Frames that either detector scores above its uncertain band, most suspicious first."""
        def strength(f: FrameResult) -> float:
            s = []
            if f.score is not None:
                s.append(f.score - (self.threshold + self.margin))
            if f.ai_score is not None and self.ai_threshold is not None:
                s.append(f.ai_score - (self.ai_threshold + self.margin))
            return max(s, default=-1.0)
        return sorted((f for f in self.frames if strength(f) >= 0), key=strength, reverse=True)


def _thumbnail(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= THUMB_WIDTH:
        return rgb
    return cv2.resize(rgb, (THUMB_WIDTH, round(h * THUMB_WIDTH / w)), interpolation=cv2.INTER_AREA)


class VideoDetector:
    def __init__(self, classifier: DeepfakeClassifier, face_detector: FaceDetector, ai_detector=None) -> None:
        self.classifier = classifier
        self.face_detector = face_detector
        self.ai_detector = ai_detector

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
            sizes = [s for _, _, boxes, _ in pending for s in face_sizes(boxes)]
            probs = self.classifier.predict(all_crops, sizes).tolist()
            small = self.classifier.uses_small_model(sizes)
            ai_probs = (self.ai_detector.predict([f[:, :, ::-1] for _, f, _, _ in pending]).tolist()
                        if self.ai_detector is not None else [None] * len(pending))
            pos = 0
            for (idx, frame, boxes, crops), ai_p in zip(pending, ai_probs):
                faces = build_face_results(boxes, crops, probs[pos:pos + len(crops)], self.classifier.threshold, margin,
                                           small[pos:pos + len(crops)])
                pos += len(crops)
                frames.append(FrameResult(idx, idx / info.fps, faces, _thumbnail(annotate(frame, faces)), ai_p))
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
        ai_summary = ai_threshold = None
        if self.ai_detector is not None:
            ai_threshold = self.ai_detector.threshold
            ai_summary = summarise_video([f.ai_score for f in frames], ai_threshold, margin, min_fraction)
        overall = combine(summary.verdict, ai_summary.verdict if ai_summary else None)
        return VideoResult(info, frames, summary, self.classifier.threshold, margin, time.perf_counter() - start,
                           ai_summary, ai_threshold, overall)
