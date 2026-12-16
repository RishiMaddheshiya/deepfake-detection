"""Image pipeline: detect faces -> crop -> classify each face -> image-level summary."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import config
from core.aggregation import FAKE, REAL, ImageSummary, OverallVerdict, combine, confidence, face_verdict, summarise_image
from core.face_detection import FaceBox, FaceDetector, crop_face, draw_boxes
from core.inference import DeepfakeClassifier

VERDICT_COLORS = {REAL: (34, 197, 94), FAKE: (239, 68, 68)}
UNCERTAIN_COLOR = (245, 158, 11)


@dataclass
class FaceResult:
    index: int
    box: FaceBox
    crop: np.ndarray
    p_fake: float
    verdict: str
    confidence: float
    small_model: bool = False   # judged by the small-face model

    @property
    def p_real(self) -> float:
        return 1.0 - self.p_fake


@dataclass
class ImageResult:
    width: int
    height: int
    annotated: np.ndarray
    faces: list[FaceResult]
    summary: ImageSummary
    threshold: float
    seconds: float
    extra: dict = field(default_factory=dict)
    ai_p: float | None = None          # P(whole image is AI-generated); None when that detector is unavailable
    ai_verdict: str | None = None
    ai_threshold: float | None = None
    overall: OverallVerdict | None = None


def crop_faces(frame_bgr: np.ndarray, boxes: list[FaceBox], classifier: DeepfakeClassifier) -> list[np.ndarray]:
    margin = classifier.meta.get("face_margin", config.FACE_MARGIN)
    return [crop_face(frame_bgr, b, margin=margin, out_size=classifier.crop_size) for b in boxes]


def face_sizes(boxes: list[FaceBox]) -> list[int]:
    return [max(b.w, b.h) for b in boxes]


def build_face_results(
    boxes: list[FaceBox], crops: list[np.ndarray], probs: list[float], threshold: float, margin: float,
    small_flags: list[bool] | None = None,
) -> list[FaceResult]:
    results = []
    flags = small_flags or [False] * len(boxes)
    for i, (box, crop, p, small) in enumerate(zip(boxes, crops, probs, flags)):
        verdict = face_verdict(p, threshold, margin)
        results.append(FaceResult(i + 1, box, crop, float(p), verdict, confidence(p, verdict), bool(small)))
    return results


def annotate(frame_bgr: np.ndarray, faces: list[FaceResult]) -> np.ndarray:
    labels = [f"#{f.index} {f.verdict} {f.p_fake:.2f}" for f in faces]
    colors = [VERDICT_COLORS.get(f.verdict, UNCERTAIN_COLOR) for f in faces]
    return draw_boxes(frame_bgr, [f.box for f in faces], labels, colors)


class ImageDetector:
    def __init__(self, classifier: DeepfakeClassifier, face_detector: FaceDetector, ai_detector=None) -> None:
        self.classifier = classifier
        self.face_detector = face_detector
        self.ai_detector = ai_detector

    def analyze(self, image_bgr: np.ndarray, margin: float = config.UNCERTAINTY_MARGIN) -> ImageResult:
        start = time.perf_counter()
        boxes, skipped_small = self.face_detector.detect_with_stats(image_bgr)
        crops = crop_faces(image_bgr, boxes, self.classifier)
        sizes = face_sizes(boxes)
        probs = self.classifier.predict(crops, sizes).tolist()
        faces = build_face_results(boxes, crops, probs, self.classifier.threshold, margin,
                                   self.classifier.uses_small_model(sizes))
        summary = summarise_image([f.p_fake for f in faces], self.classifier.threshold, margin)
        ai_p = ai_verdict = ai_threshold = None
        if self.ai_detector is not None:
            ai_threshold = self.ai_detector.threshold
            ai_p = float(self.ai_detector.predict([image_bgr[:, :, ::-1]])[0])
            ai_verdict = face_verdict(ai_p, ai_threshold, margin)
        h, w = image_bgr.shape[:2]
        return ImageResult(w, h, annotate(image_bgr, faces), faces, summary, self.classifier.threshold,
                           time.perf_counter() - start, {"skipped_small_faces": skipped_small},
                           ai_p, ai_verdict, ai_threshold, combine(summary.verdict, ai_verdict))
