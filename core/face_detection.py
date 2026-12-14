"""Face detection with OpenCV's YuNet model and margin-aware square face cropping.

The same detector and crop function are used to build the training set and at
inference time, so the classifier always sees faces prepared the same way.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h


class FaceDetector:
    """Thin wrapper around cv2.FaceDetectorYN that works on frames of any size."""

    def __init__(
        self,
        model_path: Path | str = config.FACE_DETECTOR_PATH,
        score_threshold: float = config.FACE_SCORE_THRESHOLD,
        nms_threshold: float = config.FACE_NMS_THRESHOLD,
        detection_max_side: int = config.DETECTION_MAX_SIDE,
        min_face_size: int = config.FACE_MIN_SIZE,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Face detector model not found: {model_path}")
        self.detection_max_side = detection_max_side
        self.min_face_size = min_face_size
        self._lock = threading.Lock()  # setInputSize/detect mutate state; the app shares one instance
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, nms_threshold, 5000
        )

    def detect(self, image_bgr: np.ndarray, max_faces: int = config.MAX_FACES_PER_IMAGE) -> list[FaceBox]:
        """Return faces sorted by size (largest first), in original-image coordinates."""
        return self.detect_with_stats(image_bgr, max_faces)[0]

    def detect_with_stats(
        self, image_bgr: np.ndarray, max_faces: int = config.MAX_FACES_PER_IMAGE
    ) -> tuple[list[FaceBox], int]:
        """Like detect(), but also returns how many faces were skipped for being smaller than min_face_size."""
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("Expected a BGR image with 3 channels")
        h, w = image_bgr.shape[:2]
        scale = min(1.0, self.detection_max_side / max(h, w))
        small = image_bgr if scale == 1.0 else cv2.resize(
            image_bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
        )
        sh, sw = small.shape[:2]
        with self._lock:
            self._detector.setInputSize((sw, sh))
            _, raw = self._detector.detect(small)
        if raw is None:
            return [], 0

        faces: list[FaceBox] = []
        skipped = 0
        for row in raw:
            x, y, bw, bh = (row[:4] / scale).tolist()
            x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
            x1, y1 = min(w, int(round(x + bw))), min(h, int(round(y + bh)))
            if min(x1 - x0, y1 - y0) < self.min_face_size:
                skipped += 1
                continue
            faces.append(FaceBox(x0, y0, x1 - x0, y1 - y0, float(row[-1])))
        faces.sort(key=lambda f: f.area, reverse=True)
        return faces[:max_faces], skipped


def crop_face(
    image_bgr: np.ndarray,
    box: FaceBox,
    margin: float = config.FACE_MARGIN,
    out_size: int = config.CROP_SIZE,
) -> np.ndarray:
    """Square crop around the face, enlarged by `margin`, padded at borders. Returns RGB uint8."""
    h, w = image_bgr.shape[:2]
    cx, cy = box.x + box.w / 2.0, box.y + box.h / 2.0
    side = max(box.w, box.h) * margin
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))

    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    crop = image_bgr[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    interp = cv2.INTER_AREA if crop.shape[0] > out_size else cv2.INTER_LINEAR
    crop = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def draw_boxes(image_bgr: np.ndarray, boxes: list[FaceBox], labels: list[str], colors: list[tuple]) -> np.ndarray:
    """Return an RGB copy of the image with labelled face boxes (colors given as RGB)."""
    canvas = image_bgr.copy()
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    font_scale = max(0.5, max(canvas.shape[:2]) / 1400)
    for box, label, rgb in zip(boxes, labels, colors):
        bgr = tuple(int(c) for c in rgb[::-1])
        cv2.rectangle(canvas, (box.x, box.y), (box.x + box.w, box.y + box.h), bgr, thickness, cv2.LINE_AA)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        ty = max(box.y, th + base + 4)
        cv2.rectangle(canvas, (box.x, ty - th - base - 4), (box.x + tw + 8, ty), bgr, -1)
        cv2.putText(canvas, label, (box.x + 4, ty - base - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
