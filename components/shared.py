"""Cached resources, analysis history and evaluation-results loading shared by all pages."""
from __future__ import annotations

import json
from datetime import datetime

import streamlit as st

import config
from core.face_detection import FaceDetector
from models.image_detector import ImageDetector, ImageResult
from models.model_loader import ModelUnavailableError, load_classifier, model_status
from models.video_detector import VideoDetector
from utils.validators import load_image

HISTORY_LIMIT = 10


@st.cache_resource(show_spinner="Loading the detection model (first run only)...")
def get_detectors() -> tuple[ImageDetector, VideoDetector]:
    """Loaded lazily on the first analysis and then shared by every session."""
    classifier = load_classifier()
    face_detector = FaceDetector()
    return ImageDetector(classifier, face_detector), VideoDetector(classifier, face_detector)


def detectors_or_stop() -> tuple[ImageDetector, VideoDetector]:
    try:
        return get_detectors()
    except ModelUnavailableError as exc:
        st.error(f"The model isn't available, so no analysis can run. {exc}")
        st.stop()


@st.cache_data(max_entries=16, show_spinner=False)
def analyze_image_cached(name: str, data: bytes, margin: float) -> ImageResult:
    """Repeat views of the same image with the same settings reuse the stored result."""
    image_detector, _ = get_detectors()
    return image_detector.analyze(load_image(name, data), margin=margin)


@st.cache_data(ttl=60, show_spinner=False)
def cached_model_status() -> dict:
    return model_status()


@st.cache_data(show_spinner=False)
def load_evaluation() -> dict | None:
    path = config.EVAL_DIR / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def add_history(kind: str, name: str, verdict: str, score: float | None, seconds: float) -> None:
    history = st.session_state.setdefault("history", [])
    history.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Type": kind, "File": name,
                       "Verdict": verdict, "Fake probability": None if score is None else round(score, 3),
                       "Processing": f"{seconds:.1f} s"})
    del history[HISTORY_LIMIT:]


def go_to(page_key: str) -> None:
    st.switch_page(st.session_state["pages"][page_key])
