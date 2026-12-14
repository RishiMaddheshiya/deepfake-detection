"""Cached resources, analysis history and evaluation-results loading shared by all pages."""
from __future__ import annotations

import json
from datetime import datetime

import streamlit as st

import config
from core.face_detection import FaceDetector
from models.image_detector import ImageDetector, ImageResult
from models.model_loader import ModelUnavailableError, ai_model_status, load_ai_detector, load_classifier, model_status
from models.video_detector import VideoDetector
from utils.validators import load_image

HISTORY_LIMIT = 10


@st.cache_resource(show_spinner="Loading the AI-generated image detector (first run only)...")
def get_ai_detector():
    """Optional second model. Returns (detector or None, error message or None)."""
    try:
        return load_ai_detector(), None
    except Exception as exc:  # the face-swap check still works without it
        return None, str(exc)


@st.cache_resource(show_spinner="Loading the face-swap model (first run only)...")
def get_detectors() -> tuple[ImageDetector, VideoDetector]:
    """Loaded lazily on the first analysis and then shared by every session."""
    classifier = load_classifier()
    face_detector = FaceDetector()
    ai_detector, _ = get_ai_detector()
    return (ImageDetector(classifier, face_detector, ai_detector),
            VideoDetector(classifier, face_detector, ai_detector))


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


@st.cache_data(ttl=60, show_spinner=False)
def cached_ai_model_status() -> dict:
    return ai_model_status()


@st.cache_data(show_spinner=False)
def load_evaluation(kind: str = "face") -> dict | None:
    """kind 'face' -> face-swap model results, 'ai' -> AI-generated detector results."""
    path = (config.AI_EVAL_DIR if kind == "ai" else config.EVAL_DIR) / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ai_detector_error() -> str | None:
    return get_ai_detector()[1]


def add_history(kind: str, name: str, verdict: str, seconds: float,
                ai_p: float | None = None, face_p: float | None = None) -> None:
    history = st.session_state.setdefault("history", [])
    history.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Type": kind, "File": name, "Verdict": verdict,
                       "AI-generated prob.": ai_p, "Face-swap prob.": face_p, "Processing": f"{seconds:.1f} s"})
    del history[HISTORY_LIMIT:]


def go_to(page_key: str) -> None:
    st.switch_page(st.session_state["pages"][page_key])
