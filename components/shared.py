"""Cached resources, analysis history and evaluation-results loading shared by all pages."""
from __future__ import annotations

import json
from datetime import datetime

import streamlit as st

import config
from core.face_detection import FaceDetector
from models.image_detector import ImageDetector, ImageResult
from models.model_loader import (
    ModelUnavailableError, ai_model_status, load_ai_detector, load_classifier, load_image_ai_detector, model_status,
)
from models.video_detector import VideoDetector
from utils.validators import load_image

HISTORY_LIMIT = 10


@st.cache_resource(show_spinner="Loading the AI-generated image detector (first run only)...")
def _cached_ai_detector():
    return load_ai_detector()  # a failure raises, and Streamlit does not cache exceptions


def get_ai_detector():
    """Optional second model. Returns (detector or None, error message or None).

    Failures are not cached, so a model published after the app started is picked up on the next analysis.
    """
    try:
        return _cached_ai_detector(), None
    except Exception as exc:  # the face-swap check still works without it
        return None, str(exc)


@st.cache_resource(show_spinner="Loading the image AI-generated detector (first run only, about 800 MB)...")
def _cached_image_ai_detector():
    return load_image_ai_detector()


def get_image_ai_detector():
    """Still-image detector. Falls back to the video (CLIP) detector if the pretrained model cannot be loaded.
    Returns (detector or None, note or None)."""
    try:
        return _cached_image_ai_detector(), None
    except Exception as exc:
        det, err = get_ai_detector()
        note = f"The image detector could not be loaded, so the video detector was used instead. {exc}"
        return det, (note if det is not None else (err or str(exc)))


@st.cache_resource(show_spinner="Loading the face-swap model (first run only)...")
def get_detectors() -> tuple[ImageDetector, VideoDetector]:
    """Loaded lazily on the first analysis and then shared by every session."""
    classifier = load_classifier()
    face_detector = FaceDetector()
    return ImageDetector(classifier, face_detector), VideoDetector(classifier, face_detector)


def ready_detectors(for_images: bool = False) -> tuple[ImageDetector, VideoDetector]:
    """Cached detectors with the AI-generated models attached if they are (now) available. Videos use the CLIP
    detector; still images use the pretrained image detector, which is only loaded when an image is analysed."""
    image_det, video_det = get_detectors()
    video_det.ai_detector, _ = get_ai_detector()
    if for_images:
        image_det.ai_detector, _ = get_image_ai_detector()
    return image_det, video_det


def detectors_or_stop(for_images: bool = False) -> tuple[ImageDetector, VideoDetector]:
    try:
        return ready_detectors(for_images)
    except ModelUnavailableError as exc:
        st.error(f"The model isn't available, so no analysis can run. {exc}")
        st.stop()


def analyze_image_cached(name: str, data: bytes, margin: float) -> ImageResult:
    image_detector, _ = ready_detectors(for_images=True)
    ai = image_detector.ai_detector
    return _analyze_image(name, data, margin, getattr(ai, "name", None) if ai is not None else None)


def image_ai_name() -> str | None:
    ai, _ = get_image_ai_detector()
    return getattr(ai, "name", None) if ai is not None else None


@st.cache_data(max_entries=16, show_spinner=False)
def _analyze_image(name: str, data: bytes, margin: float, ai_model: str | None) -> ImageResult:
    """Repeat views of the same image with the same settings (and model set) reuse the stored result."""
    image_detector, _ = ready_detectors(for_images=True)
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


def show_ai_unavailable() -> None:
    """Short explanation for users, technical details folded away."""
    err = ai_detector_error() or ""
    if "Repository Not Found" in err or "404" in err or "401" in err:
        st.caption("This check is not active yet: the AI-generated detector has not been published. "
                   "Only the face-swap check ran.")
    else:
        st.caption("The AI-generated detector could not be loaded, so only the face-swap check ran.")
    if err:
        with st.expander("Details"):
            st.code(err[:800], language=None)


def add_history(kind: str, name: str, verdict: str, seconds: float,
                ai_p: float | None = None, face_p: float | None = None) -> None:
    history = st.session_state.setdefault("history", [])
    history.insert(0, {"Time": datetime.now().strftime("%H:%M:%S"), "Type": kind, "File": name, "Verdict": verdict,
                       "AI-generated prob.": ai_p, "Face-swap prob.": face_p, "Processing": f"{seconds:.1f} s"})
    del history[HISTORY_LIMIT:]


def go_to(page_key: str) -> None:
    st.switch_page(st.session_state["pages"][page_key])


def image_ai_note() -> str | None:
    return get_image_ai_detector()[1]
