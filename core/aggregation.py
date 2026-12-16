"""Turns per-face probabilities into face, image and video verdicts.

Verdicts are three-way (Real / Fake / Uncertain): probabilities that fall inside
the band threshold +/- margin are reported as Uncertain instead of being forced
into a class.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config

REAL, FAKE, UNCERTAIN, NO_FACE, INSUFFICIENT = "Real", "Fake", "Uncertain", "No face detected", "Insufficient evidence"
SMALL_FACES = "Faces too small"


def small_faces_text(n: int, where: str) -> str:
    return (f"{n} face(s) were found {where}, but all are smaller than {config.FACE_SWAP_MIN_SIZE} px. The face-swap "
            "model was trained on larger faces and is unreliable on small, upscaled ones, so no face-swap prediction "
            "was made. Use a higher-resolution video or a closer shot.")


def face_verdict(p_fake: float, threshold: float, margin: float = config.UNCERTAINTY_MARGIN) -> str:
    if p_fake >= threshold + margin:
        return FAKE
    if p_fake <= threshold - margin:
        return REAL
    return UNCERTAIN


def confidence(p_fake: float, verdict: str) -> float:
    """Probability of the reported class (for Uncertain: the larger of the two)."""
    if verdict == FAKE:
        return p_fake
    if verdict == REAL:
        return 1.0 - p_fake
    return max(p_fake, 1.0 - p_fake)


@dataclass
class ImageSummary:
    verdict: str
    explanation: str
    counts: dict


def summarise_image(face_probs: list[float], threshold: float, margin: float = config.UNCERTAINTY_MARGIN,
                    n_small: int = 0) -> ImageSummary:
    """`n_small`: faces that were found but are too small for the face-swap check."""
    if not face_probs:
        if n_small:
            return ImageSummary(SMALL_FACES, small_faces_text(n_small, "in the image"), {})
        return ImageSummary(NO_FACE, "No face was found, so no prediction was made.", {})
    verdicts = [face_verdict(p, threshold, margin) for p in face_probs]
    counts = {v: verdicts.count(v) for v in (REAL, FAKE, UNCERTAIN)}
    n = len(verdicts)
    if counts[FAKE]:
        verdict = FAKE
        text = (f"{counts[FAKE]} of {n} face(s) classified as manipulated."
                + (" Other faces in the image disagree; see the per-face results." if counts[FAKE] < n else ""))
    elif counts[UNCERTAIN]:
        verdict = UNCERTAIN
        text = f"{counts[UNCERTAIN]} of {n} face(s) fall in the uncertain band; no face is confidently fake."
    else:
        verdict = REAL
        text = f"All {n} face(s) classified as real."
    return ImageSummary(verdict, text, counts)


@dataclass
class VideoSummary:
    verdict: str
    explanation: str
    video_score: float | None
    median_score: float | None
    suspicious_fraction: float
    frames_with_faces: int
    frames_analysed: int


def summarise_video(
    frame_scores: list[float | None],
    threshold: float,
    margin: float = config.UNCERTAINTY_MARGIN,
    min_fraction: float = config.MIN_SUSPICIOUS_FRACTION,
    min_frames: int = config.MIN_FRAMES_WITH_FACES,
    small_faces: int = 0,
) -> VideoSummary:
    """`frame_scores[i]` is the highest P(fake) among faces in frame i, or None when no face was found.

    The video score is the mean frame score (the same aggregate used in evaluation).
    A Fake verdict additionally requires a minimum share of suspicious frames, so a
    single anomalous frame can never decide the result. `small_faces` counts faces that were found but are too
    small for the face-swap check; it only changes the message when no frame has a usable face.
    """
    scores = np.array([s for s in frame_scores if s is not None], dtype=np.float32)
    n_total, n_faces = len(frame_scores), len(scores)
    if n_faces == 0 and small_faces:
        return VideoSummary(SMALL_FACES, small_faces_text(small_faces, "in the sampled frames"),
                            None, None, 0.0, 0, n_total)
    if n_faces == 0:
        return VideoSummary(NO_FACE, "No face was detected in any sampled frame, so no prediction was made.",
                            None, None, 0.0, 0, n_total)

    mean, median = float(scores.mean()), float(np.median(scores))
    suspicious = float((scores >= threshold + margin).mean())
    if n_faces < min_frames:
        return VideoSummary(INSUFFICIENT,
                            f"Faces were found in only {n_faces} sampled frame(s); at least {min_frames} are needed. "
                            "Try sampling more frames.", mean, median, suspicious, n_faces, n_total)

    if mean >= threshold + margin and suspicious >= min_fraction:
        verdict = FAKE
        text = f"{suspicious:.0%} of frames with faces look manipulated and the average fake probability is {mean:.2f}."
    elif mean <= threshold - margin and suspicious < min_fraction:
        verdict = REAL
        text = f"The average fake probability is {mean:.2f}; only {suspicious:.0%} of frames look suspicious."
    else:
        verdict = UNCERTAIN
        text = (f"Mixed evidence: average fake probability {mean:.2f} (threshold {threshold:.2f}) "
                f"with {suspicious:.0%} suspicious frames.")
    return VideoSummary(verdict, text, mean, median, suspicious, n_faces, n_total)


@dataclass
class OverallVerdict:
    verdict: str
    explanation: str


def combine(face: str | None, ai: str | None) -> OverallVerdict:
    """Overall verdict from the face-swap check and the AI-generated check.

    Fake if either detector is confident the content is manipulated; Real only when every check
    that could run says Real; otherwise Uncertain (or no prediction when nothing could be checked).
    """
    checks = {"face-swap check": face, "AI-generated check": ai}
    ran = {k: v for k, v in checks.items() if v in (REAL, FAKE, UNCERTAIN)}
    if not ran:
        reason = face if face else (ai or NO_FACE)
        return OverallVerdict(reason, "Nothing could be analysed.")
    fakes = [k for k, v in ran.items() if v == FAKE]
    if fakes:
        return OverallVerdict(FAKE, f"Flagged by the {' and the '.join(fakes)}.")
    if all(v == REAL for v in ran.values()):
        skipped = [k for k, v in checks.items() if k not in ran]
        note = f" (the {skipped[0]} could not run: {checks[skipped[0]] or 'not available'})" if skipped else ""
        return OverallVerdict(REAL, f"Passed the {' and the '.join(ran)}{note}.")
    unsure = [k for k, v in ran.items() if v == UNCERTAIN]
    return OverallVerdict(UNCERTAIN, f"The {' and the '.join(unsure)} returned an uncertain score.")
