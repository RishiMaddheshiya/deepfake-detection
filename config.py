"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ---------------------------------------------------------------- paths
ASSETS_DIR = ROOT_DIR / "assets"
WEIGHTS_DIR = Path(_env("DF_WEIGHTS_DIR", str(ROOT_DIR / "weights")))
EVAL_DIR = Path(_env("DF_EVAL_DIR", str(ROOT_DIR / "outputs" / "evaluation")))
FACE_DETECTOR_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"

# ---------------------------------------------------------------- model weights
# Weights live in a Hugging Face *model* repo, not in the source tree.
# Local files in WEIGHTS_DIR take priority (useful for development).
MODEL_REPO_ID = _env("MODEL_REPO_ID", "metallurgical/deepfake-effnet-b0-ffpp")
MODEL_REVISION = _env("MODEL_REVISION", "main")
WEIGHTS_FILENAME = "model.safetensors"
META_FILENAME = "model_meta.json"
HF_TOKEN_ENV = "HF_TOKEN"                            # only needed for a private model repo

# Second model: AI-generated image / video detector (frozen CLIP + logistic-regression head)
AI_WEIGHTS_DIR = Path(_env("DF_AI_WEIGHTS_DIR", str(ROOT_DIR / "weights_ai")))
AI_MODEL_REPO_ID = _env("AI_MODEL_REPO_ID", "metallurgical/ai-generated-detector-clip-v22")  # v2.1: ...-clip
AI_FILES = ("clip_vision.safetensors", "ai_head.json", "ai_meta.json")
AI_EVAL_DIR = Path(_env("DF_AI_EVAL_DIR", str(ROOT_DIR / "outputs" / "evaluation_ai")))

# Still images use a pretrained SwinV2 classifier from Hugging Face; videos keep the model above. In the comparison
# in outputs/evaluation_pretrained it had the best image ROC-AUC (OpenFake 0.957 vs. 0.930) and the CLIP model the
# best video ROC-AUC. Pinned to the exact revision that was evaluated. Set IMAGE_AI_MODEL_REPO_ID="" to use the
# CLIP model for images too.
IMAGE_AI_MODEL_REPO_ID = _env("IMAGE_AI_MODEL_REPO_ID", "haywoodsloan/ai-image-detector-deploy")
IMAGE_AI_MODEL_REVISION = _env("IMAGE_AI_MODEL_REVISION", "4ae1822603cb1ec980c217cfde1ef1b8e0477a16")
IMAGE_AI_THRESHOLD = float(_env("IMAGE_AI_THRESHOLD", "0.5"))   # the model's own default, as evaluated
IMAGE_AI_EVAL_DIR = Path(_env("DF_IMAGE_AI_EVAL_DIR", str(ROOT_DIR / "outputs" / "evaluation_pretrained")))

# ---------------------------------------------------------------- model defaults
# Used when training; at inference time the values stored in model_meta.json win.
DEFAULT_ARCH = "efficientnet_b0.ra_in1k"
CROP_SIZE = 256          # face crops are saved / resized to this size
INPUT_SIZE = 224         # centre crop fed to the network
FACE_MARGIN = 1.3        # bounding box is enlarged by this factor before cropping
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------- face detection
FACE_SCORE_THRESHOLD = float(_env("DF_FACE_SCORE", "0.8"))
FACE_NMS_THRESHOLD = 0.3
FACE_MIN_SIZE = int(_env("DF_FACE_MIN_SIZE", "40"))      # pixels, in the original image
DETECTION_MAX_SIDE = 640                                  # frames are downscaled to this for detection
MAX_FACES_PER_IMAGE = 10

# ---------------------------------------------------------------- decision rules
# Probability band around the threshold that is reported as "Uncertain".
UNCERTAINTY_MARGIN = float(_env("DF_UNCERTAINTY_MARGIN", "0.10"))
# A video is only called Fake when at least this share of analysed frames is suspicious,
# so one odd frame can never flip the verdict on its own.
MIN_SUSPICIOUS_FRACTION = float(_env("DF_MIN_SUSPICIOUS_FRACTION", "0.30"))
MIN_FRAMES_WITH_FACES = 3

# ---------------------------------------------------------------- input limits (sized for free CPU hosting)
ALLOWED_IMAGE_EXT = ("jpg", "jpeg", "png", "webp")
ALLOWED_VIDEO_EXT = ("mp4", "avi", "mov")
MAX_IMAGE_MB = 15
MAX_VIDEO_MB = int(_env("DF_MAX_VIDEO_MB", "100"))
MAX_IMAGE_PIXELS = 40_000_000
MIN_IMAGE_SIDE = 64
MAX_VIDEO_SECONDS = int(_env("DF_MAX_VIDEO_SECONDS", "120"))
DEFAULT_SAMPLED_FRAMES = 24
MAX_SAMPLED_FRAMES = 96
BATCH_SIZE = int(_env("DF_BATCH_SIZE", "16"))

# ---------------------------------------------------------------- links shown in the UI
GITHUB_URL = _env("GITHUB_URL", "https://github.com/RishiMaddheshiya/deepfake-detection")
APP_URL = _env("APP_URL", "https://deepfake-detection-byrishi.streamlit.app")
