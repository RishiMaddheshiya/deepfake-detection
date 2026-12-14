"""Upload the trained checkpoint to a Hugging Face model repository.

Authenticate first with `hf auth login` (or set HF_TOKEN in the environment); the token is never printed.

Usage:
    python -m training.upload_model --repo your-username/deepfake-effnet-b0-ffpp --weights weights/
    python -m training.upload_model --kind ai --repo your-username/ai-generated-detector-clip \
        --weights weights_ai/ --results outputs/evaluation_ai/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

CARD = """---
license: mit
library_name: timm
tags: [deepfake-detection, image-classification, faceforensics]
---
# Deepfake face classifier ({arch})

Binary real/fake classifier for face crops, fine-tuned on FaceForensics++ (c23).
Output: one logit, `sigmoid(logit)` = probability the face is manipulated. Decision threshold: {threshold}.

Faces must be detected with OpenCV YuNet and cropped as in the project code
(square box enlarged x{margin}, resized to {crop}px, centre crop {size}px, ImageNet normalisation).

{results}

Limitations: trained on one dataset of compressed YouTube videos; accuracy drops on unseen
manipulation methods and other datasets (see results). Not suitable as sole evidence in any decision.
"""


AI_CARD = """---
license: mit
library_name: transformers
tags: [ai-generated-image-detection, synthetic-image-detection, clip]
---
# AI-generated image / video-frame detector (frozen {backbone} + logistic regression)

`clip_vision.safetensors` holds the CLIP vision tower (fp16 copy of `{backbone}`, MIT licence);
`ai_head.json` holds the linear head. P(AI-generated) = sigmoid(w . normalize(pooler_output) + b).
Decision threshold {threshold}. Preprocessing: resize short side to 224 (bicubic), centre crop, CLIP mean/std,
as in `core/ai_detector.py` of the project repository.

{results}

Limitations: detection of unseen generators is imperfect and varies a lot by generator (see the per-generator
tables); heavy editing, screenshots and strong compression reduce accuracy. Not suitable as sole evidence.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. your-username/deepfake-effnet-b0-ffpp")
    ap.add_argument("--weights", default=str(config.WEIGHTS_DIR))
    ap.add_argument("--results", default=str(config.EVAL_DIR / "RESULTS.md"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--kind", choices=["face", "ai"], default="face", help="face-swap model or AI-generated detector")
    args = ap.parse_args()

    wdir = Path(args.weights)
    if args.kind == "ai":
        upload_ai(args, wdir)
        return
    meta = json.loads((wdir / config.META_FILENAME).read_text())
    results = Path(args.results).read_text(encoding="utf-8") if Path(args.results).exists() else ""
    results = results.replace("](confusion_matrix.png)", "](https://huggingface.co/{}/resolve/main/confusion_matrix.png)".format(args.repo))
    results = results.replace("](roc_curve.png)", "](https://huggingface.co/{}/resolve/main/roc_curve.png)".format(args.repo))
    (wdir / "README.md").write_text(CARD.format(arch=meta["arch"], threshold=meta["threshold"],
                                                margin=meta.get("face_margin"), crop=meta.get("crop_size"),
                                                size=meta.get("input_size"), results=results), encoding="utf-8")

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    files = [config.WEIGHTS_FILENAME, config.META_FILENAME, "history.json", "README.md"]
    for name in files:
        if (wdir / name).exists():
            api.upload_file(path_or_fileobj=str(wdir / name), path_in_repo=name, repo_id=args.repo)
            print(f"uploaded {name}")
    for name in ("confusion_matrix.png", "roc_curve.png", "metrics.json"):
        path = Path(args.results).parent / name
        if path.exists():
            api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=args.repo)
            print(f"uploaded {name}")
    print(f"Done: https://huggingface.co/{args.repo}")


def upload_ai(args, wdir: Path) -> None:
    meta = json.loads((wdir / "ai_meta.json").read_text())
    results_path = Path(args.results)
    results = results_path.read_text(encoding="utf-8") if results_path.exists() else ""
    results = results.replace("](roc_curve.png)", f"](https://huggingface.co/{args.repo}/resolve/main/roc_curve.png)")
    (wdir / "README.md").write_text(AI_CARD.format(backbone=meta["backbone"], threshold=meta["threshold"], results=results),
                                    encoding="utf-8")
    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    for path in [wdir / f for f in (*config.AI_FILES, "README.md")] + [results_path.parent / f for f in ("roc_curve.png", "metrics.json")]:
        if path.exists():
            api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=args.repo)
            print(f"uploaded {path.name}")
    print(f"Done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
