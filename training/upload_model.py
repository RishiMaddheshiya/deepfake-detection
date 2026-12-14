"""Upload the trained checkpoint to a Hugging Face model repository.

Authenticate first with `hf auth login` (or set HF_TOKEN in the environment); the token is never printed.

Usage:
    python -m training.upload_model --repo your-username/deepfake-effnet-b0-ffpp --weights weights/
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="e.g. your-username/deepfake-effnet-b0-ffpp")
    ap.add_argument("--weights", default=str(config.WEIGHTS_DIR))
    ap.add_argument("--results", default=str(config.EVAL_DIR / "RESULTS.md"))
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.weights)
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


if __name__ == "__main__":
    main()
