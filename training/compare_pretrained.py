"""Compare the app's AI-generated detector with pretrained detectors from Hugging Face on the same held-out data.

Every model scores exactly the same images:
  * OpenFake test split (held-out image generators, real photos included)   -> image level
  * DF26 (2026 video generators + real public-speaking clips), a fixed subset -> video level (mean of frames)
None of these were used to train or tune the app's detector. A candidate may have seen some of these generators
in its own training data; that is reported, not corrected.

Decision rule (fixed before running): a candidate replaces the app's detector only if its ROC-AUC is higher on
BOTH the OpenFake test set and DF26 videos. ROC-AUC needs no threshold, so models whose default threshold is
miscalibrated for this data are still compared fairly. Accuracy / FPR / recall are also reported at each
model's own default threshold (0.5 for the Hugging Face models, the calibrated threshold for ours).

Usage (Kaggle, CPU is enough):
    python -m training.compare_pretrained --out /kaggle/working/compare
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.ai_prepare_features import openfake, stable_hash, video_frames  # noqa: E402
from training.evaluate import metrics  # noqa: E402

FAKE_WORDS = ("fake", "ai", "artificial", "generated", "synthetic", "sd", "machine")
REAL_WORDS = ("real", "human", "hum", "natural", "authentic")

# name -> (kind, Hugging Face repo or local folder)
CANDIDATES = {
    "ours_v2.2": ("ours", "metallurgical/ai-generated-detector-clip-v22"),
    "CommunityForensics_ViT-S_384": ("commfor", "OwensLab/commfor-model-384"),
    "Ateeqq_SigLIP2": ("hf", "Ateeqq/ai-vs-human-image-detector"),
    "haywoodsloan_SwinV2": ("hf", "haywoodsloan/ai-image-detector-deploy"),
    "Smogy": ("hf", "Smogy/SMOGY-Ai-images-detector"),
}


def _local_or_hub(repo: str, filename: str) -> str:
    if Path(repo).is_dir():
        return str(Path(repo) / filename)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


class Ours:
    def __init__(self, repo: str):
        from core.ai_detector import AIImageDetector
        meta = json.loads(Path(_local_or_hub(repo, "ai_meta.json")).read_text())
        self.det = AIImageDetector(_local_or_hub(repo, "clip_vision.safetensors"), _local_or_hub(repo, "ai_head.json"), meta)
        self.threshold = self.det.threshold
        self.info = f"CLIP ViT-B/16 + linear head, threshold {self.threshold:.3f}"

    def predict(self, images):
        return self.det.predict([np.asarray(im.convert("RGB")) for im in images])


class CommFor:
    """Community Forensics (Park & Owens, CVPR 2025): timm ViT with a 1-logit head, sigmoid = P(fake).
    Preprocessing follows the authors' test transform: resize the short side to 440, centre crop 384, ImageNet norm."""

    def __init__(self, repo: str):
        import timm
        from safetensors.torch import load_file
        from torchvision import transforms
        cfg = {}
        try:
            cfg = json.loads(Path(_local_or_hub(repo, "config.json")).read_text())
        except Exception:
            pass
        size, patch, msize = int(cfg.get("input_size", 384)), int(cfg.get("patch_size", 16)), cfg.get("model_size", "small")
        width = {"small": 384, "tiny": 192}[msize]
        net = timm.create_model(f"vit_{msize}_patch{patch}_{size}.augreg_in21k_ft_in1k", pretrained=False)
        net.head = torch.nn.Linear(width, 1)
        state = load_file(_local_or_hub(repo, "model.safetensors"))
        state = {k[4:] if k.startswith("vit.") else k: v for k, v in state.items()}
        net.load_state_dict(state, strict=True)
        self.net = net.eval()
        resize = {224: 256, 384: 440}[size]
        self.tf = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(size), transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.threshold = 0.5
        self.info = f"timm vit_{msize}_patch{patch}_{size}, 1 logit"

    @torch.inference_mode()
    def predict(self, images):
        x = torch.stack([self.tf(im.convert("RGB")) for im in images])
        return torch.sigmoid(self.net(x).float().squeeze(1)).numpy()


class HFClassifier:
    """Any transformers image-classification model; the 'fake' class is found from its label names."""

    def __init__(self, repo: str):
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.proc = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForImageClassification.from_pretrained(repo).eval()
        labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        fake = [i for i, n in labels.items() if any(w in n for w in FAKE_WORDS) and not any(r in n for r in REAL_WORDS)]
        if len(fake) != 1:
            raise ValueError(f"cannot tell which class is fake from labels {labels}")
        self.fake_idx = fake[0]
        self.threshold = 0.5
        self.info = f"{type(self.model).__name__}, labels {labels}, fake class {self.fake_idx}"

    @torch.inference_mode()
    def predict(self, images):
        inputs = self.proc(images=[im.convert("RGB") for im in images], return_tensors="pt")
        logits = self.model(**inputs).logits.float()
        return torch.softmax(logits, dim=1)[:, self.fake_idx].numpy()


LOADERS = {"ours": Ours, "commfor": CommFor, "hf": HFClassifier}


def df26_subset(token: str | None, fakes_per_generator: int, frames: int):
    """All real DF26 clips plus a fixed, hash-chosen subset of each generator's clips."""
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("DF26/DF26", repo_type="dataset", token=token,
                                  allow_patterns=["real/**", "fake/**", "metadata/**"]))
    vids = [(p, {"label": 0, "generator": "real", "video": "real/" + p.stem}) for p in sorted(root.glob("real/**/*.mp4"))]
    by_gen: dict[str, list[Path]] = {}
    for p in sorted(root.glob("fake/**/*.mp4")):
        by_gen.setdefault(p.parent.name, []).append(p)
    for gen, paths in sorted(by_gen.items()):
        for p in sorted(paths, key=lambda q: stable_hash(str(q.name)))[:fakes_per_generator]:
            vids.append((p, {"label": 1, "generator": gen, "video": f"{gen}/{p.stem}"}))
    print(f"DF26 subset: {sum(1 for _, m in vids if m['label'] == 0)} real, "
          f"{sum(1 for _, m in vids if m['label'] == 1)} fake videos, {frames} frames each", flush=True)
    yield from video_frames(vids, frames)


def score_source(name: str, source, models: dict, batch_size: int) -> pd.DataFrame:
    rows, batch, t0 = [], [], time.time()

    def flush():
        imgs = [im for im, _ in batch]
        scores = {}
        for m_name, m in models.items():
            try:
                scores[m_name] = m.predict(imgs)
            except Exception as exc:  # one model failing on a batch must not stop the others
                print(f"[error] {m_name} on {name}: {type(exc).__name__}: {exc}", flush=True)
                scores[m_name] = np.full(len(imgs), np.nan)
        for i, (_, meta) in enumerate(batch):
            rows.append(dict(meta, set=name, **{k: float(v[i]) for k, v in scores.items()}))
        batch.clear()

    for item in source:
        batch.append(item)
        if len(batch) >= batch_size:
            flush()
            if len(rows) % (batch_size * 20) == 0:
                print(f"  {name}: {len(rows)} images ({time.time() - t0:.0f}s)", flush=True)
    if batch:
        flush()
    print(f"{name}: {len(rows)} images, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, models: dict) -> dict:
    res = {}
    for m_name, m in models.items():
        r = {"info": m.info, "threshold": m.threshold}
        if m_name not in df:
            res[m_name] = r
            continue
        img = df[(df["set"] == "openfake_test") & df[m_name].notna()]
        if len(img):
            r["openfake_test_image"] = metrics(img["label"].to_numpy(), img[m_name].to_numpy(), m.threshold)
        vid = df[(df["set"] == "df26") & df[m_name].notna()]
        if len(vid):
            v = vid.groupby("video").agg(p=(m_name, "mean"), label=("label", "first"), generator=("generator", "first"))
            r["df26_video"] = metrics(v["label"].to_numpy(), v["p"].to_numpy(), m.threshold)
            real_p = v[v["label"] == 0]["p"]
            r["df26_video_per_generator"] = {
                g: {"videos": int(len(s)), "recall": round(float((s["p"] >= m.threshold).mean()), 4),
                    "auc_vs_real": round(float(_auc(np.r_[np.zeros(len(real_p)), np.ones(len(s))],
                                                     np.r_[real_p.to_numpy(), s["p"].to_numpy()])), 4)}
                for g, s in v[v["label"] == 1].groupby("generator")}
        res[m_name] = r
    return res


def _auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def verdict(res: dict, baseline: str) -> list[str]:
    base = res.get(baseline, {})
    lines = []
    for name, r in res.items():
        if name == baseline:
            continue
        try:
            a = r["openfake_test_image"]["roc_auc"] > base["openfake_test_image"]["roc_auc"]
            b = r["df26_video"]["roc_auc"] > base["df26_video"]["roc_auc"]
        except KeyError:
            lines.append(f"- {name}: not comparable (missing results)")
            continue
        lines.append(f"- {name}: OpenFake AUC {'higher' if a else 'not higher'}, DF26 video AUC "
                     f"{'higher' if b else 'not higher'} than {baseline} -> "
                     f"{'**replaces it**' if a and b else 'does not replace it'}")
    return lines


def write_report(res: dict, out: Path, baseline: str, counts: dict) -> None:
    f = lambda d, k: "n/a" if not d or d.get(k) is None else f"{d[k]:.3f}"  # noqa: E731
    lines = ["# AI-generated detector vs. pretrained Hugging Face detectors", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} by `training/compare_pretrained.py`. "
             f"Data: {counts}.", "",
             "Decision rule (fixed before running): a candidate replaces the app's detector only if its ROC-AUC is "
             "higher on both OpenFake test images and DF26 videos.", "",
             "| Model | OpenFake AUC | OpenFake acc. | OpenFake FPR | OpenFake recall | DF26 video AUC | DF26 bal. acc. | "
             "DF26 FPR | DF26 recall | Threshold |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        o, d = r.get("openfake_test_image"), r.get("df26_video")
        lines.append(f"| {name} | {f(o,'roc_auc')} | {f(o,'accuracy')} | {f(o,'false_positive_rate')} | {f(o,'recall')} | "
                     f"{f(d,'roc_auc')} | {f(d,'balanced_accuracy')} | {f(d,'false_positive_rate')} | {f(d,'recall')} | "
                     f"{r['threshold']:.3f} |")
    lines += ["", "## Verdict", ""] + verdict(res, baseline)
    lines += ["", "## Models", ""] + [f"- **{n}**: {r['info']}" for n, r in res.items()]
    gens = sorted({g for r in res.values() for g in r.get("df26_video_per_generator", {})})
    if gens:
        lines += ["", "## DF26 recall per generator (at each model's own threshold)", "",
                  "| Generator | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
        for g in gens:
            lines.append(f"| {g} | " + " | ".join(
                f"{r.get('df26_video_per_generator', {}).get(g, {}).get('recall', float('nan')):.3f}" for r in res.values()) + " |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--openfake-per-class", type=int, default=1000)
    ap.add_argument("--df26-fakes-per-generator", type=int, default=60)
    ap.add_argument("--df26-frames", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", nargs="*", help="subset of candidate names")
    ap.add_argument("--candidate", action="append", default=[],
                    help="extra or replacement candidate as name=kind:repo_or_folder (kind: ours|commfor|hf)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))
    cands = dict(CANDIDATES)
    for c in args.candidate:
        name, spec = c.split("=", 1)
        kind, repo = spec.split(":", 1)
        cands[name] = (kind, repo)
    if args.only:
        cands = {k: v for k, v in cands.items() if k in args.only}
    models = {}
    for name, (kind, repo) in cands.items():
        try:
            models[name] = LOADERS[kind](repo)
            print(f"loaded {name}: {models[name].info}", flush=True)
        except Exception as exc:
            print(f"[error] could not load {name} ({repo}): {type(exc).__name__}: {exc}", flush=True)
    if not models:
        raise SystemExit("no model could be loaded")
    baseline = next(iter(models))

    parts = []
    path = out / "predictions_openfake.csv"
    if path.exists():
        parts.append(pd.read_csv(path))
    else:
        d = score_source("openfake_test", openfake("test", args.openfake_per_class, args.seed + 3), models, args.batch_size)
        d.to_csv(path, index=False)
        parts.append(d)
    path = out / "predictions_df26.csv"
    if path.exists():
        parts.append(pd.read_csv(path))
    else:
        try:
            d = score_source("df26", df26_subset(os.environ.get("HF_TOKEN"), args.df26_fakes_per_generator, args.df26_frames),
                             models, args.batch_size)
            d.to_csv(path, index=False)
            parts.append(d)
        except Exception as exc:
            print(f"[error] df26: {type(exc).__name__}: {exc}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    counts = {s: int(n) for s, n in df.groupby("set").size().items()}
    res = summarise(df, models)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    write_report(res, out, baseline, counts)


if __name__ == "__main__":
    main()
