"""Train and evaluate the AI-generated image/video detector on CLIP features.

Protocol (version 2, fixed before running):
  * Train: AI and real images (OpenFake, Community Forensics, COCO) plus AI and real *video frames*
    (TIP-I2V CogVideoX/SVD/Open-Sora; FF++, DFD actors, MSR-VTT), so "looks like a video frame"
    cannot act as a shortcut for "real" (the main failure of version 1).
  * Features: CLS tokens of intermediate CLIP blocks (RINE, ECCV 2024) and/or the pooled output.
  * Validation, unseen in training: image = Community Forensics held-out generators + COCO val;
    video = TIP-I2V Pika + I2VGen-XL + held-out MSR-VTT clips and DFD actors.
    Score = mean of image and video validation ROC-AUC. It selects backbone, layer set and C;
    the threshold is Youden's J on all validation samples.
  * Backbone rule: ViT-B/16 (about 4x faster on CPU) unless ViT-L/14's score is >= 0.02 higher.
  * Test sets are the same as for version 1: openfake_test, df26, faces140k, ffpp_real_test.
    Version 2 was designed after seeing version-1 test results, so these numbers are not fully blind.

Usage:
  python -m training.ai_train_eval --features /tmp/aifeat --out weights_ai --eval-out outputs/evaluation_ai
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.evaluate import metrics, youden_threshold  # noqa: E402

TRAIN_SETS = ["openfake_train", "commfor_train", "coco_train", "ffpp_real_train", "dfd_real_train",
              "msrvtt_train", "tip_train"]
VAL_IMAGE = ["commfor_val", "coco_val"]
VAL_VIDEO = ["tip_val", "msrvtt_val", "dfd_real_val"]
TEST_SETS = {
    "openfake_test": "OpenFake test: held-out image generators",
    "df26": "DF26: held-out video generators (2026)",
    "faces140k": "140k faces: StyleGAN vs FFHQ",
    "openfake_val": "OpenFake validation: seen generators",
    "ffpp_real_test": "FF++ real test videos (false alarms only)",
    "tip_val": "TIP-I2V Pika + I2VGen-XL (validation, unseen in training)",
}
VIDEO_SETS = {"df26", "ffpp_real_test", "tip_val"}
C_GRID = [0.3, 1.0, 3.0, 10.0, 30.0]
L14_MARGIN = 0.02


def load(features: Path, name: str, backbone: str) -> tuple[np.ndarray, pd.DataFrame] | None:
    """Returns (N, L+1, D) float16 layer features and the metadata, or None if missing."""
    path = features / f"{name}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    if backbone not in z:
        return None
    return z[backbone], pd.DataFrame(json.loads(str(z["meta"])))


def layer_configs(n_layers: int) -> dict[str, list[int]]:
    """Index n_layers is the pooled output; 0..n_layers-1 are block CLS tokens."""
    cfg = {"pooled": [n_layers],
           "last4+pooled": list(range(n_layers - 4, n_layers)) + [n_layers],
           "every_other+pooled": list(range(1, n_layers, 2)) + [n_layers]}
    if n_layers <= 12:
        cfg["all"] = list(range(n_layers)) + [n_layers]
    return cfg


def flat(x: np.ndarray, layers: list[int]) -> np.ndarray:
    return x[:, layers].reshape(len(x), -1).astype(np.float32)


class Head:
    """L2-regularised, class-balanced logistic regression trained with full-batch L-BFGS (GPU if present).
    Equivalent to sklearn LogisticRegression(C, class_weight='balanced') but fast on 10k+ dimensions."""

    def __init__(self, C: float):
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Head":
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y.astype(np.float32)).to(dev)
        pos = float(yt.mean())
        sw = torch.where(yt == 1, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True)
        b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")
        lam = 1.0 / (self.C * len(y))

        def closure():
            opt.zero_grad()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, weight=sw)
                    + 0.5 * lam * (w * w).sum())
            loss.backward()
            return loss

        opt.step(closure)
        self.coef_ = w.detach().cpu().numpy()[None, :]
        self.intercept_ = b.detach().cpu().numpy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-(X @ self.coef_[0] + self.intercept_[0])))
        return np.stack([1 - p, p], axis=1)


def gather(features: Path, names: list[str], backbone: str):
    parts = [(n, load(features, n, backbone)) for n in names]
    parts = [(n, p) for n, p in parts if p is not None]
    if not parts:
        return None, None, {}
    X = np.concatenate([p[0] for _, p in parts])
    y = np.concatenate([p[1]["label"].to_numpy() for _, p in parts])
    return X, y, {n: int(len(p[1])) for n, p in parts}


def auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


REAL_VIDEO_TRAIN = {"ffpp_real_train", "dfd_real_train", "msrvtt_train"}
FAKE_VIDEO_TRAIN = {"tip_train"}


def check_balance(features: Path) -> None:
    """Refuse to train if only one class of video frames is present: that teaches 'video = real' (version 1)
    or 'video = AI' instead of real vs. generated."""
    have = {n for n in TRAIN_SETS if (features / f"{n}.npz").exists()}
    real_v, fake_v = have & REAL_VIDEO_TRAIN, have & FAKE_VIDEO_TRAIN
    if bool(real_v) != bool(fake_v):
        sys.exit(f"Unbalanced video training data: real video sources {sorted(real_v) or 'none'}, "
                 f"AI video sources {sorted(fake_v) or 'none'}. Fix the missing sources before training.")
    print(f"Training sources: {sorted(have)}", flush=True)


def fit_backbone(features: Path, backbone: str) -> dict | None:
    X, y, sources = gather(features, TRAIN_SETS, backbone)
    Xi, yi, _ = gather(features, VAL_IMAGE, backbone)
    Xv, yv, _ = gather(features, VAL_VIDEO, backbone)
    if X is None or (Xi is None and Xv is None):
        return None
    n_layers = X.shape[1] - 1
    best = None
    for cname, layers in layer_configs(n_layers).items():
        Xf = flat(X, layers)
        for C in C_GRID:
            clf = Head(C).fit(Xf, y)
            scores = {}
            if Xi is not None:
                scores["image_val_auc"] = auc(yi, clf.predict_proba(flat(Xi, layers))[:, 1])
            if Xv is not None:
                scores["video_val_auc"] = auc(yv, clf.predict_proba(flat(Xv, layers))[:, 1])
            score = float(np.nanmean(list(scores.values())))
            print(f"  {backbone} {cname:<20} C={C:<5} " + " ".join(f"{k} {v:.4f}" for k, v in scores.items())
                  + f"  score {score:.4f}", flush=True)
            if best is None or score > best["val_auc"]:
                best = {"C": C, "layers": layers, "layer_config": cname, "val_auc": score, **scores, "clf": clf}
        del Xf
    clf, layers = best["clf"], best["layers"]
    pv = np.concatenate([clf.predict_proba(flat(a, layers))[:, 1] for a in (Xi, Xv) if a is not None])
    yv_all = np.concatenate([a for a in (yi, yv) if a is not None])
    best["threshold"] = youden_threshold(yv_all, pv)
    p_train = clf.predict_proba(flat(X, layers))[:, 1]
    best["train_acc"] = float(((p_train >= best["threshold"]) == y).mean())
    best["train_n"] = {"real": int((y == 0).sum()), "fake": int((y == 1).sum())}
    best["train_sources"] = sources
    return best


def evaluate_set(features: Path, name: str, backbone: str, clf, threshold: float, layers: list[int]) -> dict | None:
    data = load(features, name, backbone)
    if data is None:
        return None
    X, meta = data
    meta = meta.assign(p=clf.predict_proba(flat(X, layers))[:, 1])
    out: dict = {"description": TEST_SETS.get(name, name)}
    y = meta["label"].to_numpy()
    out["frame" if name in VIDEO_SETS else "image"] = metrics(y, meta["p"].to_numpy(), threshold)
    if name in VIDEO_SETS:
        vids = meta.groupby("video").agg(p=("p", "mean"), label=("label", "first"), generator=("generator", "first"))
        out["video"] = metrics(vids["label"].to_numpy(), vids["p"].to_numpy(), threshold)
        unit = vids
    else:
        unit = meta
    # per generator: recall at the threshold, and AUC against all real samples of the same set
    real = unit[unit["label"] == 0]
    per_gen = {}
    for gen, g in unit[unit["label"] == 1].groupby("generator"):
        row = {"n": int(len(g)), "recall": round(float((g["p"] >= threshold).mean()), 4)}
        if len(real):
            sub = pd.concat([real, g])
            row["auc"] = round(float(roc_auc_score(sub["label"], sub["p"])), 4)
        per_gen[str(gen)] = row
    if len(real):
        out["real_false_positive_rate"] = round(float((real["p"] >= threshold).mean()), 4)
    out["per_generator"] = dict(sorted(per_gen.items(), key=lambda kv: -kv[1]["n"]))
    return out


def export(backbone_id: str, clf, threshold: float, info: dict, wdir: Path, layers: list[int]) -> int:
    import torch
    from safetensors.torch import save_file
    from transformers import CLIPVisionModel

    model = CLIPVisionModel.from_pretrained(backbone_id)
    state = {k: v.detach().half().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(wdir / "clip_vision.safetensors"))
    cfg = model.config.to_dict()
    for k in ("transformers_version", "architectures", "torch_dtype", "dtype", "_name_or_path"):
        cfg.pop(k, None)
    (wdir / "ai_head.json").write_text(json.dumps({"coef": clf.coef_[0].astype(float).tolist(),
                                                   "intercept": float(clf.intercept_[0]), "layers": layers}))
    params = sum(p.numel() for p in model.parameters())
    meta = {"backbone": backbone_id, "vision_config": cfg, "input_size": 224, "version": 2,
            "feature": f"CLS tokens of blocks/pooled output {layers} (index {cfg['num_hidden_layers']} = pooled), each L2-normalised",
            "head": "logistic regression", "threshold": round(threshold, 4),
            "threshold_source": "Youden's J on validation: unseen image generators (Community Forensics), unseen video generators (TIP-I2V Pika, I2VGen-XL), held-out real photos and videos",
            "parameters": params, **info,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "torch_version": torch.__version__}
    (wdir / "ai_meta.json").write_text(json.dumps(meta, indent=2))
    return params


def write_report(res: dict, out: Path) -> None:
    lines = ["# AI-generated image / video detector: evaluation", "",
             f"Generated {res['generated_at']} by `training/ai_train_eval.py`. Test sets were not used for any choice.", "",
             f"Backbone **{res['model']['backbone']}** (frozen) + logistic regression, threshold **{res['model']['threshold']:.3f}** "
             f"({res['model']['threshold_source']}).", "",
             "## Model selection (validation: unseen image and video generators, held-out real photos and videos)", "",
             "| Backbone | Layers | Best C | Image val AUC | Video val AUC | Score |", "|---|---|---|---|---|---|"]
    for b, v in res["selection"].items():
        lines.append(f"| {b} | {v['layers']} | {v['C']} | {v.get('image_val_auc', float('nan')):.4f} | "
                     f"{v.get('video_val_auc', float('nan')):.4f} | {v['val_auc']:.4f} |")
    lines += ["", f"_{res['note']}_"]
    lines += ["", "## Test results", "",
              "| Evaluation set | Level | Real / Fake | Accuracy | Balanced acc. | Precision | Recall | F1 | ROC-AUC | FPR | FNR |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ev in res["evaluations"].values():
        for level in ("image", "frame", "video"):
            if level in ev:
                m = ev[level]
                auc = f"{m['roc_auc']:.3f}" if "roc_auc" in m else "n/a"
                lines.append(f"| {ev['description']} | {level} | {m['n_real']} / {m['n_fake']} | {m['accuracy']:.3f} | "
                             f"{m['balanced_accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {auc} | "
                             f"{m['false_positive_rate']:.3f} | {m['false_negative_rate']:.3f} |")
    for key, ev in res["evaluations"].items():
        if ev.get("per_generator"):
            unit = "videos" if key in VIDEO_SETS else "images"
            lines += ["", f"### {ev['description']}: per generator", "", f"| Generator | Fake {unit} | Recall | ROC-AUC vs real |", "|---|---|---|---|"]
            for g, m in ev["per_generator"].items():
                lines.append(f"| {g} | {m['n']} | {m['recall']:.3f} | {m.get('auc', float('nan')):.3f} |")
    t = res["training"]
    lines += ["", "## Training vs. test", "",
              f"Training accuracy {t['train_acc']:.3f} on {t['train_n']['real']} real / {t['train_n']['fake']} fake training images "
              "(JPEG re-encoded, same threshold). Compare with the test rows above.", "", "![ROC curves](roc_curve.png)", ""]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True, help="weights folder for clip_vision.safetensors, ai_head.json, ai_meta.json")
    ap.add_argument("--eval-out", required=True)
    args = ap.parse_args()
    features, wdir, eout = Path(args.features), Path(args.out), Path(args.eval_out)
    wdir.mkdir(parents=True, exist_ok=True)
    eout.mkdir(parents=True, exist_ok=True)
    backbones = json.loads((features / "backbones.json").read_text())
    check_balance(features)

    fits = {}
    for b in backbones:
        print(f"Fitting {b}", flush=True)
        fit = fit_backbone(features, b)
        if fit:
            fits[b] = fit
    if not fits:
        sys.exit("No training/validation features found")
    chosen = "B16" if "B16" in fits else next(iter(fits))
    if "L14" in fits and "B16" in fits and fits["L14"]["val_auc"] >= fits["B16"]["val_auc"] + L14_MARGIN:
        chosen = "L14"
    fit = fits[chosen]
    print(f"Chosen backbone {chosen} (val AUC {fit['val_auc']:.4f}), threshold {fit['threshold']:.4f}", flush=True)

    evaluations = {}
    other = {}
    for name in TEST_SETS:
        ev = evaluate_set(features, name, chosen, fit["clf"], fit["threshold"], fit["layers"])
        if ev:
            evaluations[name] = ev
        for b, f in fits.items():  # transparency: every backbone's AUC on every set
            e = evaluate_set(features, name, b, f["clf"], f["threshold"], f["layers"])
            if e:
                level = "video" if "video" in e else ("frame" if "frame" in e else "image")
                other.setdefault(name, {})[b] = e[level].get("roc_auc")

    params = export(backbones[chosen], fit["clf"], fit["threshold"],
                    {"C": fit["C"], "layer_config": fit["layer_config"], "val_score": round(fit["val_auc"], 4),
                     "train_n": fit["train_n"], "train_sources": fit["train_sources"]}, wdir, fit["layers"])
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"backbone": backbones[chosen], "backbone_key": chosen, "parameters": params,
                  "threshold": round(fit["threshold"], 4),
                  "threshold_source": "Youden's J on validation: unseen image and video generators, held-out real photos and videos"},
        "selection": {b: {"C": f["C"], "layers": f["layer_config"], "val_auc": round(f["val_auc"], 4),
                          **{k: round(f[k], 4) for k in ("image_val_auc", "video_val_auc") if k in f}}
                      for b, f in fits.items()},
        "version": 2,
        "note": "Designed after seeing version-1 test results; test sets are unchanged, so they are not fully blind.",
        "selection_rule": f"B16 unless L14 validation score (mean of image and video validation ROC-AUC) is higher by >= {L14_MARGIN}",
        "auc_by_backbone": other,
        "training": {"train_acc": round(fit["train_acc"], 4), "train_n": fit["train_n"], "train_sources": fit["train_sources"]},
        "evaluations": evaluations,
    }
    (eout / "metrics.json").write_text(json.dumps(res, indent=2))

    fig, ax = plt.subplots(figsize=(6, 5.2))
    for ev in evaluations.values():
        m = ev.get("video") or ev.get("image") or ev.get("frame")
        if m and "roc" in m:
            ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], label=f"{ev['description']} (AUC {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("AI-generated detector: ROC (video level for videos)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(eout / "roc_curve.png", dpi=130)
    plt.close(fig)
    write_report(res, eout)
    print((eout / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
