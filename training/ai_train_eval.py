"""Train and evaluate the AI-generated image/video detector on CLIP features.

Protocol (fixed before looking at any test number):
  * Train: openfake_train + commfor_train + ffpp_real_train.
  * Validation: commfor_val, whose generators never appear in training. It selects the
    regularisation strength C, the backbone and the decision threshold (Youden's J).
  * Backbone rule: ViT-B/16 is kept (about 4x faster on CPU) unless ViT-L/14 beats it on
    validation ROC-AUC by at least 0.02.
  * Test sets are used once, for reporting: openfake_test (held-out generators), df26
    (held-out video generators, video level), faces140k, ffpp_real_test.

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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.evaluate import metrics, youden_threshold  # noqa: E402

TRAIN_SETS = ["openfake_train", "commfor_train", "ffpp_real_train"]
VAL_SET = "commfor_val"
TEST_SETS = {
    "openfake_test": "OpenFake test: held-out image generators",
    "df26": "DF26: held-out video generators (2026)",
    "faces140k": "140k faces: StyleGAN vs FFHQ",
    "openfake_val": "OpenFake validation: seen generators",
    "ffpp_real_test": "FF++ real test videos (false alarms only)",
}
VIDEO_SETS = {"df26", "ffpp_real_test"}
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
L14_MARGIN = 0.02


def load(features: Path, name: str, backbone: str) -> tuple[np.ndarray, pd.DataFrame] | None:
    path = features / f"{name}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    if backbone not in z:
        return None
    return z[backbone].astype(np.float32), pd.DataFrame(json.loads(str(z["meta"])))


def fit_backbone(features: Path, backbone: str) -> dict | None:
    parts = [load(features, n, backbone) for n in TRAIN_SETS]
    parts = [p for p in parts if p is not None]
    val = load(features, VAL_SET, backbone)
    if not parts or val is None:
        return None
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1]["label"].to_numpy() for p in parts])
    Xv, yv = val[0], val[1]["label"].to_numpy()
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(X, y)
        auc = roc_auc_score(yv, clf.predict_proba(Xv)[:, 1])
        print(f"  {backbone} C={C:<5} val AUC {auc:.4f}", flush=True)
        if best is None or auc > best["val_auc"]:
            best = {"C": C, "val_auc": float(auc), "clf": clf}
    clf = best["clf"]
    best["threshold"] = youden_threshold(yv, clf.predict_proba(Xv)[:, 1])
    p_train = clf.predict_proba(X)[:, 1]
    best["train_acc"] = float(((p_train >= best["threshold"]) == y).mean())
    best["train_n"] = {"real": int((y == 0).sum()), "fake": int((y == 1).sum())}
    best["train_sources"] = {n: int(len(p[1])) for n, p in zip(TRAIN_SETS, [load(features, n, backbone) for n in TRAIN_SETS]) if p is not None}
    return best


def evaluate_set(features: Path, name: str, backbone: str, clf, threshold: float) -> dict | None:
    data = load(features, name, backbone)
    if data is None:
        return None
    X, meta = data
    meta = meta.assign(p=clf.predict_proba(X)[:, 1])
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


def export(backbone_id: str, clf, threshold: float, info: dict, wdir: Path) -> int:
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
                                                   "intercept": float(clf.intercept_[0])}))
    params = sum(p.numel() for p in model.parameters())
    meta = {"backbone": backbone_id, "vision_config": cfg, "input_size": 224, "feature": "pooler_output, L2-normalised",
            "head": "logistic regression", "threshold": round(threshold, 4),
            "threshold_source": "Youden's J on Community Forensics validation generators (unseen in training)",
            "parameters": params, **info,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "torch_version": torch.__version__}
    (wdir / "ai_meta.json").write_text(json.dumps(meta, indent=2))
    return params


def write_report(res: dict, out: Path) -> None:
    lines = ["# AI-generated image / video detector: evaluation", "",
             f"Generated {res['generated_at']} by `training/ai_train_eval.py`. Test sets were not used for any choice.", "",
             f"Backbone **{res['model']['backbone']}** (frozen) + logistic regression, threshold **{res['model']['threshold']:.3f}** "
             f"({res['model']['threshold_source']}).", "",
             "## Backbone selection (validation: unseen Community Forensics generators)", "",
             "| Backbone | Best C | Validation ROC-AUC |", "|---|---|---|"]
    for b, v in res["selection"].items():
        lines.append(f"| {b} | {v['C']} | {v['val_auc']:.4f} |")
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
        ev = evaluate_set(features, name, chosen, fit["clf"], fit["threshold"])
        if ev:
            evaluations[name] = ev
        for b, f in fits.items():  # transparency: every backbone's AUC on every set
            e = evaluate_set(features, name, b, f["clf"], f["threshold"])
            if e:
                level = "video" if "video" in e else ("frame" if "frame" in e else "image")
                other.setdefault(name, {})[b] = e[level].get("roc_auc")

    params = export(backbones[chosen], fit["clf"], fit["threshold"],
                    {"C": fit["C"], "val_auc": round(fit["val_auc"], 4), "train_n": fit["train_n"],
                     "train_sources": fit["train_sources"]}, wdir)
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"backbone": backbones[chosen], "backbone_key": chosen, "parameters": params,
                  "threshold": round(fit["threshold"], 4),
                  "threshold_source": "Youden's J on unseen-generator validation (Community Forensics)"},
        "selection": {b: {"C": f["C"], "val_auc": round(f["val_auc"], 4)} for b, f in fits.items()},
        "selection_rule": f"B16 unless L14 validation AUC is higher by >= {L14_MARGIN}",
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
