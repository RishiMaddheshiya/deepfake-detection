"""Evaluate a trained checkpoint on held-out data and write documentation-ready results.

1. Picks the decision threshold on the *validation* split (Youden's J) and stores it in model_meta.json.
2. Reports frame-level and video-level metrics on:
   - FF++ test split (Deepfakes, Face2Face, FaceSwap, NeuralTextures; never seen in training)
   - FaceShifter test videos (a manipulation method excluded from training)
   - DeepFakeDetection (a different dataset, cross-dataset generalisation)
   - FF++ c40 test videos, if the manifest has them (heavy H.264 compression)
   - Small faces: the c23 test crops re-rendered as 96 / 64 / 48 px faces with JPEG 60, then upscaled the way
     the app upscales small faces (phone and messaging-app video)
3. Writes metrics.json, RESULTS.md, confusion-matrix and ROC plots and per-frame predictions.

Usage:
    python -m training.evaluate --data /data/faces --weights weights/ --out outputs/evaluation
    # an older model, with its own deployed threshold, on the same data (for before/after comparisons):
    python -m training.evaluate --data /data/faces --weights old_weights/ --out eval_old --keep-threshold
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
import torch  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core.inference import DeepfakeClassifier  # noqa: E402
from training.dataset import Degrade, FaceCropDataset, build_eval_transform, read_manifest  # noqa: E402

TEST_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
SMALL_FACE_TESTS = [(96, 60), (64, 60), (48, 60)]   # (face size in px, JPEG quality)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int))
        out["roc"] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def video_level(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("video_key").agg(p=("p", "mean"), label=("label", "first"), method=("method", "first"))


def evaluate_subset(df: pd.DataFrame, threshold: float, description: str) -> dict:
    vids = video_level(df)
    return {
        "description": description,
        "frame": metrics(df["label"].to_numpy(), df["p"].to_numpy(), threshold),
        "video": metrics(vids["label"].to_numpy(), vids["p"].to_numpy(), threshold),
    }


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    return float(np.clip(thr[best], 0.05, 0.95))


def plot_confusion(ax, cm: dict, title: str) -> None:
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(mat, cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=13,
                color="white" if v > mat.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)


def write_markdown(res: dict, path: Path) -> None:
    lines = [
        "# Evaluation results", "",
        f"Generated {res['generated_at']} by `training/evaluate.py`. All numbers come from held-out data.", "",
        f"Model: `{res['model']['arch']}` ({res['model']['parameters'] / 1e6:.1f} M parameters), "
        f"decision threshold **{res['model']['threshold']:.3f}** ({res['model']['threshold_source']}).", "",
        "| Evaluation set | Level | Real / Fake | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, ev in res["evaluations"].items():
        for level in ("frame", "video"):
            m = ev[level]
            lines.append(f"| {ev['description']} | {level} | {m['n_real']} / {m['n_fake']} | {m['accuracy']:.3f} | "
                         f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m.get('roc_auc', float('nan')):.3f} | "
                         f"{m['false_positive_rate']:.3f} | {m['false_negative_rate']:.3f} |")
    lines += ["", "## FF++ test split, per manipulation method (real test videos vs. that method)", "",
              "| Method | Videos (fake) | Frame AUC | Video AUC | Video recall |", "|---|---|---|---|---|"]
    for method, m in res["per_method"].items():
        lines.append(f"| {method} | {m['n_fake_videos']} | {m['frame_auc']:.3f} | {m['video_auc']:.3f} | {m['video_recall']:.3f} |")
    fp = res["dataset"].get("face_px")
    if fp:
        lines += ["", "## Detected face sizes (px, longer side of the face box)", "",
                  "| Set | Faces | 5% | 25% | Median | 75% |", "|---|---|---|---|---|---|"]
        for name, d in fp.items():
            lines.append(f"| {name} | {int(d['count'])} | {d['5%']:.0f} | {d['25%']:.0f} | {d['50%']:.0f} | {d['75%']:.0f} |")
    t = res.get("training")
    if t:
        lines += ["", "## Training vs. validation (not test)", "",
                  f"Best epoch {t['best_epoch']} of {t['epochs_run']}. Training accuracy at that epoch "
                  f"{t['train_acc_at_best']:.3f} (augmented training frames, threshold 0.5); "
                  f"validation frame accuracy {t['val_frame_acc_at_best']:.3f}, validation video AUC {t['val_video_auc_at_best']:.3f}."]
    lines += ["", "![Confusion matrices](confusion_matrix.png)", "", "![ROC curves](roc_curve.png)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help="folder with model.safetensors and model_meta.json")
    ap.add_argument("--out", default=str(config.EVAL_DIR))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-threshold", action="store_true",
                    help="use the threshold already in model_meta.json (do not recalibrate or rewrite it)")
    args = ap.parse_args()

    wdir, out = Path(args.weights), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = wdir / config.META_FILENAME
    meta = json.loads(meta_path.read_text())
    clf = DeepfakeClassifier(wdir / config.WEIGHTS_FILENAME, meta)
    model, device = clf.model, clf.device
    amp = device.type == "cuda"

    def score(frame: pd.DataFrame, degrade: Degrade | None = None, label: str = "") -> np.ndarray:
        tf = build_eval_transform(clf.input_size, clf.crop_size, clf.mean, clf.std, degrade)
        loader = DataLoader(FaceCropDataset(frame, args.data, tf), batch_size=args.batch_size, num_workers=args.workers)
        probs = np.zeros(len(frame), dtype=np.float32)
        with torch.inference_mode():
            for x, _, idx in loader:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(x.to(device))
                probs[idx.numpy()] = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
                print(f"\r{label}{idx[-1].item() + 1}/{len(frame)}", end="", flush=True)
        print()
        return probs

    df = read_manifest(args.data)
    df = df[df["split"].isin(["val", "test", "test_faceshifter", "dfd"])].reset_index(drop=True)
    df["p"] = score(df)
    df.drop(columns=["path"]).to_csv(out / "predictions.csv", index=False)

    val = df[df["split"] == "val"]
    if args.keep_threshold:
        threshold = float(meta["threshold"])
    else:
        threshold = youden_threshold(val["label"].to_numpy(), val["p"].to_numpy())
        levels = "/".join(sorted(val["compression"].unique()))
        meta.update({"threshold": round(threshold, 4),
                     "threshold_source": f"Youden's J on the FF++ {levels} validation split (frame level)"})
        meta_path.write_text(json.dumps(meta, indent=2))

    is_c23 = df["compression"] == "c23"
    test = df[(df["split"] == "test") & is_c23]
    test_real = test[test["label"] == 0]
    evaluations = {"ffpp_test": evaluate_subset(test, threshold, "FF++ c23 test (4 seen methods)")}
    test40 = df[(df["split"] == "test") & (df["compression"] == "c40")]
    if len(test40) and test40["label"].nunique() == 2:
        evaluations["ffpp_test_c40"] = evaluate_subset(test40, threshold, "FF++ c40 test (heavy compression)")
    for face_px, quality in SMALL_FACE_TESTS:
        small = test.drop(columns="p").reset_index(drop=True)
        small["p"] = score(small, Degrade(face_px, quality), f"{face_px}px ")
        evaluations[f"small_faces_{face_px}"] = evaluate_subset(
            small, threshold, f"FF++ c23 test, faces re-rendered at {face_px} px + JPEG {quality}")
    fs = df[(df["split"] == "test_faceshifter") & is_c23]
    if len(fs):
        evaluations["faceshifter_unseen"] = evaluate_subset(pd.concat([test_real, fs]), threshold,
                                                            "FaceShifter (unseen method)")
    dfd = df[(df["split"] == "dfd") & is_c23]
    if len(dfd) and dfd["label"].nunique() == 2:
        evaluations["dfd_cross_dataset"] = evaluate_subset(dfd, threshold, "DeepFakeDetection (cross-dataset)")

    per_method = {}
    for method in TEST_METHODS:
        sub = pd.concat([test_real, test[test["method"] == method]])
        if sub["label"].nunique() < 2:
            continue
        vids = video_level(sub)
        fake_v = vids[vids["label"] == 1]
        per_method[method] = {
            "n_fake_videos": int(len(fake_v)),
            "frame_auc": round(float(roc_auc_score(sub["label"], sub["p"])), 4),
            "video_auc": round(float(roc_auc_score(vids["label"], vids["p"])), 4),
            "video_recall": round(float((fake_v["p"] >= threshold).mean()), 4),
        }

    training = None
    hist_path = wdir / "history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        best = max(hist, key=lambda r: r["val_video_auc"])
        training = {"epochs_run": len(hist), "best_epoch": best["epoch"], "train_acc_at_best": round(best["train_acc"], 4),
                    "train_loss_at_best": round(best["train_loss"], 4), "val_frame_acc_at_best": round(best["val_frame_acc"], 4),
                    "val_video_auc_at_best": round(best["val_video_auc"], 4), "history": hist}

    counts = (df.groupby(["split", "label", "compression"]).agg(videos=("video_key", "nunique"), frames=("p", "size"))
              .reset_index().to_dict(orient="records"))
    face_sizes = None
    if "face_px" in df:
        face_sizes = {name: {k: round(float(v), 1) for k, v in sub["face_px"].describe(percentiles=[0.05, 0.25, 0.5, 0.75]).items()}
                      for name, sub in (("ffpp_test_c23", test), ("dfd", dfd)) if len(sub)}
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {"arch": meta["arch"], "parameters": clf.num_parameters, "threshold": round(threshold, 4),
                  "threshold_source": meta["threshold_source"], "input_size": clf.input_size,
                  "augment": meta.get("augment", "v1"), "train_compression": meta.get("compression", ["c23"])},
        "dataset": {"name": "FaceForensics++", "compression": "/".join(sorted(df["compression"].unique())),
                    "split_protocol": "official FF++ pair splits (720/140/140 source videos), split by identity",
                    "frames_per_video": "train/val/test: 32 per real, 8 per fake video; DFD: 16 per video",
                    "counts": counts, "face_px": face_sizes},
        "training": training,
        "evaluations": evaluations,
        "per_method": per_method,
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=2))

    report = classification_report(test["label"], (test["p"] >= threshold).astype(int),
                                   target_names=["Real", "Fake"], digits=4)
    (out / "classification_report.txt").write_text(f"FF++ c23 test split, frame level, threshold {threshold:.4f}\n\n{report}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    plot_confusion(axes[0], evaluations["ffpp_test"]["frame"]["confusion_matrix"], "FF++ test: frames")
    plot_confusion(axes[1], evaluations["ffpp_test"]["video"]["confusion_matrix"], "FF++ test: videos")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for ev in evaluations.values():
        m = ev["video"]
        if "roc" in m:
            ax.plot(m["roc"]["fpr"], m["roc"]["tpr"], label=f"{ev['description']} (AUC {m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Video-level ROC")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=130)
    plt.close(fig)

    write_markdown(res, out / "RESULTS.md")
    print(f"threshold={threshold:.4f}")
    print((out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
