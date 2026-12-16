"""Fine-tune an ImageNet-pretrained backbone for real/fake face classification.

Usage:
    python -m training.train --data /data/faces --out weights/ --epochs 12
Writes model.safetensors, model_meta.json and history.json to --out.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from core.model import build_model, count_parameters  # noqa: E402
from training.dataset import (  # noqa: E402
    AUGMENT_VERSIONS, FaceCropDataset, build_eval_transform, build_train_transform, read_manifest,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> np.ndarray:
    model.eval()
    probs = np.zeros(len(loader.dataset), dtype=np.float32)
    for x, _, idx in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last))
        probs[idx.numpy()] = torch.sigmoid(logits.float().squeeze(1)).cpu().numpy()
    return probs


def val_scores(df, probs) -> dict:
    y = df["label"].to_numpy()
    frame_auc = roc_auc_score(y, probs)
    vid = df.assign(p=probs).groupby("video_key").agg(p=("p", "mean"), y=("label", "first"))
    return {
        "val_frame_auc": float(frame_auc),
        "val_frame_acc": float(((probs >= 0.5) == y).mean()),
        "val_video_auc": float(roc_auc_score(vid["y"], vid["p"])),
        "val_video_acc": float(((vid["p"] >= 0.5) == vid["y"]).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with manifest.csv and face crops")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default=config.DEFAULT_ARCH)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on validation video AUC")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--augment", default="small-faces", choices=AUGMENT_VERSIONS,
                    help="v1 = first model's recipe; small-faces adds 40-160 px compressed, upscaled faces")
    ap.add_argument("--no-pretrained", action="store_true", help="debug only: random init")
    ap.add_argument("--limit", type=int, default=0, help="debug only: cap samples per split")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = read_manifest(args.data)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if args.limit:
        def cap(frame):
            per_class = args.limit // 2
            return pd.concat([g.sample(min(len(g), per_class), random_state=args.seed)
                              for _, g in frame.groupby("label")]).reset_index(drop=True)
        train_df, val_df = cap(train_df), cap(val_df)
    leak = set(train_df["video_id"].str.split("_").explode()) & set(val_df["video_id"].str.split("_").explode())
    if leak and not args.limit:
        raise RuntimeError(f"Identity leakage between train and val: {sorted(leak)[:10]}")
    n_pos, n_neg = int(train_df["label"].sum()), int((1 - train_df["label"]).sum())
    print(f"device={device} train={len(train_df)} (real {n_neg} / fake {n_pos}) val={len(val_df)} "
          f"compression={sorted(train_df['compression'].unique())} augment={args.augment}", flush=True)

    model = build_model(args.arch, pretrained=not args.no_pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)
    data_cfg = model.pretrained_cfg
    mean, std = tuple(data_cfg.get("mean", config.IMAGENET_MEAN)), tuple(data_cfg.get("std", config.IMAGENET_STD))

    loader_kw = dict(num_workers=args.workers, pin_memory=amp, worker_init_fn=_worker_seed,
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(FaceCropDataset(train_df, args.data, build_train_transform(config.INPUT_SIZE, mean, std, args.augment)),
                              batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(FaceCropDataset(val_df, args.data, build_eval_transform(config.INPUT_SIZE, config.CROP_SIZE, mean, std)),
                            batch_size=args.batch_size * 2, shuffle=False, **loader_kw)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup = int(args.warmup_epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / max(1, warmup) if s < warmup else
                                                  0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    history, best, bad_epochs = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for step, (x, y, _) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x).squeeze(1)
                loss = criterion(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += ((logits.detach() > 0).float() == y).sum().item()
            seen += len(y)
            if step % 100 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss_sum / seen:.4f}", flush=True)

        scores = val_scores(val_df, predict(model, val_loader, device, amp))
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_acc": correct / max(seen, 1),
               "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - t0, 1), **scores}
        history.append(row)
        print(json.dumps(row), flush=True)

        if scores["val_video_auc"] > best:
            best, bad_epochs = scores["val_video_auc"], 0
            state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
            save_file(state, str(out / config.WEIGHTS_FILENAME))
            meta = {
                "arch": args.arch, "num_classes": 1, "positive_class": "fake",
                "input_size": config.INPUT_SIZE, "crop_size": config.CROP_SIZE, "face_margin": config.FACE_MARGIN,
                "face_detector": config.FACE_DETECTOR_PATH.name, "mean": list(mean), "std": list(std),
                "threshold": 0.5, "threshold_source": "default (run training/evaluate.py to calibrate on validation)",
                "parameters": count_parameters(model), "best_epoch": epoch, "best_val_video_auc": best,
                "augment": args.augment, "compression": sorted(train_df["compression"].unique().tolist()),
                "train_args": vars(args),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "torch_version": torch.__version__,
            }
            (out / config.META_FILENAME).write_text(json.dumps(meta, indent=2))
            print(f"  saved best checkpoint (val video AUC {best:.4f})", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs", flush=True)
                break
        (out / "history.json").write_text(json.dumps(history, indent=2))

    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Done. Best validation video AUC: {best:.4f}")


if __name__ == "__main__":
    main()
