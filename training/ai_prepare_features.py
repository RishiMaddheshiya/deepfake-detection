"""Build CLIP feature sets for the AI-generated image/video detector.

Images are streamed from the Hugging Face Hub (nothing close to the full multi-TB datasets is
downloaded), decoded, preprocessed exactly as in the app (core.ai_detector.clip_preprocess) and
embedded by every requested CLIP backbone in one pass. Only the features are stored.

Sources and roles (no generator or real source used for testing appears in training):
  openfake_train  OpenFake core/train                          -> training (images)
  commfor_train   Community Forensics-Small, 80% of generators  -> training (images)
  coco_train      COCO 2017 train photos (real)                 -> training (images)
  ffpp_real_train FF++ c23 real videos (train split), frames    -> training (real video frames)
  dfd_real_train  Google DFD real actor videos, 4/5 of actors   -> training (real talking-head frames)
  msrvtt_train    MSR-VTT YouTube clips, 4/5 of clips (real)    -> training (real video frames)
  tip_train       TIP-I2V: CogVideoX-5B, SVD, Open-Sora videos  -> training (AI video frames)
  commfor_val     Community Forensics-Small, other 20% of generators (unseen) -> validation
  coco_val        COCO 2017 val photos (real)                   -> validation
  tip_val         TIP-I2V: Pika, I2VGen-XL (unseen video generators) -> validation
  dfd_real_val / msrvtt_val  held-out actors / clips (real video) -> validation
  openfake_val    OpenFake core/validation (seen generators)   -> reported only
  openfake_test   OpenFake core/test: held-out generators (e.g. nano-banana-pro, gpt-image, midjourney-7)
  df26            DF26 videos: Veo 3.1, Kling 3.0, Grok Imagine, Wan, Hunyuan, LTX (video level)
  faces140k       140k Real and Fake Faces (StyleGAN faces vs FFHQ), test folder
  ffpp_real_test  FF++ c23 real test videos, frames (false-alarm rate on real compressed video)

Usage (Kaggle GPU):
  python -m training.ai_prepare_features --out /tmp/aifeat --ff-root /tmp/ff --faces140k /kaggle/input/... --df26
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.ai_detector import clip_layer_features, clip_preprocess  # noqa: E402
from core.frame_extraction import iter_frames, read_video_info, sample_indices  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 200_000_000

BACKBONES = {"B16": "openai/clip-vit-base-patch16", "L14": "openai/clip-vit-large-patch14"}
SPLITS_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"


# ------------------------------------------------------------------ helpers
def stable_hash(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


MAX_SIDE = 1024  # CLIP sees 224 px; decoding huge originals (up to 8K) at full size exhausts RAM


def to_pil(data) -> Image.Image | None:
    """Decode and immediately cap the size at MAX_SIDE (JPEG draft mode decodes at reduced scale)."""
    try:
        if isinstance(data, Image.Image):
            img = data
        elif isinstance(data, dict):
            img = Image.open(io.BytesIO(data["bytes"])) if data.get("bytes") else Image.open(data["path"])
        else:
            img = Image.open(io.BytesIO(data))
        if img.format == "JPEG":
            img.draft("RGB", (MAX_SIDE, MAX_SIDE))
        img = img.convert("RGB")
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
        return img if min(img.size) >= 64 else None
    except Exception:
        return None


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    """Training-only: equalise compression across real and fake (always re-encode as JPEG) and vary resolution,
    so the classifier cannot separate classes by file format or size."""
    if rng.random() < 0.3:
        f = rng.uniform(0.5, 0.9)
        img = img.resize((max(64, int(img.width * f)), max(64, int(img.height * f))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(65, 95))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def shrink(img: Image.Image, max_side: int = 1024) -> Image.Image:
    """Cap very large images before preprocessing (CLIP sees 224 px anyway)."""
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.BICUBIC)
    return img


def ram_gb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:
        return float("nan")


class Quota:
    """Balanced sampling: per-class quota with a per-generator cap for diversity."""

    def __init__(self, per_class: int, gen_cap_frac: float = 0.12):
        self.per_class, self.cap = per_class, max(1, int(per_class * gen_cap_frac))
        self.cls, self.gen = Counter(), Counter()

    def take(self, label: int, generator: str) -> bool:
        if self.cls[label] >= self.per_class:
            return False
        if label == 1 and self.gen[generator] >= self.cap:
            return False
        self.cls[label] += 1
        self.gen[generator] += 1
        return True

    def full(self) -> bool:
        return self.cls[0] >= self.per_class and self.cls[1] >= self.per_class


# ------------------------------------------------------------------ sources (yield (PIL image, meta dict))
def openfake(split: str, per_class: int, seed: int) -> Iterator[tuple[Image.Image, dict]]:
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset("ComplexDataLab/OpenFake", "core", split=split, streaming=True)
    ds = ds.cast_column("image", HFImage(decode=False)).shuffle(seed=seed, buffer_size=400)
    q = Quota(per_class)
    for scanned, row in enumerate(ds):
        if scanned >= per_class * 8:  # stop even if a class cannot be filled (few generators)
            break
        label = 0 if str(row["label"]).lower() == "real" else 1
        gen = str(row.get("model") or ("real" if label == 0 else "unknown"))
        if not q.take(label, gen):
            if q.full():
                break
            continue
        img = to_pil(row["image"])
        if img is not None:
            yield img, {"label": label, "generator": gen, "item": str(row.get("row_id", ""))}


def commfor(role: str, per_class: int, seed: int) -> Iterator[tuple[Image.Image, dict]]:
    """role 'train': generators with hash%5 != 0; role 'val': the remaining (unseen) generators."""
    from datasets import load_dataset
    ds = load_dataset("OwensLab/CommunityForensics-Small", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=400)
    q = Quota(per_class, gen_cap_frac=0.05)
    for scanned, row in enumerate(ds):
        if scanned >= per_class * 20:  # about 4/5 of rows belong to the other role
            break
        label = int(row["label"])
        gen = str(row.get("model_name") or "real") if label == 1 else f"real:{row.get('real_source', '')}"
        key = gen if label == 1 else str(row.get("image_name", ""))
        is_val = stable_hash(key) % 5 == 0
        if is_val != (role == "val"):
            continue
        if not q.take(label, gen):
            if q.full():
                break
            continue
        img = to_pil(row["image_data"])
        if img is not None:
            yield img, {"label": label, "generator": gen, "item": str(row.get("image_name", ""))}


def video_frames(paths: Iterable[tuple[Path, dict]], frames_per_video: int) -> Iterator[tuple[Image.Image, dict]]:
    for path, meta in paths:
        try:
            info = read_video_info(path)
            for idx, frame in iter_frames(path, sample_indices(info.frame_count, frames_per_video)):
                yield shrink(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))), dict(meta, frame_index=idx)
        except Exception as exc:
            print(f"[skip] {path}: {exc}", flush=True)


def video_bytes_frames(data: bytes, meta: dict, frames: int, start_frac: float = 0.0) -> Iterator[tuple[Image.Image, dict]]:
    """Frames from an in-memory video (written to a temp file for OpenCV)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        tmp.write(data)
        tmp.flush()
        try:
            info = read_video_info(tmp.name)
            start = int(info.frame_count * start_frac)
            idx = [start + i for i in sample_indices(info.frame_count - start, frames)]
            for i, frame in iter_frames(tmp.name, idx):
                yield shrink(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))), dict(meta, frame_index=i)
        except Exception as exc:
            print(f"[skip] {meta.get('video')}: {exc}", flush=True)


MSRVTT_REPO, MSRVTT_FILE = "friedrichor/MSR-VTT", "MSRVTT_Videos.zip"
TIP_FILES = {"cogvideox-5b": "cog", "svd": "svd", "open-sora": "opensora", "pika": "pika", "i2vgen-xl": "i2vgenxl"}
TIP_ROLES = {"train": ["cogvideox-5b", "svd", "open-sora"], "val": ["pika", "i2vgen-xl"]}


def tip_i2v(role: str, videos_per_gen: int, frames: int) -> Iterator[tuple[Image.Image, dict]]:
    """AI video frames from TIP-I2V eval tars (CC BY-NC 4.0). Image-to-video clips start from a
    possibly real prompt image, so frames are sampled from the last 70% of each clip only."""
    import tarfile
    from huggingface_hub import hf_hub_download
    for gen in TIP_ROLES[role]:
        path = hf_hub_download("WenhaoWang/TIP-I2V", f"eval_videos_tar/{TIP_FILES[gen]}_videos_eval.tar", repo_type="dataset")
        n = 0
        with tarfile.open(path) as tar:
            for member in tar:
                if n >= videos_per_gen:
                    break
                if not member.isfile() or not member.name.lower().endswith((".mp4", ".webm", ".mov", ".avi", ".gif")):
                    continue
                data = tar.extractfile(member).read()
                n += 1
                yield from video_bytes_frames(data, {"label": 1, "generator": gen, "video": f"{gen}/{Path(member.name).stem}"},
                                              frames, start_frac=0.3)
        print(f"  TIP-I2V {gen}: {n} videos", flush=True)
        try:
            os.remove(os.path.realpath(path))  # free disk before the next tar
        except OSError:
            pass


def msrvtt(role: str, n_videos: int, frames: int) -> Iterator[tuple[Image.Image, dict]]:
    """Real YouTube clips from MSR-VTT (friedrichor/MSR-VTT, MSRVTT_Videos.zip, 2.2 GB). The zip is read
    directly (the `datasets` loader would try to decode the videos and needs a video backend);
    clip-level 4:1 train/val split."""
    import zipfile
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(MSRVTT_REPO, MSRVTT_FILE, repo_type="dataset")
    n = 0
    with zipfile.ZipFile(path) as zf:
        for name in sorted(zf.namelist()):
            if n >= n_videos:
                break
            if name.endswith("/") or not name.lower().endswith(".mp4") or "/__MACOSX/" in f"/{name}":
                continue
            key = Path(name).stem
            if (stable_hash(key) % 5 == 0) != (role == "val"):
                continue
            n += 1
            yield from video_bytes_frames(zf.read(name), {"label": 0, "generator": "msrvtt_real", "video": key}, frames)
    print(f"  MSR-VTT {role}: {n} videos", flush=True)


def coco(role: str, n: int, seed: int) -> Iterator[tuple[Image.Image, dict]]:
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset("detection-datasets/coco", split="train" if role == "train" else "val", streaming=True)
    ds = ds.cast_column("image", HFImage(decode=False)).shuffle(seed=seed, buffer_size=500)
    taken = 0
    for row in ds:
        img = to_pil(row["image"])
        if img is not None:
            taken += 1
            yield img, {"label": 0, "generator": "coco_real", "item": str(row.get("image_id", taken))}
        if taken >= n:
            break


def dfd_real(ff_root: str, role: str, frames: int) -> Iterator[tuple[Image.Image, dict]]:
    """Google DFD real actor videos (from the FF++ download script); split by actor id."""
    vdir = Path(ff_root) / "original_sequences" / "actors" / "c23" / "videos"
    vids = []
    for p in sorted(vdir.glob("*.mp4")):
        actor = p.stem.split("__")[0]
        if (stable_hash(actor) % 5 == 0) == (role == "val"):
            vids.append((p, {"label": 0, "generator": "dfd_real", "video": p.stem}))
    yield from video_frames(vids, frames)


def ffpp_real(ff_root: str, split_names: set[str], frames: int) -> Iterator[tuple[Image.Image, dict]]:
    import urllib.request
    ids = set()
    for s in split_names:
        pairs = json.loads(urllib.request.urlopen(SPLITS_URL.format(s)).read())
        ids |= {v for pair in pairs for v in pair}
    vdir = Path(ff_root) / "original_sequences" / "youtube" / "c23" / "videos"
    vids = [(p, {"label": 0, "generator": "ffpp_real", "video": p.stem}) for p in sorted(vdir.glob("*.mp4")) if p.stem in ids]
    yield from video_frames(vids, frames)


def df26(frames: int, token: str | None) -> Iterator[tuple[Image.Image, dict]]:
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("DF26/DF26", repo_type="dataset", token=token,
                                  allow_patterns=["real/**", "fake/**", "metadata/**"]))
    vids = []
    for p in sorted(root.glob("real/**/*.mp4")):
        vids.append((p, {"label": 0, "generator": "real", "video": "real/" + p.stem, "scenario": p.parent.name}))
    for p in sorted(root.glob("fake/**/*.mp4")):
        vids.append((p, {"label": 1, "generator": p.parent.name, "video": f"{p.parent.name}/{p.stem}",
                         "scenario": p.parent.parent.name}))
    print(f"DF26: {len(vids)} videos", flush=True)
    yield from video_frames(vids, frames)


def faces140k(root: str, per_class: int, seed: int) -> Iterator[tuple[Image.Image, dict]]:
    rng = random.Random(seed)
    for label, folder in ((0, "real"), (1, "fake")):
        files = sorted(Path(root).glob(f"**/test/{folder}/*.jpg"))
        for p in rng.sample(files, min(per_class, len(files))):
            img = to_pil(p.read_bytes())
            if img is not None:
                yield img, {"label": label, "generator": "stylegan" if label else "ffhq", "item": p.name}


# ------------------------------------------------------------------ feature extraction
def load_backbones(names: list[str], device: torch.device) -> dict:
    from transformers import CLIPVisionModel
    models = {}
    for n in names:  # load in fp32 (works on every transformers version), then halve on GPU
        m = CLIPVisionModel.from_pretrained(BACKBONES[n]).eval().to(device)
        models[n] = m.half() if device.type == "cuda" else m
    return models


def extract(name: str, source: Iterator, models: dict, device, out: Path, train_aug: bool, seed: int,
            batch_size: int = 64) -> None:
    path = out / f"{name}.npz"
    if path.exists():
        print(f"{name}: already done", flush=True)
        return
    rng = random.Random(seed)
    feats = defaultdict(list)
    metas: list[dict] = []
    pool = ThreadPoolExecutor(max_workers=4)
    t0 = time.time()

    def prep(img):
        img = shrink(img)
        return clip_preprocess(augment(img, random.Random(rng.random())) if train_aug else img)

    def flush(batch_imgs, batch_meta):
        x = torch.stack(list(pool.map(prep, batch_imgs))).to(device)
        if device.type == "cuda":
            x = x.half()
        for n, m in models.items():
            feats[n].append(clip_layer_features(m, x).numpy().astype(np.float16))  # (B, layers+1, D)
        metas.extend(batch_meta)

    imgs, meta = [], []
    for img, m in source:
        imgs.append(img)
        meta.append(m)
        if len(imgs) == batch_size:
            flush(imgs, meta)
            imgs, meta = [], []
            if len(metas) % (batch_size * 20) == 0:
                print(f"  {name}: {len(metas)} images ({time.time() - t0:.0f}s, RAM {ram_gb():.1f} GB)", flush=True)
    if imgs:
        flush(imgs, meta)
    if not metas:
        print(f"{name}: no data, skipped", flush=True)
        return
    df = pd.DataFrame(metas)
    np.savez(path, **{n: np.concatenate(v) for n, v in feats.items()}, meta=df.to_json(orient="records"))
    print(f"{name}: {len(df)} samples, labels {df['label'].value_counts().to_dict()}, "
          f"{df['generator'].nunique()} generators, {time.time() - t0:.0f}s", flush=True)
    feats.clear()
    metas.clear()
    del df
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backbones", nargs="+", default=["B16", "L14"], choices=list(BACKBONES))
    ap.add_argument("--ff-root", default="", help="FF++ download root with original c23 videos")
    ap.add_argument("--faces140k", default="", help="path of the '140k Real and Fake Faces' Kaggle dataset")
    ap.add_argument("--df26", action="store_true", help="evaluate on DF26 videos (needs accepted terms + HF_TOKEN)")
    ap.add_argument("--openfake-train", type=int, default=10000, help="per class")
    ap.add_argument("--commfor-train", type=int, default=8000, help="per class")
    ap.add_argument("--commfor-val", type=int, default=2000, help="per class")
    ap.add_argument("--openfake-val", type=int, default=1500, help="per class")
    ap.add_argument("--openfake-test", type=int, default=3000, help="per class")
    ap.add_argument("--faces140k-test", type=int, default=2000, help="per class")
    ap.add_argument("--coco-train", type=int, default=6000)
    ap.add_argument("--coco-val", type=int, default=1000)
    ap.add_argument("--msrvtt-train", type=int, default=1500, help="videos")
    ap.add_argument("--msrvtt-val", type=int, default=300, help="videos")
    ap.add_argument("--tip-train", type=int, default=1000, help="videos per training generator")
    ap.add_argument("--tip-val", type=int, default=300, help="videos per validation generator")
    ap.add_argument("--no-video-data", action="store_true", help="skip TIP-I2V / MSR-VTT (reproduces the first version)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_video_data and not args.ff_root:
        print("WARNING: --ff-root not given: no FF++ / DFD real video frames. Training would then see AI video "
              "frames but few real ones and learn 'video = AI'.", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_backbones(args.backbones, device)
    print(f"device={device}, backbones={list(models)}", flush=True)
    (out / "backbones.json").write_text(json.dumps({n: BACKBONES[n] for n in models}))
    s = args.seed
    jobs = [
        ("openfake_train", lambda: openfake("train", args.openfake_train, s), True),
        ("commfor_train", lambda: commfor("train", args.commfor_train, s), True),
        ("commfor_val", lambda: commfor("val", args.commfor_val, s + 1), False),
        ("coco_train", lambda: coco("train", args.coco_train, s), True),
        ("coco_val", lambda: coco("val", args.coco_val, s + 1), False),
        ("openfake_val", lambda: openfake("validation", args.openfake_val, s + 2), False),
        ("openfake_test", lambda: openfake("test", args.openfake_test, s + 3), False),
    ]
    if not args.no_video_data:
        jobs += [("tip_train", lambda: tip_i2v("train", args.tip_train, 4), True),
                 ("tip_val", lambda: tip_i2v("val", args.tip_val, 4), False),
                 ("msrvtt_train", lambda: msrvtt("train", args.msrvtt_train, 4), True),
                 ("msrvtt_val", lambda: msrvtt("val", args.msrvtt_val, 4), False)]
    if args.ff_root:
        jobs += [("ffpp_real_train", lambda: ffpp_real(args.ff_root, {"train"}, 4), True),
                 ("ffpp_real_test", lambda: ffpp_real(args.ff_root, {"test"}, 8), False)]
        if (Path(args.ff_root) / "original_sequences" / "actors").exists():
            jobs += [("dfd_real_train", lambda: dfd_real(args.ff_root, "train", 4), True),
                     ("dfd_real_val", lambda: dfd_real(args.ff_root, "val", 4), False)]
    if args.faces140k:
        jobs.append(("faces140k", lambda: faces140k(args.faces140k, args.faces140k_test, s), False))
    if args.df26:
        jobs.append(("df26", lambda: df26(8, os.environ.get("HF_TOKEN")), False))

    for name, make_source, train_aug in jobs:
        try:
            extract(name, make_source(), models, device, out, train_aug, s)
        except Exception as exc:  # one unavailable source must not lose the others
            print(f"[error] {name}: {type(exc).__name__}: {exc}", flush=True)
    (out / "backbones.json").write_text(json.dumps({n: BACKBONES[n] for n in models}))


if __name__ == "__main__":
    main()
