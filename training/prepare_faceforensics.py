"""Extract face crops from FaceForensics++ videos and write a split-aware manifest.

Expected layout (as produced by the official FF++ download script):

    <ff-root>/original_sequences/youtube/<comp>/videos/000.mp4
    <ff-root>/manipulated_sequences/<Method>/<comp>/videos/000_003.mp4
    <ff-root>/original_sequences/actors/<comp>/videos/*.mp4            (optional, DFD real)
    <ff-root>/manipulated_sequences/DeepFakeDetection/<comp>/videos/*.mp4 (optional, DFD fake)

Leakage control: videos are assigned to train/val/test with the official FF++ pair
splits, so a source identity and every fake made from it always share one split.

Several compression levels can be combined (`--compression c23 c40`); the same video at two levels
stays in one split. FF++ fakes and DFD use every level given; DFD only exists at the levels downloaded.

Output: <out>/<source>/<method>/<compression>/<video_id>/<frame>.jpg plus <out>/manifest.csv
(columns include `compression` and `face_px`, the detected face size in pixels).
Usage:  python -m training.prepare_faceforensics --ff-root /data/ff --out /data/faces --compression c23 c40
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.face_detection import FaceDetector, crop_face  # noqa: E402
from core.frame_extraction import iter_frames, read_video_info, sample_indices  # noqa: E402

SPLITS_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"
TRAIN_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
HELDOUT_METHOD = "FaceShifter"

_detector: FaceDetector | None = None


def load_splits(splits_dir: Path) -> dict[str, list[list[str]]]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ("train", "val", "test"):
        path = splits_dir / f"{name}.json"
        if not path.exists():
            urllib.request.urlretrieve(SPLITS_URL.format(name), path)
        out[name] = json.loads(path.read_text())
    return out


def build_jobs(args) -> list[dict]:
    splits = load_splits(Path(args.splits_dir))
    orig_split = {vid: s for s, pairs in splits.items() for pair in pairs for vid in pair}
    fake_split = {f"{a}_{b}": s for s, pairs in splits.items() for a, b in pairs}
    fake_split.update({f"{b}_{a}": s for s, pairs in splits.items() for a, b in pairs})
    root = Path(args.ff_root)
    jobs: list[dict] = []
    for comp in args.compression:
        jobs += _jobs_for(root, comp, args, orig_split, fake_split)
    return jobs


def _jobs_for(root: Path, comp: str, args, orig_split: dict, fake_split: dict) -> list[dict]:
    jobs: list[dict] = []

    def add(video: Path, label: int, source: str, method: str, split: str, n: int) -> None:
        jobs.append(dict(video=str(video), label=label, source=source, method=method, split=split,
                         video_id=video.stem, n_frames=n, compression=comp))

    orig_dir = root / "original_sequences" / "youtube" / comp / "videos"
    for v in sorted(orig_dir.glob("*.mp4")):
        if v.stem in orig_split:
            add(v, 0, "ffpp", "original", orig_split[v.stem], args.frames_real)
    for method in args.methods:
        for v in sorted((root / "manipulated_sequences" / method / comp / "videos").glob("*.mp4")):
            if v.stem in fake_split:
                add(v, 1, "ffpp", method, fake_split[v.stem], args.frames_fake)
    # Unseen manipulation: only the test-split FaceShifter videos are used, for evaluation.
    for v in sorted((root / "manipulated_sequences" / HELDOUT_METHOD / comp / "videos").glob("*.mp4")):
        if fake_split.get(v.stem) == "test":
            add(v, 1, "ffpp", HELDOUT_METHOD, "test_faceshifter", args.frames_fake)
    # Cross-dataset: Google/Jigsaw DeepFakeDetection, evaluation only, class-balanced subsample.
    rng = random.Random(args.seed)   # same seed per level, so DFD picks the same clips at each level
    dfd_real = sorted((root / "original_sequences" / "actors" / comp / "videos").glob("*.mp4"))
    dfd_fake = sorted((root / "manipulated_sequences" / "DeepFakeDetection" / comp / "videos").glob("*.mp4"))
    if dfd_real and dfd_fake:
        k = min(args.dfd_max_videos, len(dfd_real), len(dfd_fake))
        for v in rng.sample(dfd_real, k):
            add(v, 0, "dfd", "DFD_original", "dfd", args.frames_eval)
        for v in rng.sample(dfd_fake, k):
            add(v, 1, "dfd", "DeepFakeDetection", "dfd", args.frames_eval)
    return jobs


def _init_worker() -> None:
    global _detector
    cv2.setNumThreads(1)
    _detector = FaceDetector()


def process_video(job: dict, out_root: str, max_span: int) -> list[dict]:
    out_dir = Path(out_root) / job["source"] / job["method"] / job["compression"] / job["video_id"]
    rel = out_dir.relative_to(out_root)
    base = {k: job[k] for k in ("label", "source", "method", "split", "video_id", "compression")}
    done = out_dir / ".done.json"
    if done.exists():   # resume support
        return json.loads(done.read_text())

    rows = []
    try:
        info = read_video_info(job["video"])
        indices = sample_indices(info.frame_count, job["n_frames"], max_span)
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, frame in iter_frames(job["video"], indices):
            faces = _detector.detect(frame, max_faces=1)   # the largest face is the (manipulated) subject
            if not faces:
                continue
            crop = crop_face(frame, faces[0])
            name = f"{idx:05d}.jpg"
            cv2.imwrite(str(out_dir / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append(dict(base, path=str(rel / name), frame_index=idx, face_px=max(faces[0].w, faces[0].h)))
        done.write_text(json.dumps(rows))
    except Exception as exc:  # a broken video must not stop a multi-hour job
        print(f"[skip] {job['video']}: {exc}", flush=True)
    return rows


def _run(args_tuple):
    return process_video(*args_tuple)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ff-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compression", nargs="+", default=["c23"], choices=["raw", "c23", "c40"])
    ap.add_argument("--methods", nargs="+", default=TRAIN_METHODS)
    ap.add_argument("--frames-real", type=int, default=32, help="frames per real video (4x fakes to balance classes)")
    ap.add_argument("--frames-fake", type=int, default=8)
    ap.add_argument("--frames-eval", type=int, default=16, help="frames per DFD video")
    ap.add_argument("--max-span", type=int, default=300, help="sample within the first N frames of each video")
    ap.add_argument("--dfd-max-videos", type=int, default=300, help="per class")
    ap.add_argument("--splits-dir", default=str(Path(__file__).resolve().parent / "splits"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    jobs = build_jobs(args)
    if not jobs:
        sys.exit(f"No videos found under {args.ff_root}. Check --ff-root and --compression.")
    print(pd.DataFrame(jobs).groupby(["split", "method", "compression"]).size().rename("videos").to_string(), flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, [(j, args.out, args.max_span) for j in jobs], chunksize=4), 1):
            rows.extend(r)
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} videos, {len(rows)} faces", flush=True)

    df = pd.DataFrame(rows).sort_values(["split", "method", "compression", "video_id", "frame_index"])
    print("\nFace crops per split/class/compression:")
    df["video_key"] = df["source"] + "/" + df["method"] + "/" + df["compression"] + "/" + df["video_id"]
    print(df.groupby(["split", "label", "compression"]).agg(videos=("video_key", "nunique"),
                                                          frames=("path", "size")).to_string())
    print("\nDetected face size (px, longer box side) per source:")
    print(df.groupby("source")["face_px"].describe(percentiles=[0.05, 0.25, 0.5, 0.75]).round(0).to_string())
    df.drop(columns="video_key").to_csv(Path(args.out) / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
