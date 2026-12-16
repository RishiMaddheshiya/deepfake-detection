"""Side-by-side comparison of two face-swap evaluations on the same data (old vs. new model).

Usage:
    python -m training.compare_eval --old eval_old/metrics.json --new evaluation/metrics.json --out evaluation/COMPARISON.md
Each model is scored with its own threshold (the old one keeps its deployed threshold).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(m: dict, key: str) -> str:
    v = m.get(key)
    return "n/a" if v is None else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old-name", default="current app model")
    ap.add_argument("--new-name", default="retrained (small faces + c40)")
    args = ap.parse_args()

    old, new = json.loads(Path(args.old).read_text()), json.loads(Path(args.new).read_text())
    lines = [
        "# Face-swap model: before / after", "",
        f"- **Old** ({args.old_name}): threshold {old['model']['threshold']:.3f}, augment "
        f"`{old['model'].get('augment', 'v1')}`, trained on {'/'.join(old['model'].get('train_compression', ['c23']))}",
        f"- **New** ({args.new_name}): threshold {new['model']['threshold']:.3f}, augment "
        f"`{new['model'].get('augment', 'v1')}`, trained on {'/'.join(new['model'].get('train_compression', ['c23']))}",
        "", "Video level. FPR = share of real videos called fake; recall = share of fake videos caught.", "",
        "| Evaluation set | AUC old | AUC new | FPR old | FPR new | Recall old | Recall new | Bal. acc old | Bal. acc new |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, ev in new["evaluations"].items():
        if key not in old["evaluations"]:
            continue
        o, n = old["evaluations"][key]["video"], ev["video"]
        lines.append(f"| {ev['description']} | {fmt(o, 'roc_auc')} | {fmt(n, 'roc_auc')} | "
                     f"{fmt(o, 'false_positive_rate')} | {fmt(n, 'false_positive_rate')} | {fmt(o, 'recall')} | "
                     f"{fmt(n, 'recall')} | {fmt(o, 'balanced_accuracy')} | {fmt(n, 'balanced_accuracy')} |")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
