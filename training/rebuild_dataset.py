"""Rebuild ``dataset_for_retrain.json`` from the current sample library.

The file keeps its original shape (``{"samples": [...]}``) so that
``training/retrain_holdout.py`` and ``training/train_ring_model.py`` keep
working unchanged.  Only samples that carry both an image and ring
annotations are included; a summary block is added for the record.

Usage::

    python training/rebuild_dataset.py            # write the file
    python training/rebuild_dataset.py --dry-run
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES_DIR = os.path.join(ROOT, "样本库")
OUT = os.path.join(ROOT, "dataset_for_retrain.json")
REQUIRED = ["id", "width", "height", "imageData", "thumbnail", "hasAnnotation",
            "tags", "annotations", "metadata"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    samples, skipped, sources = [], [], Counter()
    for f in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.json")),
                    key=lambda x: int(os.path.basename(x)[:-5]) if os.path.basename(x)[:-5].isdigit() else 10 ** 9):
        stem = os.path.basename(f)[:-5]
        if not stem.isdigit():
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            skipped.append((stem, f"unreadable: {e}"))
            continue
        ann = d.get("annotations") or {}
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            skipped.append((stem, f"missing keys: {missing}"))
            continue
        if not d.get("imageData") or len(ann.get("rings") or []) < 3:
            why = "labels invalidated (see metadata.labelsInvalidReason)" if \
                (d.get("metadata") or {}).get("labelsInvalid") else "no image or <3 annotated rings"
            skipped.append((stem, why))
            continue
        samples.append(d)
        sources[str((d.get("metadata") or {}).get("source", "unknown"))] += 1

    payload = {
        "samples": samples,
        "meta": {
            "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "generator": "training/rebuild_dataset.py",
            "count": len(samples),
            "bySource": dict(sources),
            "skipped": len(skipped),
            "note": ("2026-09-14 起样本库已清除公式环标注：app.js 的启动重写（migrateSamplesToTargetR）"
                     "已移除，57 条公式值样本退到 metadata.legacyFormulaRings 并标 labelsInvalid=true，"
                     "所以本快照只含自带精确物理 GT 的合成样本（synthetic-realscale）。"
                     "历史背景见 training/FINDINGS_v7_labels.md。"),
        },
    }
    size_mb = sum(len(json.dumps(s, ensure_ascii=False)) for s in samples) / 1e6
    print(f"samples: {len(samples)}  by source: {dict(sources)}  skipped: {len(skipped)}")
    for stem, why in skipped[:10]:
        print(f"   skipped #{stem}: {why}")
    print(f"{'dry-run, not writing' if args.dry_run else 'writing'} {OUT} (~{size_mb:.1f} MB)")
    if not args.dry_run:
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
        print(f"wrote {os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
