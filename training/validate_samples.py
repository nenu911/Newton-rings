"""Validate the sample library and record its statistics.

Checks every ``样本库/*.json`` against the schema the app and the training
scripts expect, decodes the embedded images, and writes a statistics report to
``training/sample_library_stats.md``.

Usage::

    python training/validate_samples.py            # validate + write report
    python training/validate_samples.py --no-report
"""

from __future__ import annotations

import argparse
import base64
import glob
import io
import json
import os
import sys
import time
from collections import Counter

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES_DIR = os.path.join(ROOT, "样本库")
REPORT = os.path.join(HERE, "sample_library_stats.md")

TOP_KEYS = ["id", "width", "height", "imageData", "annotations", "metadata"]
QUALITIES = {"clean", "blurry", "noisy", "bad", None, ""}


def check(pid, d):
    errs = []
    for k in TOP_KEYS:
        if k not in d:
            errs.append(f"missing key {k}")
    if errs:
        return errs
    try:
        raw = d["imageData"].split(",", 1)[1] if d["imageData"].startswith("data:") else d["imageData"]
        img = Image.open(io.BytesIO(base64.b64decode(raw)))
        w, h = img.size
    except Exception as e:
        return [f"imageData undecodable: {e}"]
    if int(d.get("width", -1)) != w or int(d.get("height", -1)) != h:
        errs.append(f"width/height {d.get('width')}x{d.get('height')} != image {w}x{h}")
    ann = d.get("annotations") or {}
    rings = ann.get("rings") or []
    rr = [float(r["radius"]) for r in rings if isinstance(r, dict) and "radius" in r]
    if len(rr) != len(rings):
        errs.append("ring entry without a radius field")
    if any(not np.isfinite(x) or x <= 0 for x in rr):
        errs.append("non-positive/non-finite ring radius")
    if rr != sorted(rr):
        errs.append("ring radii not ascending")
    c = ann.get("center")
    if c is not None:
        if not (isinstance(c, dict) and "x" in c and "y" in c):
            errs.append("center without x/y")
        elif not (0 <= float(c["x"]) < w and 0 <= float(c["y"]) < h):
            errs.append(f"center {c} outside the image")
    if ann.get("quality") not in QUALITIES:
        errs.append(f"unexpected quality {ann.get('quality')!r}")
    md = d.get("metadata") or {}
    if not md.get("source"):
        errs.append("metadata.source missing")
    try:
        t = d.get("thumbnail")
        if t:
            base64.b64decode(t.split(",", 1)[1] if t.startswith("data:") else t)
    except Exception as e:
        errs.append(f"thumbnail undecodable: {e}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(SAMPLES_DIR, "*.json"))
             if os.path.basename(f)[:-5].isdigit()]
    files.sort(key=lambda f: int(os.path.basename(f)[:-5]))
    rows, bad = [], []
    for f in files:
        pid = os.path.basename(f)[:-5]
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:
            bad.append((pid, [f"unreadable: {e}"]))
            continue
        errs = check(pid, d)
        ann = d.get("annotations") or {}
        md = d.get("metadata") or {}
        rows.append({
            "id": int(pid),
            "source": md.get("source", "?"),
            "quality": ann.get("quality"),
            "n_rings": len(ann.get("rings") or []),
            "w": d.get("width"), "h": d.get("height"),
            "bytes": os.path.getsize(f),
        })
        if errs:
            bad.append((pid, errs))

    by_source = Counter(r["source"] for r in rows)
    by_quality = Counter(str(r["quality"]) for r in rows)
    by_size = Counter(f"{r['w']}x{r['h']}" for r in rows)
    rings_with = [r for r in rows if r["n_rings"] >= 3]
    total_mb = sum(r["bytes"] for r in rows) / 1e6

    lines = ["# 样本库统计与校验", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}  ",
             f"目录：`样本库/`（服务端 `GET /api/samples` 读取同一目录）", "",
             "## 1. 总量", "",
             f"- 样本 JSON：**{len(rows)}** 个（{total_mb:.1f} MB）",
             f"- 含 ≥3 条标注环（可用于训练/评估）：**{len(rings_with)}** 个",
             f"- schema 校验失败：**{len(bad)}** 个", "",
             "## 2. 按来源", "", "| source | count |", "|---|---|"]
    for k, v in by_source.most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 3. 按质量标签", "", "| quality | count |", "|---|---|"]
    for k, v in by_quality.most_common():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 4. 按尺寸", "", "| size | count |", "|---|---|"]
    for k, v in by_size.most_common():
        lines.append(f"| {k} | {v} |")
    ns = [r["n_rings"] for r in rows if r["n_rings"] > 0]
    lines += ["", "## 5. 标注环数分布", "",
              f"- 有标注样本 {len(ns)} 个：环数 min {min(ns) if ns else 0} / "
              f"median {int(np.median(ns)) if ns else 0} / max {max(ns) if ns else 0}",
              f"- 无标注样本：{sum(1 for r in rows if r['n_rings'] == 0)} 个", "",
              "## 6. 校验明细", ""]
    if bad:
        lines += ["| id | 问题 |", "|---|---|"]
        for pid, errs in bad:
            lines.append(f"| {pid} | {'; '.join(errs)} |")
    else:
        lines.append("全部样本通过 schema / 图像 / 几何 / 质量标签校验。")
    lines += ["", "## 7. 口径提醒", "",
              "- `upload` 样本的 `annotations.rings` 由 `app.js` 的 "
              "`migrateSamplesToTargetR()` 在每次启动时按公式重写（见 "
              "`training/FINDINGS_v7_labels.md`），不能作为测量真值。",
              "- `augmented` 样本的几何由 `training/augment_samples.py` 与图像同步映射"
              "（`scratch/test_apply_ops.py` 覆盖全部旋转/翻折组合），环半径不变。",
              "- `synthetic-realscale` 样本由 `training/gen_realscale_synthetic.py` 按 "
              "`r_m^2 = m*lambda*R/scale^2` 生成，环半径为精确真值。", ""]
    text = "\n".join(lines)

    print(text.split("## 2.")[0])
    print("by source:", dict(by_source))
    print("by quality:", dict(by_quality))
    print("by size:", dict(by_size))
    print(f"validation failures: {len(bad)}")
    for pid, errs in bad[:10]:
        print(f"   #{pid}: {'; '.join(errs)}")
    if not args.no_report:
        with open(REPORT, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"report -> {REPORT}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
