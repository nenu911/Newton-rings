"""Label-preserving augmentation of the real-image samples.

Geometry is applied to the *image* and the ring annotations follow exactly:
90/180/270 rotations and flips are rigid transforms about the image, so a
circular fringe pattern and its ring radii are unchanged; only the center
coordinate has to be mapped.  Intensity-only changes (brightness, contrast,
gamma, mild noise, mild blur) do not touch the geometry at all.

The transform mapping is derived by applying the identical numpy operation to
coordinate ramps, which makes it exact for any op order (including the size
swap of a 90/270 rotation).

Usage::

    python training/augment_samples.py --variants 2 --id-start 200
    python training/augment_samples.py --variants 2 --dry-run
"""

from __future__ import annotations

import argparse
import base64
import copy
import glob
import io
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLES_DIR = os.path.join(ROOT, "样本库")

# Two mild variants per source image: one aspect-rotating, one rigid+noisy.
VARIANT_SPECS = [
    {"name": "rot90-bright", "ops": ["rot90"], "brightness": 1.12, "gamma": 1.12},
    {"name": "rot180-flip-noise", "ops": ["rot180", "fliplr"], "contrast": 0.88,
     "noise": 2.0, "blur": 0.6},
]


def decode(payload):
    raw = payload.split(",", 1)[1] if payload.startswith("data:") else payload
    return np.array(Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB"), dtype=np.uint8)


def encode(img, quality=92, max_side=1280):
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def thumb(img, size=(180, 130)):
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def apply_ops(img, ops, cx, cy):
    """Apply numpy int ops to the image and map the center exactly.

    The transformed coordinate ramps hold, at every new pixel, the *original*
    coordinate of that pixel; the new position of the center is therefore the
    pixel whose ramp pair matches ``(cx, cy)`` most closely (an exact inverse
    for the rigid ops used here, including the size swap of a 90/270 rotation).
    """
    h, w = img.shape[:2]
    X = np.tile(np.arange(w, dtype=np.float32), (h, 1))
    Y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    for op in ops:
        if op == "rot90":
            img, X, Y = np.rot90(img, 1), np.rot90(X, 1), np.rot90(Y, 1)
        elif op == "rot180":
            img, X, Y = np.rot90(img, 2), np.rot90(X, 2), np.rot90(Y, 2)
        elif op == "rot270":
            img, X, Y = np.rot90(img, 3), np.rot90(X, 3), np.rot90(Y, 3)
        elif op == "fliplr":
            img, X, Y = np.fliplr(img), np.fliplr(X), np.fliplr(Y)
        elif op == "flipud":
            img, X, Y = np.flipud(img), np.flipud(X), np.flipud(Y)
        else:
            raise ValueError(op)
    img = np.ascontiguousarray(img)
    dist = (X - float(cx)) ** 2 + (Y - float(cy)) ** 2
    ny, nx = np.unravel_index(int(np.argmin(dist)), dist.shape)
    h, w = img.shape[:2]
    return img, float(np.clip(nx, 0, w - 1)), float(np.clip(ny, 0, h - 1))


def apply_intensity(img, spec, rng):
    out = img.astype(np.float32)
    if "brightness" in spec:
        out *= spec["brightness"]
    if "contrast" in spec:
        out = (out - 128.0) * spec["contrast"] + 128.0
    if "gamma" in spec:
        norm = np.clip(out, 0, 255) / 255.0
        out = (norm ** spec["gamma"]) * 255.0
    if "blur" in spec and spec["blur"] > 0:
        k = int(round(spec["blur"] * 2 + 1)) | 1
        out = cv2.GaussianBlur(out, (k, k), spec["blur"] * 0.6)
    if "noise" in spec and spec["noise"] > 0:
        out += rng.normal(0.0, spec["noise"], out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_real_samples():
    out = []
    for f in sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.json")),
                    key=lambda x: int(os.path.basename(x)[:-5])):
        d = json.load(open(f, encoding="utf-8"))
        md = d.get("metadata") or {}
        ann = d.get("annotations") or {}
        if md.get("source") != "upload":
            continue
        if len(ann.get("rings") or []) < 3:
            continue
        out.append(d)
    return out


def build_variant(src, spec, new_id, rng):
    img = decode(src["imageData"])
    ann = src["annotations"]
    c = ann.get("center") or {"x": img.shape[1] / 2.0, "y": img.shape[0] / 2.0}
    ops = list(spec["ops"])
    t_img, ncx, ncy = apply_ops(img, ops, c["x"], c["y"])
    if any(k in spec for k in ("brightness", "contrast", "gamma", "noise", "blur")):
        t_img = apply_intensity(t_img, spec, rng)
    height, width = t_img.shape[:2]
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    rings = [{"radius": float(r["radius"])} for r in ann["rings"]]
    return {
        "id": new_id,
        "width": int(width),
        "height": int(height),
        "imageData": encode(t_img),
        "thumbnail": thumb(t_img),
        "hasAnnotation": True,
        "tags": ["augmented"],
        "annotations": {
            "center": {"x": round(ncx, 3), "y": round(ncy, 3)},
            "rings": rings,
            "quality": ann.get("quality"),
            "notes": f"augmented from #{src['id']} ({spec['name']})",
            "calibrated": ann.get("calibrated", True),
            "pixelScale": ann.get("pixelScale", 0.01),
        },
        "metadata": {
            "createdAt": now, "updatedAt": now, "source": "augmented",
            "generator": "training/augment_samples.py",
            "parentId": src["id"], "transform": spec["name"], "ops": ops,
            "autoCenter": {"x": round(ncx, 3), "y": round(ncy, 3)},
            "autoCenterMethod": "geometric-copy", "autoRings": rings,
            "autoQualityScore": (src.get("metadata") or {}).get("autoQualityScore", 100),
            "qualityOriginal": ann.get("quality"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=int, default=2)
    ap.add_argument("--id-start", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    srcs = load_real_samples()
    existing = {int(os.path.basename(f)[:-5]) for f in glob.glob(os.path.join(SAMPLES_DIR, "*.json"))
                if os.path.basename(f)[:-5].isdigit()}
    print(f"source real samples with >=3 rings: {len(srcs)}; existing ids: {len(existing)}")

    next_id = args.id_start
    while next_id in existing:
        next_id += 1
    written = []
    for si, src in enumerate(srcs):
        for vi in range(min(args.variants, len(VARIANT_SPECS))):
            spec = VARIANT_SPECS[vi]
            rng = np.random.default_rng(1000 * int(src["id"]) + vi)
            sample = build_variant(src, spec, next_id, rng)
            written.append((next_id, src["id"], spec["name"], sample["width"], sample["height"],
                            len(sample["annotations"]["rings"])))
            if not args.dry_run:
                path = os.path.join(SAMPLES_DIR, f"{next_id}.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(sample, f, ensure_ascii=False, indent=2)
            next_id += 1
            while next_id in existing:
                next_id += 1
    print(f"{'dry-run: ' if args.dry_run else ''}wrote {len(written)} variants "
          f"(ids {written[0][0]}..{written[-1][0]})" if written else "nothing written")
    for w in written[:6]:
        print(f"   id={w[0]} <- #{w[1]} {w[2]} {w[3]}x{w[4]} rings={w[5]}")
    if not args.dry_run:
        tot = sum(os.path.getsize(os.path.join(SAMPLES_DIR, f"{w[0]}.json")) for w in written)
        print(f"   added bytes: {tot/1e6:.1f} MB")


if __name__ == "__main__":
    main()
