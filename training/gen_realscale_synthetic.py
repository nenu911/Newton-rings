"""Real-scale synthetic Newton's-ring images with exact ground truth.

Why
---
The sample library's ``annotations.rings`` are rewritten on every app start by
``migrateSamplesToTargetR()`` (``app.js``) with formula values, so they cannot
be used to measure detector quality.  Synthetic images rendered from the
Newton's-rings law

    r_m^2 = m * lambda * R / scale^2        (m = 1, 2, 3, ...)

carry *exact* ground truth and therefore give an honest quality metric for the
v7 pipeline (and a like-for-like comparison with the v6 MLP).

The rendering follows the real capture: 720x520, sodium light
(lambda = 589.3 nm), pixel scale 0.01 mm/px, a dark central contact spot,
fringes whose visibility decays with radius, illumination vignetting, lens
blur and sensor noise.  ``quality`` is derived from the blur/noise mix.

Usage::

    # validation set for the pipeline evaluation (PNG + labels.json)
    python training/gen_realscale_synthetic.py --out scratch/synth_eval --n 60 --seed 1

    # sample-library set: writes full sample JSONs (+ images/) ready for 样本库/
    python training/gen_realscale_synthetic.py --out 样本库 --n 50 --format sample --id-start 100
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os

import cv2
import numpy as np
from PIL import Image

W, H = 720, 520
LAMBDA_MM = 589.3e-6
SCALE_MM = 0.01          # mm per pixel (matches the app's declared calibration)
R_MIN_M, R_MAX_M = 0.5, 2.5


def ring_radii(R_m: float) -> list[float]:
    """Dark-ring radii in px for ``r_m^2 = m*lambda*R/scale^2``."""
    u_period = R_m * 1000.0 * LAMBDA_MM / SCALE_MM ** 2     # px^2 per order
    out = []
    m = 1
    while True:
        r = math.sqrt(m * u_period)
        if r > min(W, H) * 0.62:
            break
        out.append(round(r, 3))
        m += 1
    return out


def render(R_m, rng, cx=None, cy=None, visibility=0.55, noise=6.0, blur=1.0,
           vignette=0.35, base=210.0):
    """Render one synthetic fringe field; returns (uint8 image, center, radii)."""
    if cx is None:
        cx = W / 2 + rng.uniform(-10, 10)
    if cy is None:
        cy = H / 2 + rng.uniform(-10, 10)
    u_period = R_m * 1000.0 * LAMBDA_MM / SCALE_MM ** 2

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy)
    u = rr ** 2

    # dark rings at u = m*u_period, bright fringes halfway between
    phase = 2.0 * np.pi * u / u_period
    fringe = 0.5 * (1.0 - np.cos(phase))

    # visibility decays with radius (finite coherence / defocus)
    decay = np.exp(-(rr / (0.55 * min(W, H))) ** 2)
    vis = visibility * decay
    img = base * (1.0 - vis * (1.0 - fringe))

    # central contact spot (dark, ~1.5 first-order radii)
    r1 = math.sqrt(u_period)
    spot = np.clip(rr / (0.55 * r1), 0, 1)
    img *= 0.35 + 0.65 * spot

    # illumination vignetting / gradient
    gy, gx = rng.uniform(-1, 1, 2)
    grad = 1.0 + 0.10 * (gx * (xx / W - 0.5) + gy * (yy / H - 0.5))
    vig = 1.0 - vignette * (rr / (0.75 * math.hypot(W, H))) ** 2
    img = img * grad * vig

    if blur > 0:
        k = int(max(1, round(blur))) * 2 + 1
        img = cv2.GaussianBlur(img.astype(np.float32), (k, k), blur * 0.6)
    img = img + rng.normal(0.0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), (float(cx), float(cy)), ring_radii(R_m)


def pick_quality(rng, blur, noise):
    if blur <= 0.8 and noise <= 3.0:
        return "clean"
    if noise >= 9.0:
        return "noisy"
    if blur >= 2.0:
        return "blurry"
    return "clean" if rng.random() < 0.5 else "blurry"


def make_dataset(n, seed, out_dir, fmt, id_start):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    labels = []
    for i in range(n):
        R_m = float(rng.uniform(R_MIN_M, R_MAX_M))
        blur = float(rng.choice([0.6, 0.8, 1.2, 1.8, 2.4], p=[0.25, 0.25, 0.25, 0.15, 0.10]))
        noise = float(rng.choice([2.0, 4.0, 6.0, 10.0], p=[0.30, 0.30, 0.25, 0.15]))
        vis = float(rng.uniform(0.40, 0.70))
        vig = float(rng.uniform(0.20, 0.45))
        img, (cx, cy), radii = render(R_m, rng, visibility=vis, noise=noise, blur=blur, vignette=vig)
        quality = pick_quality(rng, blur, noise)
        rec = {
            "id": id_start + i, "R_m": round(R_m, 4), "blur": blur, "noise": noise,
            "visibility": round(vis, 3), "vignette": round(vig, 3),
            "center": {"x": round(cx, 3), "y": round(cy, 3)},
            "quality": quality, "rings": [{"radius": r} for r in radii],
            "u_period_px2": round(R_m * 1000.0 * LAMBDA_MM / SCALE_MM ** 2, 1),
        }
        labels.append(rec)
        if fmt == "sample":
            os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
            Image.fromarray(img).convert("RGB").save(
                os.path.join(out_dir, "images", f"{rec['id']}.jpg"), quality=92)
            pil = Image.fromarray(img).convert("RGB")
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=92)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            thumb = Image.fromarray(img).convert("RGB").resize((180, 130))
            tbuf = io.BytesIO()
            thumb.save(tbuf, format="JPEG", quality=80)
            sample = {
                "id": rec["id"],
                "width": W, "height": H,
                "imageData": "data:image/jpeg;base64," + b64,
                "thumbnail": "data:image/jpeg;base64," + base64.b64encode(tbuf.getvalue()).decode("ascii"),
                "hasAnnotation": True,
                "tags": ["synthetic-realscale"],
                "annotations": {
                    "center": rec["center"], "rings": rec["rings"], "quality": quality,
                    "notes": f"synthetic R={rec['R_m']} m", "calibrated": True, "pixelScale": SCALE_MM,
                },
                "metadata": {
                    "createdAt": "2026-09-14T00:00:00", "updatedAt": "2026-09-14T00:00:00",
                    "source": "synthetic-realscale", "generator": "gen_realscale_synthetic.py",
                    "autoCenter": rec["center"], "autoCenterMethod": "ground-truth",
                    "autoRings": rec["rings"], "autoQualityScore": 100,
                    "render": {"R_m": rec["R_m"], "blur": blur, "noise": noise,
                               "visibility": vis, "vignette": vig},
                },
            }
            with open(os.path.join(out_dir, f"{rec['id']}.json"), "w", encoding="utf-8") as f:
                json.dump(sample, f, ensure_ascii=False)
        else:
            Image.fromarray(img).save(os.path.join(out_dir, f"synth_{rec['id']:04d}.png"))
    with open(os.path.join(out_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=1)
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--format", choices=["png", "sample"], default="png")
    ap.add_argument("--id-start", type=int, default=100)
    args = ap.parse_args()
    labels = make_dataset(args.n, args.seed, args.out, args.format, args.id_start)
    r1s = [l["rings"][0]["radius"] for l in labels]
    ns = [len(l["rings"]) for l in labels]
    from collections import Counter
    print(f"wrote {len(labels)} images to {args.out} (format={args.format})")
    print(f"  R range {(min(l['R_m'] for l in labels))}–{max(l['R_m'] for l in labels)} m")
    print(f"  first dark ring {min(r1s):.1f}–{max(r1s):.1f} px, "
          f"outer dark ring {min(l['rings'][-1]['radius'] for l in labels):.1f}–"
          f"{max(l['rings'][-1]['radius'] for l in labels):.1f} px")
    print(f"  rings per image {min(ns)}–{max(ns)}, quality mix {dict(Counter(l['quality'] for l in labels))}")


if __name__ == "__main__":
    main()
