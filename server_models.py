"""
Newton's Ring ML Models — shared inference engine for backend server.
Loads all Phase 2-4 models and provides inference functions.
"""

import json, math, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import io, base64

# PyInstaller compatibility: detect if running as frozen executable
def _get_base_dir():
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent

MODEL_DIR = _get_base_dir() / "models"

# ── Load all models ──────────────────────────────────────────────────────
_quality_model = None
_center_model = None
_ring_model = None

def _load_json(name):
    with open(MODEL_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)

def load_all_models():
    global _quality_model, _center_model, _ring_model
    _quality_model = _load_json("quality_model.json")
    _center_model = _load_json("center_model.json")
    _ring_model = _load_json("ring_model.json")
    return {
        "quality": _quality_model["model"]["class_names"],
        "center": f"{_center_model['model']['_arch']['input_size']} inputs",
        "ring": f"window={_ring_model['model']['_arch']['window']}"
    }


# ── Image preprocessing ──────────────────────────────────────────────────
def decode_image(data, target_size=None):
    """Decode base64 or raw bytes to image array. Returns (Image, np_array)."""
    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    img = Image.open(io.BytesIO(data)).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    if target_size:
        img = img.resize(target_size, Image.LANCZOS)
    return img, arr


def downsample_32(arr):
    """Downsample to 32x32 grayscale [0,1]."""
    h, w = arr.shape
    out = np.zeros((32, 32), dtype=np.float32)
    for y in range(32):
        sy, ey = int(y * h / 32), int((y + 1) * h / 32)
        for x in range(32):
            sx, ex = int(x * w / 32), int((x + 1) * w / 32)
            patch = arr[sy:ey, sx:ex]
            out[y, x] = patch.mean() if patch.size > 0 else 0
    return out


# ── Quality model inference (Phase 2) ────────────────────────────────────
def quality_features(arr):
    """Extract 6 features matching frontend assessImageQuality."""
    h, w = arr.shape
    gray = arr * 255.0

    # 1. Laplacian sharpness
    lap = np.zeros_like(gray)
    for y in range(1, h-1):
        for x in range(1, w-1):
            lap[y, x] = (gray[y-1,x] + gray[y,x-1] + gray[y,x+1] + gray[y+1,x] - 4*gray[y,x])
    lap_var = np.var(lap[2::3, 2::3])
    sharpness = min(100, max(0, lap_var * 1.6))

    # 2. Michelson contrast
    sr = int(min(w, h) * 0.35)
    cx, cy = w // 2, h // 2
    center = gray[max(0,cy-sr):min(h,cy+sr), max(0,cx-sr):min(w,cx+sr)]
    cmin, cmax = center.min(), center.max()
    contrast = min(100, (cmax - cmin) / (cmax + cmin + 1) * 200)

    # 3. Edge density
    edge = 0; total = 0
    for y in range(4, h-4, 5):
        for x in range(4, w-4, 5):
            gx = gray[y, x+4] - gray[y, x]
            gy = gray[y+4, x] - gray[y, x]
            if abs(gx) > 15 or abs(gy) > 15: edge += 1
            total += 1
    edge_density = min(100, (edge / max(1, total)) * 400)

    # 4. Ring detectability (simplified)
    max_r = min(cx, cy, w-cx, h-cy)
    profile = []
    for r in range(1, max_r):
        pts = []
        for a in range(0, 360, 2):
            rad = math.radians(a)
            px, py = int(round(cx+r*math.cos(rad))), int(round(cy+r*math.sin(rad)))
            if 0 <= px < w and 0 <= py < h:
                pts.append(gray[py, px])
        profile.append(np.mean(pts) if pts else 255)
    smooth = np.convolve(profile, np.ones(7)/7, mode='same')
    rings = []
    for i in range(12, len(smooth)-12):
        if smooth[i] < smooth[i-5] and smooth[i] < smooth[i+5] and smooth[i] < 155:
            if not rings or i - rings[-1] > 14: rings.append(i)
    ring_score = min(100, len(rings) * 10)

    # 5. Radial symmetry
    sym = 50
    if len(rings) >= 3:
        estimates = []
        for angle in [0, 45, 90, 135]:
            rad = math.radians(angle)
            ap = []
            for r in range(max_r):
                px, py = int(round(cx+r*math.cos(rad))), int(round(cy+r*math.sin(rad)))
                if 0 <= px < w and 0 <= py < h: ap.append(gray[py, px])
            asm = np.convolve(ap, np.ones(7)/7, mode='same')
            cnt = 0
            for i in range(12, len(asm)-12):
                if (asm[i] < asm[i-5] and asm[i] < asm[i+5]
                        and asm[i] < 155 and (not cnt or i - cnt > 14)):
                    cnt += 1
            estimates.append(cnt)
        sym = max(0, 100 - np.std(estimates) * 20)

    # 6. Brightness
    brightness = gray.mean() / 255.0 * 100

    return np.array([sharpness, contrast, edge_density, ring_score, sym, brightness], dtype=np.float32)


def predict_quality(arr):
    """Returns quality class + probabilities."""
    m = _quality_model
    feats = quality_features(arr)

    # Heuristic: many rings + near-perfect symmetry + high contrast → simulation/ideal
    # Simulation rings use cosine waveforms (smooth, not sharp edges), so sharpness
    # varies widely. ring_score + symmetry + contrast together are the reliable signal.
    # These features are far outside the real-image training distribution and cause
    # the model to misclassify perfect simulation images as "bad" or "blurry".
    sharpness, contrast, edge_density, ring_score, symmetry, brightness = feats
    if ring_score > 25 and symmetry > 85 and contrast > 90:
        return {
            "class": "clean",
            "confidence": 0.99,
            "probabilities": {"clean": 0.99, "blurry": 0.0, "noisy": 0.005, "bad": 0.005},
            "usable": True,
            "features": {name: float(v) for name, v in zip(m["feature_names"], feats)}
        }

    norm = (feats - np.array(m["normalization"]["mean"])) / np.array(m["normalization"]["std"])

    W1 = np.array(m["model"]["W1"]); b1 = np.array(m["model"]["b1"])
    W2 = np.array(m["model"]["W2"]); b2 = np.array(m["model"]["b2"])

    a1 = np.maximum(0, norm @ W1 + b1[0])
    logits = a1 @ W2 + b2[0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()

    best = int(np.argmax(probs))
    return {
        "class": m["model"]["class_names"][best],
        "confidence": float(probs[best]),
        "probabilities": {c: float(p) for c, p in zip(m["model"]["class_names"], probs)},
        "usable": m["model"]["class_names"][best] == "clean",
        "features": {name: float(v) for name, v in zip(m["feature_names"], feats)}
    }


# ── Center model inference (Phase 3) ─────────────────────────────────────
def predict_center(arr):
    """Returns center coordinates in original image coordinates."""
    m = _center_model["model"]
    img32 = downsample_32(arr)
    pixels = img32.flatten()

    # MLP forward
    a1 = np.maximum(0, pixels @ np.array(m["W1"]) + np.array(m["b1"]))
    a2 = np.maximum(0, a1 @ np.array(m["W2"]) + np.array(m["b2"]))
    z3 = a2 @ np.array(m["W3"]) + np.array(m["b3"])
    out = 1.0 / (1.0 + np.exp(-z3))

    h, w = arr.shape
    return {
        "cx_pixel": float(out[0]) * w,
        "cy_pixel": float(out[1]) * h,
        "cx_norm": float(out[0]),
        "cy_norm": float(out[1])
    }


# ── Center refinement (iterative search via angular consistency) ─────────
def refine_center(arr, cx0, cy0, search_range=20, coarse_step=4):
    """Refine center by maximizing consistency of radial profiles across angles.

    When the center is wrong, each angular direction sees the ring pattern
    at a shifted radius. The best center minimizes variance across angles.
    Works on noisy images because it averages over the full circumference.
    """
    gray = (arr * 255).astype(np.float32)
    h, w = gray.shape
    best_score, best_pt = -1.0, (cx0, cy0)

    # Coarse grid search
    for dy in range(-search_range, search_range + 1, coarse_step):
        for dx in range(-search_range, search_range + 1, coarse_step):
            cx, cy = cx0 + dx, cy0 + dy
            mr = int(min(cx, w - cx, cy, h - cy))
            if mr < 30: continue
            polar = cv2.warpPolar(gray, (mr, 24), (cx, cy), mr,
                                   cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
            profiles = polar / 255.0  # (24 angles, mr radii)
            score = 1.0 - float(np.std(profiles, axis=0).mean())
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

    # Fine refinement around best (±2 px at 1 px step)
    fx, fy = best_pt
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cx, cy = fx + dx, fy + dy
            mr = int(min(cx, w - cx, cy, h - cy))
            if mr < 30: continue
            polar = cv2.warpPolar(gray, (mr, 24), (cx, cy), mr,
                                   cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
            profiles = polar / 255.0
            score = 1.0 - float(np.std(profiles, axis=0).mean())
            if score > best_score:
                best_score = score
                best_pt = (cx, cy)

    return float(best_pt[0]), float(best_pt[1])


# ── Ring model inference (Phase 4) ───────────────────────────────────────
def predict_rings(arr, cx, cy):
    """Returns ring probabilities along radial profile."""
    h, w = arr.shape
    gray = arr * 255.0

    # Radial profile via warpPolar — full-resolution, 360-angle average (~70x faster)
    max_r = int(min(cx, cy, w-cx, h-cy))
    polar = cv2.warpPolar(gray.astype(np.float32), (max_r, 360), (cx, cy), max_r,
                           cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
    profile = np.mean(polar, axis=0) / 255.0  # axis=0: mean across angles → radial profile

    # Ring MLP on each position
    mring = _ring_model["model"]
    WINDOW = mring["_arch"]["window"]
    padded = np.pad(profile, (WINDOW, WINDOW), mode='edge')

    probs = np.zeros(len(profile), dtype=np.float32)
    W1r = np.array(mring["W1"]); b1r = np.array(mring["b1"])
    W2r = np.array(mring["W2"]); b2r = np.array(mring["b2"])
    W3r = np.array(mring["W3"]); b3r = np.array(mring["b3"])

    for r in range(len(profile)):
        wnd = padded[r:r + 2*WINDOW + 1]
        a1 = np.maximum(0, wnd @ W1r + b1r)
        a2 = np.maximum(0, a1 @ W2r + b2r)
        z3 = a2 @ W3r + b3r
        probs[r] = float(1.0 / (1.0 + np.exp(-z3[0])))

    # Extract ring positions
    rings = []
    last = -100
    for r in range(8, len(probs)-8):
        if probs[r] > 0.25 and r - last > 10:
            rings.append({"radius_px": r, "confidence": round(float(probs[r]), 4)})
            last = r

    return {
        "profile_length": len(profile),
        "ring_probabilities": [round(float(p), 4) for p in probs],
        "rings": rings,
        "count": len(rings)
    }


# ── Full analysis ────────────────────────────────────────────────────────
def full_analysis(arr):
    """Run all 3 models on the image. Returns comprehensive results."""
    # Quality
    quality = predict_quality(arr)

    # Center: coarse MLP for reference, centroid as start for refinement
    center = predict_center(arr)
    h, w = arr.shape
    # Fast centroid (weighted center of mass, robust on all aspect ratios)
    weights_v = 1.0 - arr.mean(axis=1)
    weights_h = 1.0 - arr.mean(axis=0)
    cy_cent = float(np.average(np.arange(h), weights=weights_v)) if weights_v.sum() > 0 else h / 2
    cx_cent = float(np.average(np.arange(w), weights=weights_h)) if weights_h.sum() > 0 else w / 2
    # Refine from centroid (more reliable start than MLP on non-square images)
    cx_ref, cy_ref = refine_center(arr, cx_cent, cy_cent, search_range=25)
    center["cx_pixel_refined"] = cx_ref
    center["cy_pixel_refined"] = cy_ref
    center["cx_centroid"] = cx_cent
    center["cy_centroid"] = cy_cent

    # Rings (using refined center)
    rings = predict_rings(arr, cx_ref, cy_ref)

    return {
        "quality": quality,
        "center": center,
        "rings": rings
    }
