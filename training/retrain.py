"""
Phase 6: Model Retraining Pipeline
===================================
Loads real-world corrected data (exported from the frontend sample library),
merges with synthetic data, retrains all models, and exports updated weights.

Usage:
  python training/retrain.py path/to/dataset.json

Production recipe (v6, verified 2026-08-19):
  quality : 160 synthetic (40/class) + real x10 oversample, SmallNet(6->20->4),
            epochs=400 lr=0.03 seed=42  (same as `_retrain_v5_quality.py`)
  center  : 400 synthetic + real x10 oversample, downsample_32 (server-identical),
            CenterMLP(1024->64->24->2), epochs=100 lr=0.04 batch=64 seed=42
  ring    : 400 synthetic images + real radial windows (GT center) x5 oversample,
            RingClassifier(31->32->16->1), epochs=60 lr=0.03 batch=256 seed=42
  (same as `_retrain_v6_center_ring.py` in D:\虚拟c盘\实验竞赛 - 副本\\)
"""

import json, sys, math, random, time
from pathlib import Path
import numpy as np

# Add project root to path so `server_models` (downsample_32) is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
# Add training dir to path for shared modules
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuse Phase 2-4 training functions
from train_quality_model import (
    compute_features as quality_features,
    SmallNet as QualityNet,
    FEATURE_NAMES as Q_FEATURES
)
from train_center_model import (
    CenterMLP, generate_center_dataset
)
from train_ring_model import (
    compute_radial_profile, simulate_with_rings as simulate_rings,
    WINDOW
)


def load_real_dataset(json_path):
    """Load exported real dataset. Returns {images: [...], annotations: [...]}."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    images = []
    quality_labels = []
    center_labels = []
    ring_labels = []
    stats = {"total": 0, "with_center": 0, "with_quality": 0, "with_rings": 0}

    for sample in data.get("samples", []):
        stats["total"] += 1

        # Decode image
        img_data = sample.get("imageData", "")
        if img_data.startswith("data:"):
            img_data = img_data.split(",", 1)[1]
        import base64
        import io
        from PIL import Image
        raw = base64.b64decode(img_data)
        img = Image.open(io.BytesIO(raw)).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        images.append(arr)

        ann = sample.get("annotations", {})
        meta = sample.get("metadata", {})

        # Quality label
        quality = ann.get("quality", "")
        if quality:
            quality_labels.append(quality)
            stats["with_quality"] += 1
        else:
            quality_labels.append(None)

        # Center
        center = ann.get("center")
        if center and center.get("x") is not None:
            h, w = arr.shape
            center_labels.append((float(center["x"]) / w, float(center["y"]) / h))
            stats["with_center"] += 1
        else:
            center_labels.append(None)

        # Rings
        rings = ann.get("rings", [])
        if rings:
            ring_labels.append([r.get("radius", 0) for r in rings])
            stats["with_rings"] += 1
        else:
            ring_labels.append([])

    print(f"\n[Real Data] Loaded {stats['total']} samples:")
    print(f"  With quality labels: {stats['with_quality']}")
    print(f"  With center labels:  {stats['with_center']}")
    print(f"  With ring labels:    {stats['with_rings']}")

    return images, quality_labels, center_labels, ring_labels, stats


def retrain_quality(real_images, real_quality, synthetic_ratio=0.7):
    """Retrain quality classifier using the production v6 recipe.

    v6 keeps the v5 quality model (68.2% on 22 real images). The recipe that
    reached that accuracy: 160 synthetic (40/class) + real x10 oversample.
    Returns (model, class_names, mean, std, metadata).
    """
    from train_quality_model import generate_dataset as gen_synth

    print("\n--- Retraining Quality Model (v6/v5 recipe) ---")
    np.random.seed(42)

    # Synthetic: 40/class = 160 (max(300,...) drowns the 22 real samples)
    SYNTH_PER_CLASS = 40
    X_synth, y_synth, class_names = gen_synth(num_per_class=SYNTH_PER_CLASS, img_size=(360, 260))
    n_synth = len(X_synth)
    print(f"  Synthetic: {SYNTH_PER_CLASS}/class x{len(class_names)} = {n_synth}")

    # Extract features from real data
    real_features = []
    real_y = []
    used = 0
    for img, qlabel in zip(real_images, real_quality):
        if not qlabel or qlabel not in class_names: continue
        try:
            feats = quality_features((img * 255).astype(np.uint8))
            real_features.append(feats)
            real_y.append(class_names.index(qlabel))
            used += 1
        except: pass

    print(f"  Real usable samples: {used}")
    if not real_features:
        raise RuntimeError("No labeled real samples — cannot apply v6 recipe; abort.")

    # Real x10 oversample (v5/v6 production balance ~1.4:1)
    OVER = 10
    X_real_os = np.tile(np.array(real_features, dtype=np.float32), (OVER, 1))
    y_real_os = np.tile(np.array(real_y, dtype=np.int32), OVER)

    # Merge + shuffle + 80/20 split
    X = np.concatenate([X_synth, X_real_os])
    y = np.concatenate([y_synth, y_real_os])
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.80)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:], y[s1:]

    # Normalize
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    Xt = (X_train - mean) / std
    Xv = (X_val - mean) / std

    # Train (same as _retrain_v5_quality.py)
    model = QualityNet(input_size=6, hidden_size=20, n_classes=len(class_names), seed=42)
    model.train(Xt, y_train, Xv, y_val, epochs=400, lr=0.03)
    acc = (model.predict(Xv) == y_val).mean()
    print(f"  Retrained quality accuracy: {acc:.4f}")

    # Server-consistent real evaluation (heuristic + MLP forward, same as v5 script)
    real_X = np.array(real_features, dtype=np.float32)
    def _predict_server(feats):
        sharpness, contrast, edge_density, ring_score, symmetry, brightness = feats
        if ring_score > 25 and symmetry > 85 and contrast > 90:
            return class_names[0]  # clean (server heuristic short-circuit)
        norm = (feats - mean) / std
        logits = model.forward(norm[None, :])[0]
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return class_names[int(np.argmax(probs))]
    preds = [_predict_server(f) for f in real_X]
    real_acc = float(np.mean([p == class_names[y] for p, y in zip(preds, real_y)]))
    print(f"  Real accuracy (server-consistent pipeline): {real_acc:.4f}")

    meta = {
        "retrained": True,
        "accuracy": round(float(acc), 4),
        "real_acc_22": round(real_acc, 4),
        "n_synth": int(n_synth),
        "n_real": int(used),
        "real_oversampled": int(len(X_real_os)),
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return model, class_names, mean, std, meta


def retrain_center(real_images, real_centers, synthetic_ratio=0.7):
    """Retrain center model using the production v6 recipe.

    Recipe: 400 synthetic + real x10 oversample, real images downsampled with
    server_models.downsample_32 (identical to live predict_center input).
    Returns (model, metadata).
    """
    print("\n--- Retraining Center Model (v6 recipe) ---")
    import server_models as sm  # same downsample_32 as live inference
    np.random.seed(42)

    n_synth = 400
    print(f"  Generating {n_synth} synthetic images...")
    X_synth, y_synth = generate_center_dataset(num_samples=n_synth)

    # Add real data (downsample_32 — identical to predict_center input)
    X_real_list, y_real_list = [], []
    for img, center_val in zip(real_images, real_centers):
        if center_val is None: continue
        cx_n, cy_n = center_val
        try:
            img32 = sm.downsample_32(img)  # (32,32) [0,1]
            X_real_list.append(img32.flatten())
            y_real_list.append([cx_n, cy_n])
        except: pass

    print(f"  Real usable samples: {len(X_real_list)}")
    if not X_real_list:
        raise RuntimeError("No center-labeled real samples — abort.")

    OVER = 10
    X_real = np.array(X_real_list, dtype=np.float32)
    y_real = np.array(y_real_list, dtype=np.float32)
    X_real_os = np.tile(X_real, (OVER, 1))
    y_real_os = np.tile(y_real, (OVER, 1))
    X = np.concatenate([X_synth, X_real_os])
    y = np.concatenate([y_synth, y_real_os])

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.85)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:], y[s1:]

    model = CenterMLP(seed=42)
    model.train(X_train, y_train, X_val, y_val, epochs=100, lr=0.04, batch_size=64)
    err = np.mean(np.sqrt(np.sum((model.predict(X_val) - y_val)**2, axis=1))) * 32
    print(f"  Retrained center error: {err:.2f} px")
    meta = {
        "n_synth": n_synth,
        "n_real": len(X_real),
        "real_oversampled": len(X_real_os),
        "oversample_factor": OVER,
        "seed": 42,
        "recipe": "400 合成 + 真实x10 过采样 (downsample_32 同推理口径); epochs=100 lr=0.04 batch=64; seed=42",
    }
    return model, meta


def retrain_rings(real_images, real_rings, real_centers, synthetic_ratio=0.7):
    """Retrain ring model using the production v6 recipe.

    Recipe: 400 synthetic images + real radial windows (GT center, same input
    as predict_rings) x5 oversample. Returns (model, metadata).
    """
    print("\n--- Retraining Ring Model (v6 recipe) ---")
    from train_ring_model import generate_ring_dataset, RingClassifier
    np.random.seed(42)

    n_synth = 400
    print(f"  Generating {n_synth} synthetic images for ring training...")
    X_synth, y_synth = generate_ring_dataset(num_images=n_synth)

    # Real windows: radial profile centered on GT center (as predict_rings does)
    X_real_list, y_real_list = [], []
    for img, ring_list, center_val in zip(real_images, real_rings, real_centers):
        if not ring_list: continue
        try:
            if center_val is None:
                cx = img.shape[1] / 2
                cy = img.shape[0] / 2
            else:
                cx = center_val[0] * img.shape[1]
                cy = center_val[1] * img.shape[0]
            profile = compute_radial_profile((img * 255).astype(np.uint8), cx, cy)

            padded = np.pad(profile, (WINDOW, WINDOW), mode='edge')

            for r in range(len(profile)):
                if WINDOW <= r < len(profile) - WINDOW:
                    wnd = padded[r:r + 2*WINDOW + 1]
                    is_ring = 1.0 if any(abs(r - gr) <= 1.0 for gr in ring_list) else 0.0
                    X_real_list.append(wnd)
                    y_real_list.append(is_ring)
        except: pass

    print(f"  Real profile windows: {len(X_real_list)}")
    if not X_real_list:
        raise RuntimeError("No ring-labeled real samples — abort.")

    OVER = 5
    X_real = np.array(X_real_list, dtype=np.float32)
    y_real = np.array(y_real_list, dtype=np.float32)
    X_real_os = np.tile(X_real, (OVER, 1))
    y_real_os = np.tile(y_real, OVER)

    X = np.concatenate([X_synth, X_real_os])
    y = np.concatenate([y_synth, y_real_os])

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.85)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:], y[s1:]

    model = RingClassifier(input_dim=2*WINDOW+1, h1=32, h2=16, seed=42)
    model.train(X_train, y_train, X_val, y_val, epochs=60, lr=0.03, batch_size=256)

    pred = model.predict(X_val)
    tp = ((pred > 0.5) & (y_val > 0.5)).sum()
    fp = ((pred > 0.5) & (y_val <= 0.5)).sum()
    fn = ((pred <= 0.5) & (y_val > 0.5)).sum()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(0.001, prec + rec)
    print(f"  Retrained ring F1: {f1:.4f}")
    meta = {
        "n_synth_images": n_synth,
        "n_synth_windows": int(len(X_synth)),
        "n_real_windows": int(len(X_real)),
        "real_oversampled": int(len(X_real_os)),
        "oversample_factor": OVER,
        "seed": 42,
        "val_f1": round(float(f1), 4),
        "val_precision": round(float(prec), 4),
        "val_recall": round(float(rec), 4),
        "recipe": "400 合成图 + 真实窗口x5 (GT 中心); epochs=60 lr=0.03 batch=256; seed=42",
    }
    return model, meta


def export_models(quality_result, center_result, ring_result, out_dir):
    """Export all retrained models as JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y-%m-%dT%H:%M:%S")

    # Quality
    q_model, q_classes, q_mean, q_std, q_meta = quality_result
    q_data = {
        "model": q_model.export_json(q_classes),
        "normalization": {"mean": q_mean.tolist(), "std": q_std.tolist()},
        "feature_names": Q_FEATURES,
        "metadata": q_meta,
    }
    with open(out_dir / "quality_model.json", "w", encoding="utf-8") as f:
        json.dump(q_data, f, ensure_ascii=False, indent=2)

    # Center
    c_model, c_meta = center_result
    c_data = {
        "model": c_model.export_json(),
        "metadata": {"retrained": True, **c_meta},
    }
    with open(out_dir / "center_model.json", "w", encoding="utf-8") as f:
        json.dump(c_data, f, ensure_ascii=False, indent=2)

    # Ring
    r_model, r_meta = ring_result
    r_data = {
        "model": r_model.export_json(),
        "metadata": {"retrained": True, **r_meta},
    }
    with open(out_dir / "ring_model.json", "w", encoding="utf-8") as f:
        json.dump(r_data, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Retrained models exported to {out_dir}/")

    # Write a concise training log alongside the models for traceability
    log_path = out_dir / "retrain_recipe.json"
    summary = {
        "exported_at": ts,
        "quality": q_meta,
        "center": c_meta,
        "ring": r_meta,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Log] Recipe/metadata written to {log_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python training/retrain.py <dataset.json> [--output-dir models/]")
        print("   or: python training/retrain.py --synthetic-only")
        sys.exit(1)

    out_dir = Path(__file__).resolve().parent.parent / "models"

    has_real = any(arg.endswith(".json") for arg in sys.argv[1:])
    if not has_real:
        print("No real dataset provided. This pipeline requires a real dataset "
              "(v6 recipe mixes real samples with synthetic data).")
        sys.exit(1)

    json_path = [a for a in sys.argv[1:] if a.endswith(".json")][0]
    for a in sys.argv[1:]:
        if a.startswith("--output-dir") or a.startswith("-o"):
            out_dir = Path(a.split("=")[-1] if "=" in a else (sys.argv[sys.argv.index(a)+1] if sys.argv.index(a)+1 < len(sys.argv) else str(out_dir)))

    print("=" * 60)
    print("Phase 6: Model Retraining Pipeline")
    print("=" * 60)

    # Load real data
    real_images, real_quality, real_centers, real_rings, stats = load_real_dataset(json_path)

    # Retrain all models
    q_result = retrain_quality(real_images, real_quality)
    c_result = retrain_center(real_images, real_centers)
    r_result = retrain_rings(real_images, real_rings, real_centers)

    # Export
    export_models(q_result, c_result, r_result, out_dir)

    print(f"\n{'='*60}")
    print(f"Retraining complete! Replace models/ with the retrained files.")
    print(f"Backup the original models/ first if needed.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
