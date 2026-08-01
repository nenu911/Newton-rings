"""
Phase 6: Model Retraining Pipeline
===================================
Loads real-world corrected data (exported from the frontend sample library),
merges with synthetic data, retrains all models, and exports updated weights.

Usage:
  python training/retrain.py path/to/dataset.json
"""

import json, sys, math, random, time
from pathlib import Path
import numpy as np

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
    """Retrain quality classifier. Returns retrained model."""
    from train_quality_model import generate_dataset as gen_synth

    print("\n--- Retraining Quality Model ---")

    # Generate synthetic data
    n_synth = int(len(real_images) * synthetic_ratio * 4)  # 4 classes
    n_per = max(300, n_synth // 4)
    print(f"  Generating {n_per*4} synthetic images...")
    X_synth, y_synth, class_names = gen_synth(num_per_class=n_per, img_size=(360, 260))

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

    # Merge
    if real_features:
        X_real = np.array(real_features, dtype=np.float32)
        y_real = np.array(real_y, dtype=np.int32)
        X = np.concatenate([X_synth, X_real])
        y = np.concatenate([y_synth, y_real])
    else:
        X, y = X_synth, y_synth

    # Split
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

    # Train
    model = QualityNet(input_size=6, hidden_size=20, n_classes=len(class_names), seed=42)
    model.train(Xt, y_train, Xv, y_val, epochs=400, lr=0.03)
    acc = (model.predict(Xv) == y_val).mean()
    print(f"  Retrained quality accuracy: {acc:.4f}")
    return model, class_names, mean, std, float(acc)


def retrain_center(real_images, real_centers, synthetic_ratio=0.7):
    """Retrain center detection model."""
    print("\n--- Retraining Center Model ---")
    n_synth = max(1000, int(len(real_images) * synthetic_ratio * 3))
    print(f"  Generating {n_synth} synthetic images...")
    X_synth, y_synth = generate_center_dataset(num_samples=n_synth, img_size=(160, 120))

    # Add real data
    X_real_list, y_real_list = [], []
    for img, (cx_n, cy_n) in zip(real_images, real_centers):
        if cx_n is None: continue
        try:
            from PIL import Image
            h, w = img.shape
            img32 = np.array(Image.fromarray((img*255).astype(np.uint8)).resize((32,32), Image.LANCZOS), dtype=np.float32) / 255.0
            X_real_list.append(img32.flatten())
            y_real_list.append([cx_n, cy_n])
        except: pass

    print(f"  Real usable samples: {len(X_real_list)}")

    if X_real_list:
        X_real = np.array(X_real_list, dtype=np.float32)
        y_real = np.array(y_real_list, dtype=np.float32)
        X = np.concatenate([X_synth, X_real])
        y = np.concatenate([y_synth, y_real])
    else:
        X, y = X_synth, y_synth

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.85)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:], y[s1:]

    model = CenterMLP(seed=42)
    model.train(X_train, y_train, X_val, y_val, epochs=100, lr=0.04, batch_size=64)
    err = np.mean(np.sqrt(np.sum((model.predict(X_val) - y_val)**2, axis=1))) * 32
    print(f"  Retrained center error: {err:.2f} px")
    return model, float(err)


def retrain_rings(real_images, real_rings, synthetic_ratio=0.7):
    """Retrain ring detection model."""
    print("\n--- Retraining Ring Model ---")
    n_synth = max(500, int(len(real_images) * synthetic_ratio * 3))
    print(f"  Generating {n_synth} synthetic images for ring training...")

    from train_ring_model import generate_ring_dataset, RingClassifier
    X_synth, y_synth = generate_ring_dataset(num_images=n_synth)

    # Add real data
    X_real_list, y_real_list = [], []
    for img, ring_list in zip(real_images, real_rings):
        if not ring_list: continue
        try:
            cx = img.shape[1] / 2
            cy = img.shape[0] / 2
            profile = compute_radial_profile((img * 255).astype(np.uint8), cx, cy)

            padded = np.pad(profile, (WINDOW, WINDOW), mode='edge')
            ring_set = set(int(round(r)) for r in ring_list)

            for r in range(len(profile)):
                if WINDOW <= r < len(profile) - WINDOW:
                    wnd = padded[r:r + 2*WINDOW + 1]
                    is_ring = 1.0 if any(abs(r - gr) <= 1.0 for gr in ring_list) else 0.0
                    X_real_list.append(wnd)
                    y_real_list.append(is_ring)
        except: pass

    print(f"  Real profile windows: {len(X_real_list)}")

    if X_real_list:
        X_real = np.array(X_real_list, dtype=np.float32)
        y_real = np.array(y_real_list, dtype=np.float32)
        X = np.concatenate([X_synth, X_real])
        y = np.concatenate([y_synth, y_real])
    else:
        X, y = X_synth, y_synth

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
    return model, float(f1)


def export_models(quality_result, center_result, ring_result, out_dir):
    """Export all retrained models as JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Quality
    q_model, q_classes, q_mean, q_std, q_acc = quality_result
    q_data = {
        "model": q_model.export_json(q_classes),
        "normalization": {"mean": q_mean.tolist(), "std": q_std.tolist()},
        "feature_names": Q_FEATURES,
        "metadata": {"retrained": True, "accuracy": q_acc, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    }
    with open(out_dir / "quality_model.json", "w", encoding="utf-8") as f:
        json.dump(q_data, f, ensure_ascii=False, indent=2)

    # Center
    c_model, c_err = center_result
    c_data = {
        "model": c_model.export_json(),
        "metadata": {"retrained": True, "test_error_px": c_err, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    }
    with open(out_dir / "center_model.json", "w", encoding="utf-8") as f:
        json.dump(c_data, f, ensure_ascii=False, indent=2)

    # Ring
    r_model, r_f1 = ring_result
    r_data = {
        "model": r_model.export_json(),
        "metadata": {"retrained": True, "f1": r_f1, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    }
    with open(out_dir / "ring_model.json", "w", encoding="utf-8") as f:
        json.dump(r_data, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Retrained models exported to {out_dir}/")


def main():
    if len(sys.argv) < 2:
        print("Usage: python training/retrain.py <dataset.json> [--output-dir models/]")
        print("   or: python training/retrain.py --synthetic-only")
        sys.exit(1)

    out_dir = Path(__file__).resolve().parent.parent / "models"

    has_real = any(arg.endswith(".json") for arg in sys.argv[1:])
    if not has_real:
        print("No real dataset provided. Skipping retraining.")
        sys.exit(0)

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
    r_result = retrain_rings(real_images, real_rings)

    # Export
    export_models(q_result, c_result, r_result, out_dir)

    print(f"\n{'='*60}")
    print(f"Retraining complete! Replace models/ with the retrained files.")
    print(f"Backup the original models/ first if needed.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
