"""
Phase 2: Newton's Ring Quality Classification (Recovered)
==========================================================
Quality classifier training script, recovered for the Phase 6 retraining
pipeline (retrain.py imports this module).

Model: 6 features -> FC(20) -> Softmax(4)
Classes: clean / blurry / noisy / bad

IMPORTANT — feature consistency contract:
  `compute_features(gray_uint8)` here and `quality_features(arr)` in
  server_models.py MUST return the same values for the same grayscale image.
  server_models.py receives a [0,1] float image and multiplies by 255; this
  module receives the 0-255 uint8 image directly. The grayscale semantics are
  identical, so the two implementations are numerically equivalent.

Usage (standalone):
  python training/train_quality_model.py
Exports to models/quality_model.json (same schema as the deployed file).
"""

import json, math, random, time
from pathlib import Path
import numpy as np

# ── Feature names (kept in sync with server_models.py) ───────────────────
FEATURE_NAMES = ["sharpness", "contrast", "edge_density", "ring_score",
                 "symmetry", "brightness"]
CLASS_NAMES = ["clean", "blurry", "noisy", "bad"]


# ── Feature extraction (0-255 grayscale input) ───────────────────────────
def compute_features(gray_uint8):
    """Extract the 6 quality features.

    Input: 2D array of dtype uint8, values 0-255.
    Output: float32 array of length 6.

    Numerical twin of server_models.quality_features(arr) where arr is a
    [0,1] float image (i.e. arr*255 == gray_uint8).
    """
    gray = np.asarray(gray_uint8, dtype=np.float32)
    h, w = gray.shape

    # 1. Laplacian sharpness
    lap = np.zeros_like(gray)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            lap[y, x] = (gray[y - 1, x] + gray[y, x - 1]
                         + gray[y, x + 1] + gray[y + 1, x] - 4 * gray[y, x])
    lap_var = np.var(lap[2::3, 2::3])
    sharpness = min(100, max(0, lap_var * 1.6))

    # 2. Michelson contrast (central region)
    sr = int(min(w, h) * 0.35)
    cx, cy = w // 2, h // 2
    center = gray[max(0, cy - sr):min(h, cy + sr), max(0, cx - sr):min(w, cx + sr)]
    cmin, cmax = center.min(), center.max()
    contrast = min(100, (cmax - cmin) / (cmax + cmin + 1) * 200)

    # 3. Edge density
    edge = 0
    total = 0
    for y in range(4, h - 4, 5):
        for x in range(4, w - 4, 5):
            gx = gray[y, x + 4] - gray[y, x]
            gy = gray[y + 4, x] - gray[y, x]
            if abs(gx) > 15 or abs(gy) > 15:
                edge += 1
            total += 1
    edge_density = min(100, (edge / max(1, total)) * 400)

    # 4. Ring detectability (radial profile minima)
    max_r = min(cx, cy, w - cx, h - cy)
    profile = []
    for r in range(1, max_r):
        pts = []
        for a in range(0, 360, 2):
            rad = math.radians(a)
            px, py = int(round(cx + r * math.cos(rad))), int(round(cy + r * math.sin(rad)))
            if 0 <= px < w and 0 <= py < h:
                pts.append(gray[py, px])
        profile.append(np.mean(pts) if pts else 255)
    smooth = np.convolve(profile, np.ones(7) / 7, mode='same')
    rings = []
    for i in range(12, len(smooth) - 12):
        if (smooth[i] < smooth[i - 5] and smooth[i] < smooth[i + 5]
                and smooth[i] < 155):
            if not rings or i - rings[-1] > 14:
                rings.append(i)
    ring_score = min(100, len(rings) * 10)

    # 5. Radial symmetry (ring count consistency across 4 angles)
    sym = 50
    if len(rings) >= 3:
        estimates = []
        for angle in [0, 45, 90, 135]:
            rad = math.radians(angle)
            ap = []
            for r in range(max_r):
                px, py = int(round(cx + r * math.cos(rad))), int(round(cy + r * math.sin(rad)))
                if 0 <= px < w and 0 <= py < h:
                    ap.append(gray[py, px])
            asm = np.convolve(ap, np.ones(7) / 7, mode='same')
            cnt = 0
            for i in range(12, len(asm) - 12):
                if (asm[i] < asm[i - 5] and asm[i] < asm[i + 5]
                        and asm[i] < 155 and (not cnt or i - cnt > 14)):
                    cnt += 1
            estimates.append(cnt)
        sym = max(0, 100 - np.std(estimates) * 20)

    # 6. Brightness
    brightness = gray.mean() / 255.0 * 100

    return np.array([sharpness, contrast, edge_density, ring_score, sym,
                     brightness], dtype=np.float32)


# ── Synthetic image generation ───────────────────────────────────────────
def simulate_ring_quality(w=360, h=260, R=1.00, lambda_nm=589.3, offset=0,
                          noise=0.05, blur=0, brightness=1.0,
                          center_shift=(0, 0)):
    """Newton's ring simulation, matching the physics of train_ring_model."""
    cx = w / 2 + center_shift[0]
    cy = h / 2 + center_shift[1]
    scale = 0.0000065 / math.sqrt(R)
    lambda_m = lambda_nm * 1e-9

    img = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            r_px = math.sqrt(dx * dx + dy * dy)
            r_m = r_px * scale
            phase = (2 * math.pi * (r_m * r_m / (R * lambda_m))) + offset / 18
            intensity = 0.5 - 0.5 * math.cos(phase)
            intensity = 1 - intensity
            intensity += (random.random() - 0.5) * noise
            vig = max(0.2, 1 - r_px / max(w, h) * 1.2)
            intensity = max(0.0, min(1.0, intensity * vig * brightness))
            img[y, x] = intensity

    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if blur > 0:
        from PIL import Image, ImageFilter
        img = np.array(Image.fromarray(img).filter(
            ImageFilter.GaussianBlur(radius=min(blur, 3.0))), dtype=np.uint8)
    return img


def generate_dataset(num_per_class=400, img_size=(360, 260)):
    """Generate synthetic training set. Returns (X, y, class_names).

    X: float32 (N, 6) feature matrix
    y: int32 (N,) class index
    class_names: list of str
    """
    w, h = img_size
    X = np.zeros((num_per_class * 4, 6), dtype=np.float32)
    y = np.zeros(num_per_class * 4, dtype=np.int32)
    idx = 0

    for cls, name in enumerate(CLASS_NAMES):
        for i in range(num_per_class):
            R = random.uniform(0.3, 2.5)
            lam = random.choice([486.1, 546.1, 589.3, 656.3])
            offset = random.uniform(0, 15) if random.random() < 0.2 else 0
            shift = (random.uniform(-8, 8), random.uniform(-8, 8)) \
                if random.random() < 0.3 else (0, 0)

            if name == "clean":
                noise = random.uniform(0, 0.04)
                blur = 0
                bright = random.uniform(0.85, 1.15)
            elif name == "blurry":
                noise = random.uniform(0, 0.06)
                blur = random.uniform(1.5, 3.0)
                bright = random.uniform(0.8, 1.2)
            elif name == "noisy":
                noise = random.uniform(0.22, 0.45)
                blur = random.uniform(0, 1.0)
                bright = random.uniform(0.8, 1.2)
            else:  # bad
                noise = random.uniform(0.5, 0.9)
                blur = random.uniform(1.0, 3.0)
                bright = random.uniform(0.3, 0.6) if random.random() < 0.5 \
                    else random.uniform(1.4, 2.0)

            img = simulate_ring_quality(w, h, R, lam, offset, noise, blur,
                                        bright, shift)
            X[idx] = compute_features(img)
            y[idx] = cls
            idx += 1

        print(f"  [{name}] generated {num_per_class} samples (total {idx})")

    # Shuffle (deterministic seed for reproducibility of burn-in tests)
    perm = np.random.RandomState(0).permutation(len(X))
    return X[perm], y[perm], list(CLASS_NAMES)


# ── Neural Network: 6 -> 20 -> n_classes (Softmax) ───────────────────────
class SmallNet:
    """6 features -> FC(20) -> Softmax(n_classes). Pure numpy training."""

    def __init__(self, input_size=6, hidden_size=20, n_classes=4, seed=42):
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / input_size)
        s2 = math.sqrt(2.0 / hidden_size)
        self.W1 = np.array([[rng.gauss(0, s1) for _ in range(hidden_size)]
                            for _ in range(input_size)], dtype=np.float32)
        self.b1 = np.zeros((1, hidden_size), dtype=np.float32)
        self.W2 = np.array([[rng.gauss(0, s2) for _ in range(n_classes)]
                            for _ in range(hidden_size)], dtype=np.float32)
        self.b2 = np.zeros((1, n_classes), dtype=np.float32)
        self.hidden_size = hidden_size
        self.n_classes = n_classes

    def forward(self, X):
        """X: (N, input_size) -> logits (N, n_classes)."""
        a1 = np.maximum(0, X @ self.W1 + self.b1)
        return a1 @ self.W2 + self.b2

    def predict(self, X):
        """Return class indices (argmax of softmax)."""
        logits = self.forward(X)
        return np.argmax(logits, axis=1)

    def probabilities(self, X):
        logits = self.forward(X)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def train_step(self, Xb, yb, lr):
        """Cross-entropy + softmax backward."""
        bs = Xb.shape[0]
        logits = self.forward(Xb)
        probs = self.probabilities(Xb)

        # Cross-entropy loss
        loss = -np.mean(np.log(probs[np.arange(bs), yb] + 1e-9))

        # dL/dlogits = probs - onehot
        onehot = np.zeros_like(probs)
        onehot[np.arange(bs), yb] = 1.0
        dlogits = (probs - onehot) / bs

        a1 = np.maximum(0, Xb @ self.W1 + self.b1)
        dW2 = a1.T @ dlogits
        db2 = dlogits.sum(axis=0, keepdims=True)
        da1 = dlogits @ self.W2.T
        dz1 = da1 * (a1 > 0).astype(np.float32)
        dW1 = Xb.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        return loss

    def train(self, X, y, X_val, y_val, epochs=400, lr=0.03,
              batch_size=64, verbose=True):
        N = X.shape[0]
        best_acc = -1.0
        for epoch in range(epochs):
            perm = np.random.permutation(N)
            Xs, ys = X[perm], y[perm]
            epoch_loss = 0.0
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                loss = self.train_step(Xs[start:end], ys[start:end], lr)
                epoch_loss += loss * (end - start)
            epoch_loss /= N

            if (epoch + 1) % 50 == 0:
                lr *= 0.6

            val_pred = self.predict(X_val)
            val_acc = float((val_pred == y_val).mean())

            if val_acc > best_acc:
                best_acc = val_acc
                self._best = {k: v.copy() for k, v in self.__dict__.items()
                              if isinstance(v, np.ndarray)}

            if verbose and ((epoch + 1) % 25 == 0 or epoch == 0):
                print(f"  epoch {epoch + 1:3d}/{epochs}  loss={epoch_loss:.4f}  "
                      f"val_acc={val_acc:.4f}  lr={lr:.5f}")

        if hasattr(self, "_best"):
            for k, v in self._best.items():
                setattr(self, k, v)
        return best_acc

    def export_json(self, class_names=None):
        """Export with the exact schema server_models.predict_quality reads.

        Note: b1/b2 are exported as (1, hidden) / (1, n_classes) row vectors,
        matching the deployed quality_model.json (inference uses b1[0]/b2[0]).
        """
        return {
            "input_size": self.W1.shape[0],
            "hidden_size": self.W1.shape[1],
            "n_classes": self.W2.shape[1],
            "class_names": list(class_names) if class_names else list(CLASS_NAMES),
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist()
        }

    def _count_params(self):
        total = 0
        for key in ["W1", "b1", "W2", "b2"]:
            total += getattr(self, key).size
        return total


# ── Standalone training (Phase 2 recovery) ───────────────────────────────
def main():
    print("=" * 60)
    print("Phase 2: Newton's Ring Quality Classification")
    print("=" * 60)

    out_dir = Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate synthetic dataset
    t0 = time.time()
    print(f"\nGenerating synthetic dataset (360x260, 4 classes)...")
    X, y, class_names = generate_dataset(num_per_class=500, img_size=(360, 260))
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Generation time: {time.time() - t0:.1f}s")

    # 2. Split (80/10/10)
    perm = np.random.RandomState(42).permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.80)
    s2 = int(len(X) * 0.90)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:s2], y[s1:s2]
    X_test, y_test = X[s2:], y[s2:]
    print(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # 3. Normalize with training stats
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    Xt = (X_train - mean) / std
    Xv = (X_val - mean) / std
    Xte = (X_test - mean) / std
    print(f"Feature means: {np.round(mean, 2)}")
    print(f"Feature stds:  {np.round(std, 2)}")

    # 4. Train
    t0 = time.time()
    model = SmallNet(input_size=6, hidden_size=20, n_classes=len(class_names),
                     seed=42)
    print(f"\nTraining SmallNet ({model._count_params()} params)...")
    best_acc = model.train(Xt, y_train, Xv, y_val, epochs=400, lr=0.03)
    print(f"Training time: {time.time() - t0:.1f}s  (best val acc: {best_acc:.4f})")

    # 5. Evaluate
    test_pred = model.predict(Xte)
    test_acc = (test_pred == y_test).mean()
    print(f"\nTest accuracy: {test_acc:.4f}")
    print("Confusion matrix:")
    cm = np.zeros((len(class_names), len(class_names)), dtype=int)
    for t, p in zip(y_test, test_pred):
        cm[t, p] += 1
    print("        " + "  ".join(f"{c[:6]:>6}" for c in class_names))
    for i, name in enumerate(class_names):
        print(f"{name[:8]:>8} " + "  ".join(f"{v:6d}" for v in cm[i]))

    # 6. Export (schema identical to deployed quality_model.json)
    q_data = {
        "model": model.export_json(class_names),
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "feature_names": FEATURE_NAMES,
        "metadata": {
            "retrained": False,
            "accuracy": round(float(test_acc), 4),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")
        }
    }
    out_path = out_dir / "quality_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(q_data, f, ensure_ascii=False, indent=2)
    size_kb = out_path.stat().st_size / 1024
    print(f"\n[OK] Quality model exported: {out_path} ({size_kb:.1f} KB)")
    print("\nPhase 2 complete!")


if __name__ == "__main__":
    main()
