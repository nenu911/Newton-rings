"""
Phase 3: Newton's Ring Center Detection (Optimized)
====================================================
Downsampled CNN for predicting ring center coordinates.

Model: 32x32 grayscale -> Flatten(1024) -> FC(128) -> FC(32) -> FC(2) -> Sigmoid
Output: (cx, cy) normalized to [0, 1] in 32x32 space.

Uses flattened image as input (no conv layers) for simplicity.
The FC layers learn spatial patterns from the 1024-pixel input.
Inference in pure JS: just matrix multiplies + ReLU.
"""

import json, math, random, time
from pathlib import Path
import numpy as np

# ── ring simulation ─────────────────────────────────────────────────────
def simulate_ring_32(R=1.00, lambda_nm=589.3, offset=0, noise=0.05,
                      center_shift=(0, 0), blur=0, brightness=1.0):
    """Generate a 32x32 grayscale ring image with known center offset."""
    SIZE = 32
    cx_true = SIZE / 2 + center_shift[0]
    cy_true = SIZE / 2 + center_shift[1]

    scale = 0.00018 / math.sqrt(R)  # tuned for 32x32
    lambda_m = lambda_nm * 1e-9

    img = np.zeros((SIZE, SIZE), dtype=np.float32)
    for y in range(SIZE):
        for x in range(SIZE):
            dx, dy = x - cx_true, y - cy_true
            r_px = math.sqrt(dx*dx + dy*dy)
            r_m = r_px * scale
            phase = (2 * math.pi * (r_m*r_m / (R * lambda_m))) + offset / 18
            intensity = 0.5 - 0.5 * math.cos(phase)
            intensity = 1 - intensity
            intensity += (random.random() - 0.5) * noise
            vig = max(0.25, 1 - r_px / (SIZE * 0.75))
            intensity = max(0.0, min(1.0, intensity * vig * brightness))
            img[y, x] = intensity

    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

    # Blur simulation via down-then-upscale
    if blur > 0:
        from PIL import Image, ImageFilter
        img = np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=min(blur, 2.0))), dtype=np.uint8)

    return img.astype(np.float32) / 255.0, (cx_true / SIZE, cy_true / SIZE)


def generate_center_dataset(num_samples=3000):
    """Generate 32x32 images with known normalized center coords [0,1]."""
    X = np.zeros((num_samples, 1024), dtype=np.float32)
    y = np.zeros((num_samples, 2), dtype=np.float32)

    for i in range(num_samples):
        R = random.uniform(0.3, 2.5)
        lam = random.choice([435.8, 486.1, 546.1, 589.3, 656.3])

        if random.random() < 0.55:
            sx = random.uniform(-3, 3)
            sy = random.uniform(-3, 3)
        else:
            sx = random.uniform(-10, 10)
            sy = random.uniform(-10, 10)

        noise = random.uniform(0, 0.2)
        blur = random.uniform(0, 1.5) if random.random() < 0.25 else 0
        bright = random.uniform(0.5, 1.5) if random.random() < 0.2 else 1.0
        offset = random.uniform(0, 15) if random.random() < 0.2 else 0

        img_32, (cx_norm, cy_norm) = simulate_ring_32(R, lam, offset, noise, (sx, sy), blur, bright)
        X[i] = img_32.flatten()
        y[i] = [cx_norm, cy_norm]

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i+1}/{num_samples}")

    return X, y


# ── Neural Network (392KB max, pure numpy) ──────────────────────────────
class CenterMLP:
    """1024 -> 64 -> 24 -> 2, ReLU, Sigmoid output"""

    def __init__(self, seed=42):
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / 1024)
        s2 = math.sqrt(2.0 / 64)
        s3 = math.sqrt(2.0 / 24)

        self.W1 = np.array([[rng.gauss(0, s1) for _ in range(64)] for _ in range(1024)], dtype=np.float32)
        self.b1 = np.zeros(64, dtype=np.float32)
        self.W2 = np.array([[rng.gauss(0, s2) for _ in range(24)] for _ in range(64)], dtype=np.float32)
        self.b2 = np.zeros(24, dtype=np.float32)
        self.W3 = np.array([[rng.gauss(0, s3) for _ in range(2)] for _ in range(24)], dtype=np.float32)
        self.b3 = np.zeros(2, dtype=np.float32)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1; a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2; a2 = np.maximum(0, z2)
        z3 = a2 @ self.W3 + self.b3
        return 1.0 / (1.0 + np.exp(-z3))  # sigmoid output [0,1]

    def predict(self, X):
        return self.forward(X)

    def train_step(self, Xb, yb, lr):
        bs = Xb.shape[0]
        # Forward
        z1 = Xb @ self.W1 + self.b1; a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2; a2 = np.maximum(0, z2)
        z3 = a2 @ self.W3 + self.b3
        pred = 1.0 / (1.0 + np.exp(-z3))

        diff = pred - yb
        loss = np.mean(diff ** 2)

        # Backward
        dsigmoid = 2 * diff / bs * pred * (1 - pred)
        dW3 = a2.T @ dsigmoid; db3 = dsigmoid.sum(axis=0)
        da2 = dsigmoid @ self.W3.T
        dz2 = da2 * (z2 > 0).astype(np.float32)
        dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0).astype(np.float32)
        dW1 = Xb.T @ dz1; db1 = dz1.sum(axis=0)

        self.W3 -= lr * dW3; self.b3 -= lr * db3
        self.W2 -= lr * dW2; self.b2 -= lr * db2
        self.W1 -= lr * dW1; self.b1 -= lr * db1

        return loss

    def train(self, X, y, X_val, y_val, epochs=120, lr=0.05, batch_size=64, verbose=True):
        N = X.shape[0]
        best_val = float("inf")
        for epoch in range(epochs):
            perm = np.random.permutation(N)
            Xs, ys = X[perm], y[perm]
            epoch_loss = 0
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                loss = self.train_step(Xs[start:end], ys[start:end], lr)
                epoch_loss += loss * (end - start)
            epoch_loss /= N

            if (epoch + 1) % 30 == 0:
                lr *= 0.5

            val_pred = self.predict(X_val)
            val_loss = np.mean((val_pred - y_val) ** 2)

            if val_loss < best_val:
                best_val = val_loss
                self._best = {k: v.copy() for k, v in self.__dict__.items()
                              if isinstance(v, np.ndarray)}

            if verbose and ((epoch + 1) % 15 == 0 or epoch == 0):
                train_pred = self.predict(X[:200])
                train_err = np.mean(np.sqrt(np.sum((train_pred - y[:200])**2, axis=1))) * 32
                val_err = np.mean(np.sqrt(np.sum((val_pred - y_val)**2, axis=1))) * 32
                print(f"  epoch {epoch+1:3d}/{epochs}  loss={epoch_loss:.6f}  "
                      f"train={train_err:.2f}px  val={val_err:.2f}px  lr={lr:.5f}")

        if hasattr(self, "_best"):
            for k, v in self._best.items():
                setattr(self, k, v)

    def export_json(self):
        return {
            "W1": self.W1.tolist(), "b1": self.b1.tolist(),
            "W2": self.W2.tolist(), "b2": self.b2.tolist(),
            "W3": self.W3.tolist(), "b3": self.b3.tolist(),
            "_arch": {
                "input_size": 1024, "h1": 64, "h2": 24, "output": 2,
                "input_grid": "32x32 grayscale, row-major, values [0,1]",
                "output": "center (cx, cy) in [0,1] range",
                "activations": "ReLU(1024->64) -> ReLU(64->24) -> Sigmoid(24->2)"
            }
        }

    def _count_params(self):
        total = 0
        for key in ["W1", "b1", "W2", "b2", "W3", "b3"]:
            total += getattr(self, key).size
        return total


def main():
    print("=" * 60)
    print("Phase 3: Newton's Ring Center Detection (Optimized)")
    print("=" * 60)

    out_dir = Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate dataset
    t0 = time.time()
    print(f"\nGenerating 32x32 center dataset...")
    X, y = generate_center_dataset(num_samples=2500)
    print(f"Dataset: {len(X)} samples, 32x32 flattened, output=(cx,cy) in [0,1]")
    print(f"Generation time: {time.time()-t0:.1f}s")

    # 2. Split
    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.80)
    s2 = int(len(X) * 0.90)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:s2], y[s1:s2]
    X_test, y_test = X[s2:], y[s2:]
    print(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # 3. Train
    t0 = time.time()
    model = CenterMLP(seed=42)
    print(f"\nTraining CenterMLP ({model._count_params()} params)...")
    model.train(X_train, y_train, X_val, y_val, epochs=150, lr=0.04, batch_size=64)
    print(f"Training time: {time.time()-t0:.1f}s")

    # 4. Evaluate
    def px_error(pred, true):
        return np.mean(np.sqrt(np.sum((pred - true)**2, axis=1))) * 32

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    train_err = px_error(train_pred, y_train)
    val_err = px_error(val_pred, y_val)
    test_err = px_error(test_pred, y_test)

    print(f"\nResults (error in 32x32 grid):")
    print(f"  Train: {train_err:.2f} px")
    print(f"  Val:   {val_err:.2f} px")
    print(f"  Test:  {test_err:.2f} px")

    # 5. Baseline comparison
    print(f"\nComparing with centroid baseline...")
    centroid_errs = []
    for i in range(250):
        img = X_test[i].reshape(32, 32)
        true = y_test[i]
        img_255 = (img * 255).astype(np.float32)
        wx = wy = wt = 0
        for py in range(32):
            for px in range(32):
                w = 255 - img_255[py, px]
                wx += px * w; wy += py * w; wt += w
        if wt > 0:
            cbase = (wx / wt / 32, wy / wt / 32)
        else:
            cbase = (0.5, 0.5)
        centroid_errs.append(
            32 * math.sqrt((cbase[0]-true[0])**2 + (cbase[1]-true[1])**2))
    base_err = np.mean(centroid_errs)
    impr = (base_err - test_err) / base_err * 100
    print(f"  Centroid:  {base_err:.2f} px")
    print(f"  AI Model:  {test_err:.2f} px")
    print(f"  Improvement: {impr:.1f}%")

    # Error distribution
    errors = np.sqrt(np.sum((test_pred - y_test)**2, axis=1)) * 32
    print(f"\nError distribution:")
    for q in [25, 50, 75, 90, 95]:
        print(f"  P{q}: {np.percentile(errors, q):.2f} px")
    print(f"  <3px: {(errors < 3).mean()*100:.1f}%")
    print(f"  <5px: {(errors < 5).mean()*100:.1f}%")

    # 6. Export
    model_data = {
        "model": model.export_json(),
        "metadata": {
            "test_error_px": round(float(test_err), 4),
            "baseline_error_px": round(float(base_err), 4),
            "improvement_pct": round(float(impr), 1),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")
        }
    }

    out_path = out_dir / "center_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_data, f, ensure_ascii=False, indent=2)
    size_kb = out_path.stat().st_size / 1024
    print(f"\n[OK] Center model exported: {out_path} ({size_kb:.1f} KB)")

    # 7. Validate
    print(f"\nSample predictions:")
    for i in [0, 60, 120, 180]:
        pred = test_pred[i]
        true = y_test[i]
        err = 32 * math.sqrt((pred[0]-true[0])**2 + (pred[1]-true[1])**2)
        print(f"  #{i}: true=({true[0]:.3f},{true[1]:.3f}) "
              f"pred=({pred[0]:.3f},{pred[1]:.3f}) err={err:.2f}px")

    print(f"\nPhase 3 complete!")


if __name__ == "__main__":
    main()
