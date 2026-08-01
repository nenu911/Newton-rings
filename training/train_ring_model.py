"""
Phase 4: Newton's Ring Segmentation (Balanced)
===============================================
Balanced sliding-window MLP trained on radial profile to identify dark rings.
Fixes class imbalance: positive weight ×10, balanced sampling, hard negatives.
"""

import json, math, random, time
from pathlib import Path
import numpy as np

# ── ring simulation + known ring positions ──────────────────────────────
def simulate_with_rings(img_size=200, R=1.00, lambda_nm=589.3,
                         offset=0, noise=0.05, blur=0, brightness=1.0,
                         center_shift=(0, 0)):
    w, h = img_size, int(img_size * 0.75)
    cx = w / 2 + center_shift[0]
    cy = h / 2 + center_shift[1]
    scale = 0.0000065 / math.sqrt(R)
    lambda_m = lambda_nm * 1e-9

    img = np.zeros((h, w), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            dx, dy = x - cx, y - cy
            r_px = math.sqrt(dx*dx + dy*dy)
            r_m = r_px * scale
            phase = (2 * math.pi * (r_m*r_m / (R * lambda_m))) + offset / 18
            intensity = 0.5 - 0.5 * math.cos(phase)
            intensity = 1 - intensity
            intensity += (random.random() - 0.5) * noise
            vig = max(0.2, 1 - r_px / max(w, h) * 1.2)
            intensity = max(0.0, min(1.0, intensity * vig * brightness))
            img[y, x] = intensity

    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    if blur > 0:
        from PIL import Image, ImageFilter
        img = np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=min(blur, 3.0))), dtype=np.uint8)

    # Ground truth ring radii from physics
    max_r = min(cx, cy, w - cx, h - cy)
    ring_radii = []
    m = 0
    while True:
        r_m = math.sqrt((m + 0.5 - offset / (36 * math.pi)) * R * lambda_m)
        r_px = r_m / scale
        if r_px > max_r: break
        if r_px > 3: ring_radii.append(r_px)
        m += 1

    return img, ring_radii, (cx, cy)


def compute_radial_profile(img, cx, cy):
    h, w = img.shape
    max_r = int(min(cx, cy, w - cx, h - cy))
    sums = np.zeros(max_r, dtype=np.float64)
    counts = np.zeros(max_r, dtype=np.int32)
    for y in range(0, h, 2):
        for x in range(0, w, 2):
            r = int(math.hypot(x - cx, y - cy))
            if r < max_r:
                sums[r] += img[y, x]
                counts[r] += 1
    profile = np.zeros(max_r, dtype=np.float32)
    mask = counts > 0
    profile[mask] = sums[mask] / counts[mask]
    if not mask.any(): profile[0] = 255
    return profile / 255.0


WINDOW = 15

def generate_ring_dataset(num_images=2000):
    """Balanced: ALL ring positions + equal number of non-ring (hard & easy negatives)."""
    X, y = [], []

    for i in range(num_images):
        R = random.uniform(0.3, 2.5)
        lam = random.choice([486.1, 546.1, 589.3, 656.3])
        noise = random.uniform(0, 0.18)
        blur = random.uniform(0, 2.0) if random.random() < 0.3 else 0
        offset = random.uniform(0, 25) if random.random() < 0.3 else 0
        bright = random.uniform(0.5, 1.5) if random.random() < 0.2 else 1.0
        sx = random.uniform(-5, 5) if random.random() < 0.3 else 0
        sy = random.uniform(-5, 5) if random.random() < 0.3 else 0

        img, ring_radii, (cx, cy) = simulate_with_rings(200, R, lam, offset, noise, blur, bright, (sx, sy))
        profile = compute_radial_profile(img, cx, cy)
        if len(profile) <= WINDOW * 2: continue
        padded = np.pad(profile, (WINDOW, WINDOW), mode='edge')

        ring_set = set(int(round(r)) for r in ring_radii)
        n_pos = len(ring_radii)

        # Collect negative candidates: not within 2px of a ring
        neg_candidates = []
        for r in range(len(profile)):
            if not any(abs(r - gr) <= 2.0 for gr in ring_radii):
                neg_candidates.append(r)

        # Balanced sampling
        n_neg_want = n_pos + 8  # slight bias toward negatives for stability

        # POSITIVE: all ring positions
        for r in ring_radii:
            ri = int(round(r))
            if WINDOW <= ri < len(profile) - WINDOW:
                X.append(padded[ri:ri + 2*WINDOW + 1])
                y.append(1.0)

        # NEGATIVE: mix of hard (near ring) and easy (far from ring)
        hard_negs = [r for r in neg_candidates if any(abs(r - gr) <= 8.0 for gr in ring_radii)]
        easy_negs = [r for r in neg_candidates if all(abs(r - gr) > 8.0 for gr in ring_radii)]

        n_hard = min(int(n_neg_want * 0.6), len(hard_negs))
        n_easy = min(n_neg_want - n_hard, len(easy_negs))

        chosen_hard = random.sample(hard_negs, n_hard) if n_hard > 0 and len(hard_negs) >= n_hard else hard_negs
        chosen_easy = random.sample(easy_negs, n_easy) if n_easy > 0 and len(easy_negs) >= n_easy else easy_negs[:n_easy]

        for r in chosen_hard + chosen_easy:
            if WINDOW <= r < len(profile) - WINDOW:
                X.append(padded[r:r + 2*WINDOW + 1])
                y.append(0.0)

        if (i + 1) % 500 == 0:
            pos_now = len([v for v in y if v > 0.5])
            print(f"  Generated {i+1}/{num_images}  (samples={len(X)}, pos={pos_now/len(X)*100:.1f}%)")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ── MLP with class-weighted loss ────────────────────────────────────────
class RingClassifier:
    """31 input -> 32 -> 16 -> 1(Sigmoid)"""

    def __init__(self, input_dim=31, h1=32, h2=16, seed=42):
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / input_dim)
        s2 = math.sqrt(2.0 / h1)
        s3 = math.sqrt(2.0 / h2)
        self.W1 = np.array([[rng.gauss(0, s1) for _ in range(h1)] for _ in range(input_dim)], dtype=np.float32)
        self.b1 = np.zeros(h1, dtype=np.float32)
        self.W2 = np.array([[rng.gauss(0, s2) for _ in range(h2)] for _ in range(h1)], dtype=np.float32)
        self.b2 = np.zeros(h2, dtype=np.float32)
        self.W3 = np.array([[rng.gauss(0, s3)] for _ in range(h2)], dtype=np.float32)
        self.b3 = np.zeros(1, dtype=np.float32)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1; a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2; a2 = np.maximum(0, z2)
        z3 = a2 @ self.W3 + self.b3
        return 1.0 / (1.0 + np.exp(-z3))

    def predict(self, X):
        return self.forward(X)[:, 0]

    def train_step(self, Xb, yb, lr, pos_weight=6.0):
        """Weighted MSE: positive examples get pos_weight× more gradient."""
        bs = Xb.shape[0]
        z1 = Xb @ self.W1 + self.b1; a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2; a2 = np.maximum(0, z2)
        z3 = a2 @ self.W3 + self.b3
        pred = 1.0 / (1.0 + np.exp(-z3))

        diff = pred[:, 0] - yb
        # Class weights: positive examples get higher weight
        weights = np.where(yb > 0.5, pos_weight, 1.0)
        w_diff = diff * weights
        loss = np.mean((diff ** 2) * weights)

        dsig = (2 * w_diff / bs).reshape(-1, 1) * pred * (1 - pred)
        dW3 = a2.T @ dsig; db3 = dsig.sum(axis=0)
        da2 = dsig @ self.W3.T
        dz2 = da2 * (z2 > 0).astype(np.float32)
        dW2 = a1.T @ dz2; db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0).astype(np.float32)
        dW1 = Xb.T @ dz1; db1 = dz1.sum(axis=0)

        self.W3 -= lr * dW3; self.b3 -= lr * db3
        self.W2 -= lr * dW2; self.b2 -= lr * db2
        self.W1 -= lr * dW1; self.b1 -= lr * db1
        return loss

    def train(self, X, y, X_val, y_val, epochs=120, lr=0.03, batch_size=128, verbose=True):
        N = X.shape[0]
        best_f1 = 0
        for epoch in range(epochs):
            perm = np.random.permutation(N)
            Xs, ys = X[perm], y[perm]
            epoch_loss = 0
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                loss = self.train_step(Xs[start:end], ys[start:end], lr, pos_weight=4.0 + 2 * epoch / max(1, epochs))
                epoch_loss += loss * (end - start)
            epoch_loss /= N
            if (epoch + 1) % 25 == 0: lr *= 0.6

            # Validation F1
            val_pred = self.predict(X_val)
            val_bin = (val_pred > 0.5).astype(np.float32)
            tp = ((val_bin == 1) & (y_val == 1)).sum()
            fp = ((val_bin == 1) & (y_val == 0)).sum()
            fn = ((val_bin == 0) & (y_val == 1)).sum()
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            val_f1 = 2 * prec * rec / max(0.001, prec + rec)

            if val_f1 > best_f1:
                best_f1 = val_f1
                self._best = {k: v.copy() for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}

            if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                train_bin = (self.predict(X[:3000]) > 0.5).astype(np.float32)
                y_sample = y[:3000]
                ttp = ((train_bin == 1) & (y_sample == 1)).sum()
                tfp = ((train_bin == 1) & (y_sample == 0)).sum()
                tfn = ((train_bin == 0) & (y_sample == 1)).sum()
                tprec = ttp / max(1, ttp + tfp)
                trec = ttp / max(1, ttp + tfn)
                tf1 = 2 * tprec * trec / max(0.001, tprec + trec)
                print(f"  epoch {epoch+1:3d}/{epochs}  loss={epoch_loss:.4f}  "
                      f"F1={tf1:.4f}  prec={tprec:.3f}  rec={trec:.3f}  lr={lr:.5f}")

        if hasattr(self, "_best"):
            for k, v in self._best.items():
                setattr(self, k, v)

    def export_json(self):
        return {
            "W1": self.W1.tolist(), "b1": self.b1.tolist(),
            "W2": self.W2.tolist(), "b2": self.b2.tolist(),
            "W3": self.W3.tolist(), "b3": self.b3.tolist(),
            "_arch": {"input": f"{2*WINDOW+1}-pixel profile window", "h1": 32, "h2": 16,
                      "output": "ring probability [0,1]", "window": WINDOW}
        }


def main():
    print("=" * 60)
    print("Phase 4: Newton's Ring Segmentation (Balanced)")
    print("=" * 60)

    t0 = time.time()
    print(f"\nGenerating balanced training data ({2*WINDOW+1}-pixel windows)...")
    X, y = generate_ring_dataset(num_images=2000)
    pos_rate = (y > 0.5).mean() * 100
    print(f"Total: {len(X)} samples, positive rate: {pos_rate:.1f}%")
    print(f"Generation time: {time.time()-t0:.1f}s")

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.80); s2 = int(len(X) * 0.90)
    X_train, y_train = X[:s1], y[:s1]
    X_val, y_val = X[s1:s2], y[s1:s2]
    X_test, y_test = X[s2:], y[s2:]
    print(f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    t0 = time.time()
    model = RingClassifier(input_dim=2*WINDOW+1, h1=32, h2=16, seed=42)
    n_params = model.W1.size + model.b1.size + model.W2.size + model.b2.size + model.W3.size + model.b3.size
    print(f"\nTraining RingClassifier ({n_params} params)...")
    model.train(X_train, y_train, X_val, y_val, epochs=120, lr=0.04, batch_size=256)
    print(f"Training time: {time.time()-t0:.1f}s")

    # Evaluate
    test_pred = model.predict(X_test)
    test_bin = (test_pred > 0.5).astype(np.float32)
    tp = ((test_bin == 1) & (y_test == 1)).sum()
    fp = ((test_bin == 1) & (y_test == 0)).sum()
    fn = ((test_bin == 0) & (y_test == 1)).sum()
    tn = ((test_bin == 0) & (y_test == 0)).sum()
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    accuracy = (test_bin == y_test).mean()
    f1 = 2 * precision * recall / max(0.001, precision + recall)

    print(f"\nResults:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 score:  {f1:.4f}")
    print(f"  TP={tp} FP={fp} FN={fn} TN={tn}")

    # Ring-level evaluation on test profiles
    print(f"\nRing detection on sample profiles:")
    ring_f1s = []
    for _ in range(30):
        R = random.uniform(0.3, 2.5)
        lam = random.choice([589.3, 546.1, 486.1])
        img, ring_radii, (cx, cy) = simulate_with_rings(200, R, lam, random.uniform(0, 10),
                                                          random.uniform(0, 0.15), 0, 1.0)
        profile = compute_radial_profile(img, cx, cy)
        padded = np.pad(profile, (WINDOW, WINDOW), mode='edge')
        ai_probs = model.predict(np.array([padded[r:r+2*WINDOW+1] for r in range(len(profile))], dtype=np.float32))
        ai_rings = []
        last_ring = -100
        for r in range(8, len(ai_probs) - 8):
            if ai_probs[r] > 0.5 and r - last_ring > 10:
                ai_rings.append(r)
                last_ring = r
        matches = sum(1 for pr in ai_rings if any(abs(pr - gt) <= 2 for gt in ring_radii))
        p = matches / max(1, len(ai_rings))
        r = matches / max(1, len(ring_radii))
        ring_f1s.append(2 * p * r / max(0.001, p + r))

    avg_f1 = np.mean(ring_f1s)
    print(f"  Average ring-level F1: {avg_f1:.4f}")

    # Export
    out_dir = Path(__file__).resolve().parent.parent / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model.export_json(),
        "metadata": {
            "window": WINDOW,
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "ring_f1": round(float(avg_f1), 4),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "n_test": len(X_test),
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")
        }
    }

    out_path = out_dir / "ring_model.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(model_data, f, ensure_ascii=False, indent=2)
    size_kb = out_path.stat().st_size / 1024
    print(f"\n[OK] Ring model exported: {out_path} ({size_kb:.1f} KB)")

    print(f"\nPhase 4 complete!")


if __name__ == "__main__":
    main()
