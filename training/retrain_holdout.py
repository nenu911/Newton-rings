"""
Phase 7 (Paper Revision): Holdout-independent retraining + evaluation
========================================================================
Fixes the v6 evaluation leakage (all real samples were oversampled and mixed
into both train and val). Here real samples are split BEFORE training:

  quality : train = 7-26 batch 17 samples ; test = 8-19 batch 5 (#35-39)
  center  : train = holdout train 12      ; test = holdout test 5
  ring    : train = holdout train 12      ; test = holdout test 5

Test samples NEVER enter training data (no oversampling, no internal split).
Recipe parameters identical to retrain.py v6 (seed=42).

Outputs:
  models_retrained_v7_holdout/        new weights + retrain_recipe.json
  eval results JSON printed & saved   (quality CM, center MAE/p95, ring F1)

Usage:
  python training/retrain_holdout.py
"""
import json, sys, math, os, random, time
from pathlib import Path

# Determinism guard (2026-09-08): multi-threaded float reductions (OpenCV
# warpPolar / BLAS) can flip refine_center grid ties by 1 px and perturb MLP
# training between runs. Pin all thread envs to 1 BEFORE numpy import so the
# A2 retrain + evaluation is bit-reproducible (seed=42 claim in the paper).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import cv2

cv2.setNumThreads(1)

import io, base64
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_quality_model import (
    compute_features as quality_features,
    SmallNet as QualityNet,
    generate_dataset as gen_synth,
    CLASS_NAMES,
)
from train_center_model import CenterMLP, generate_center_dataset
from train_ring_model import (
    compute_radial_profile, generate_ring_dataset, RingClassifier, WINDOW,
)
import server_models as sm

DATASET = PROJECT_ROOT / "dataset_for_retrain.json"
OUT_DIR = PROJECT_ROOT / "models_retrained_v7_holdout"

# ── Splits (from _data_split_plan.md / _holdout_split.json) ──────────────
Q_TRAIN = [1, 3, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31, 34]
Q_TEST = [35, 36, 37, 38, 39]
CR_TRAIN = [3, 6, 12, 14, 16, 18, 20, 22, 24, 26, 30, 31]
CR_TEST = [1, 8, 10, 28, 34]


def load_samples(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for s in data.get("samples", []):
        sid = int(s.get("id"))
        img_data = s.get("imageData", "")
        if img_data.startswith("data:"):
            img_data = img_data.split(",", 1)[1]
        raw = base64.b64decode(img_data)
        img = Image.open(io.BytesIO(raw)).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        ann = s.get("annotations", {})
        quality = ann.get("quality", "") or None
        center = ann.get("center")
        center_px = (float(center["x"]), float(center["y"])) if center and center.get("x") is not None else None
        rings = [float(r.get("radius", 0)) for r in ann.get("rings", [])] if ann.get("rings") else []
        out[sid] = {"img": arr, "quality": quality, "center_px": center_px, "rings": rings}
    return out


# ═══ Training (identical recipes to retrain.py v6, but split data) ═══════

def train_quality(samples, ids):
    random.seed(42)
    np.random.seed(42)
    X_synth, y_synth, class_names = gen_synth(num_per_class=40, img_size=(360, 260))
    feats, y = [], []
    for sid in ids:
        s = samples[sid]
        if not s["quality"] or s["quality"] not in class_names:
            continue
        f = quality_features((s["img"] * 255).astype(np.uint8))
        feats.append(f); y.append(class_names.index(s["quality"]))
    used = len(feats)
    print(f"[quality] train ids={len(ids)} usable={used}")
    OVER = 10
    X_real = np.array(feats, dtype=np.float32); y_real = np.array(y, dtype=np.int32)
    X = np.concatenate([X_synth, np.tile(X_real, (OVER, 1))])
    y = np.concatenate([y_synth, np.tile(y_real, OVER)])
    perm = np.random.permutation(len(X)); X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.80)
    Xt, yt, Xv, yv = X[:s1], y[:s1], X[s1:], y[s1:]
    mean, std = Xt.mean(axis=0), Xt.std(axis=0)
    std[std < 1e-8] = 1.0
    model = QualityNet(input_size=6, hidden_size=20, n_classes=len(class_names), seed=42)
    model.train((Xt - mean) / std, yt, (Xv - mean) / std, yv, epochs=400, lr=0.03)
    meta = {"retrained": True, "n_synth": int(len(X_synth)), "n_real_train": used,
            "real_oversampled": int(OVER * used), "seed": 42,
            "recipe": "160 syn + train-real x10 oversample; epochs=400 lr=0.03 seed=42; split=8-19 batch test",
            "train_ids": ids, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return model, class_names, mean, std, meta


def train_center(samples, ids):
    random.seed(42)
    np.random.seed(42)
    n_synth = 400
    X_synth, y_synth = generate_center_dataset(num_samples=n_synth)
    Xl, yl = [], []
    for sid in ids:
        s = samples[sid]
        if s["center_px"] is None:
            continue
        h, w = s["img"].shape
        cx_n, cy_n = s["center_px"][0] / w, s["center_px"][1] / h
        img32 = sm.downsample_32(s["img"])
        Xl.append(img32.flatten()); yl.append([cx_n, cy_n])
    print(f"[center] train ids={len(ids)} usable={len(Xl)}")
    OVER = 10
    X_real = np.array(Xl, dtype=np.float32); y_real = np.array(yl, dtype=np.float32)
    X = np.concatenate([X_synth, np.tile(X_real, (OVER, 1))])
    y = np.concatenate([y_synth, np.tile(y_real, (OVER, 1))])
    perm = np.random.permutation(len(X)); X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.85)
    model = CenterMLP(seed=42)
    model.train(X[:s1], y[:s1], X[s1:], y[s1:], epochs=100, lr=0.04, batch_size=64)
    meta = {"n_synth": n_synth, "n_real_train": len(X_real), "real_oversampled": int(OVER * len(X_real)),
            "oversample_factor": OVER, "seed": 42, "recipe": "400 syn + train-real x10 (downsample_32); epochs=100 lr=0.04 batch=64 seed=42",
            "train_ids": ids, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return model, meta


def train_ring(samples, ids):
    random.seed(42)
    np.random.seed(42)
    n_synth = 400
    X_synth, y_synth = generate_ring_dataset(num_images=n_synth)
    Xl, yl = [], []
    for sid in ids:
        s = samples[sid]
        if not s["rings"]:
            continue
        if s["center_px"] is None:
            cx, cy = s["img"].shape[1] / 2, s["img"].shape[0] / 2
        else:
            cx, cy = s["center_px"]
        prof = compute_radial_profile((s["img"] * 255).astype(np.uint8), cx, cy)
        padded = np.pad(prof, (WINDOW, WINDOW), mode="edge")
        for r in range(len(prof)):
            if WINDOW <= r < len(prof) - WINDOW:
                Xl.append(padded[r:r + 2 * WINDOW + 1])
                yl.append(1.0 if any(abs(r - gr) <= 1.0 for gr in s["rings"]) else 0.0)
    print(f"[ring] train ids={len(ids)} real windows={len(Xl)}")
    OVER = 5
    X_real = np.array(Xl, dtype=np.float32); y_real = np.array(yl, dtype=np.float32)
    X = np.concatenate([X_synth, np.tile(X_real, (OVER, 1))])
    y = np.concatenate([y_synth, np.tile(y_real, OVER)])
    perm = np.random.permutation(len(X)); X, y = X[perm], y[perm]
    s1 = int(len(X) * 0.85)
    model = RingClassifier(input_dim=2 * WINDOW + 1, h1=32, h2=16, seed=42)
    model.train(X[:s1], y[:s1], X[s1:], y[s1:], epochs=60, lr=0.03, batch_size=256)
    meta = {"n_synth_images": n_synth, "n_synth_windows": int(len(X_synth)),
            "n_real_windows": int(len(X_real)), "real_oversampled": int(len(X_real) * OVER),
            "oversample_factor": OVER, "seed": 42,
            "recipe": "400 syn + train-real GT-center radial windows x5; epochs=60 lr=0.03 batch=256 seed=42",
            "train_ids": ids, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return model, meta


def export_models(q_res, c_res, r_res, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    q_model, q_cls, q_mean, q_std, q_meta = q_res
    q_data = {"model": q_model.export_json(q_cls),
              "normalization": {"mean": q_mean.tolist(), "std": q_std.tolist()},
              "feature_names": train_quality_model_feature_names(), "metadata": q_meta}
    (out_dir / "quality_model.json").write_text(json.dumps(q_data, ensure_ascii=False, indent=2), encoding="utf-8")
    c_model, c_meta = c_res
    (out_dir / "center_model.json").write_text(json.dumps({"model": c_model.export_json(), "metadata": {"retrained": True, **c_meta}}, ensure_ascii=False, indent=2), encoding="utf-8")
    r_model, r_meta = r_res
    (out_dir / "ring_model.json").write_text(json.dumps({"model": r_model.export_json(), "metadata": {"retrained": True, **r_meta}}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "retrain_recipe.json").write_text(json.dumps({"exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "quality": q_meta, "center": c_meta, "ring": r_meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] models exported to {out_dir}/")


def train_quality_model_feature_names():
    from train_quality_model import FEATURE_NAMES
    return FEATURE_NAMES


# ═══ Evaluation (server-consistent, independent test) ════════════════════

def quality_forward(feats, mean, std, W1, b1, W2, b2, class_names):
    sharpness, contrast, edge_density, ring_score, symmetry, brightness = feats
    if ring_score > 25 and symmetry > 85 and contrast > 90:
        return class_names[0]
    norm = (feats - mean) / std
    a1 = np.maximum(0, norm @ W1 + b1[0])
    logits = a1 @ W2 + b2[0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    return class_names[int(np.argmax(probs))]


def eval_quality(samples, ids, q_model, q_cls, q_mean, q_std, tag):
    rows = []
    for sid in ids:
        s = samples[sid]
        feats = quality_features((s["img"] * 255).astype(np.uint8))
        W1, b1 = np.array(q_model["W1"]), np.array(q_model["b1"])
        W2, b2 = np.array(q_model["W2"]), np.array(q_model["b2"])
        pred = quality_forward(feats, np.array(q_mean), np.array(q_std), W1, b1, W2, b2, q_cls)
        rows.append({"id": sid, "true": s["quality"], "pred": pred})
    acc = np.mean([r["true"] == r["pred"] for r in rows])
    # per-class
    from collections import defaultdict
    cls_stats = {}
    for c in q_cls:
        trues = [r for r in rows if r["true"] == c]
        if not trues:
            cls_stats[c] = {"n": 0, "recall": None, "precision": None}
            continue
        preds = [r for r in rows if r["pred"] == c]
        rec = np.mean([r["true"] == r["pred"] for r in trues]) if trues else None
        prec = np.mean([r["true"] == r["pred"] for r in preds]) if preds else None
        cls_stats[c] = {"n": len(trues), "recall": round(float(rec), 3) if rec is not None else None,
                        "precision": round(float(prec), 3) if prec is not None else None}
    print(f"[{tag}] quality test n={len(ids)} acc={acc:.3f}  {cls_stats}")
    return {"tag": tag, "n": len(ids), "accuracy": round(float(acc), 4),
            "per_class": cls_stats, "rows": rows}


def center_forward(flat32, m):
    a1 = np.maximum(0, flat32 @ np.array(m["W1"]) + np.array(m["b1"]))
    a2 = np.maximum(0, a1 @ np.array(m["W2"]) + np.array(m["b2"]))
    z3 = a2 @ np.array(m["W3"]) + np.array(m["b3"])
    return 1.0 / (1.0 + np.exp(-z3))


def eval_center(samples, ids, model_dict, tag, use_refine=True):
    m = model_dict["model"]
    rows = []
    for sid in ids:
        s = samples[sid]
        h, w = s["img"].shape
        img32 = sm.downsample_32(s["img"])
        out = center_forward(img32.flatten(), m)
        cxm, cym = float(out[0]) * w, float(out[1]) * h
        gtx, gty = s["center_px"]
        d_mlp = math.hypot(cxm - gtx, cym - gty)
        row = {"id": sid, "gt": (round(gtx, 2), round(gty, 2)),
               "mlp": (round(cxm, 2), round(cym, 2)), "err_mlp_px": round(d_mlp, 3)}
        if use_refine:
            # production mirror: full_analysis refines from the centroid, not the MLP output
            weights_v = 1.0 - s["img"].mean(axis=1)
            weights_h = 1.0 - s["img"].mean(axis=0)
            cy_c = float(np.average(np.arange(h), weights=weights_v)) if weights_v.sum() > 0 else h / 2
            cx_c = float(np.average(np.arange(w), weights=weights_h)) if weights_h.sum() > 0 else w / 2
            cxr, cyr = sm.refine_center(s["img"], cx_c, cy_c, search_range=25)
            d_ref = math.hypot(cxr - gtx, cyr - gty)
            row["refined"] = (round(cxr, 2), round(cyr, 2))
            row["err_refined_px"] = round(d_ref, 3)
        rows.append(row)
    errs = np.array([r["err_mlp_px"] for r in rows])
    res = {"tag": tag, "n": len(rows), "mae_mlp_px": round(float(errs.mean()), 3),
           "p95_mlp_px": round(float(np.percentile(errs, 95)), 3), "rows": rows}
    if use_refine:
        er = np.array([r["err_refined_px"] for r in rows])
        res["mae_refined_px"] = round(float(er.mean()), 3)
        res["p95_refined_px"] = round(float(np.percentile(er, 95)), 3)
    print(f"[{tag}] center n={len(rows)} mae_mlp={res['mae_mlp_px']} p95_mlp={res['p95_mlp_px']}"
          + (f" mae_ref={res['mae_refined_px']} p95_ref={res['p95_refined_px']}" if use_refine else ""))
    return res


def predict_rings_generic(arr, cx, cy, model_dict):
    m = model_dict["model"]
    h, w = arr.shape
    gray = arr * 255.0
    max_r = int(min(cx, cy, w - cx, h - cy))
    polar = cv2.warpPolar(gray.astype(np.float32), (max_r, 360), (cx, cy), max_r,
                          cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR + cv2.WARP_FILL_OUTLIERS)
    profile = np.mean(polar, axis=0) / 255.0
    win = m["_arch"]["window"]
    padded = np.pad(profile, (win, win), mode="edge")
    W1r, b1r = np.array(m["W1"]), np.array(m["b1"])
    W2r, b2r = np.array(m["W2"]), np.array(m["b2"])
    W3r, b3r = np.array(m["W3"]), np.array(m["b3"])
    probs = np.zeros(len(profile), dtype=np.float32)
    for r in range(len(profile)):
        wnd = padded[r:r + 2 * win + 1]
        a1 = np.maximum(0, wnd @ W1r + b1r)
        a2 = np.maximum(0, a1 @ W2r + b2r)
        z3 = a2 @ W3r + b3r
        probs[r] = float(1.0 / (1.0 + np.exp(-z3[0])))
    rings, last = [], -100
    for r in range(8, len(probs) - 8):
        if probs[r] > 0.25 and r - last > 10:
            rings.append(r); last = r
    return rings


def eval_ring(samples, ids, model_dict, tag, center_mode="refined", center_model=None):
    rows = []
    for sid in ids:
        s = samples[sid]
        gtx, gty = s["center_px"]
        if center_mode == "refined":
            # production mirror: centroid -> refine (same as full_analysis)
            hh, ww = s["img"].shape
            weights_v = 1.0 - s["img"].mean(axis=1)
            weights_h = 1.0 - s["img"].mean(axis=0)
            cy_c = float(np.average(np.arange(hh), weights=weights_v)) if weights_v.sum() > 0 else hh / 2
            cx_c = float(np.average(np.arange(ww), weights=weights_h)) if weights_h.sum() > 0 else ww / 2
            cx, cy = sm.refine_center(s["img"], cx_c, cy_c, search_range=25)
        else:
            cx, cy = gtx, gty
        det = predict_rings_generic(s["img"], cx, cy, model_dict)
        gt = sorted(s["rings"])
        # match within 2px (each GT at most one detection, greedy nearest)
        matched = 0
        used = set()
        for g in gt:
            best = None
            for i, d in enumerate(det):
                if i in used:
                    continue
                if abs(d - g) <= 2.0 and (best is None or abs(d - g) < abs(det[best] - g)):
                    best = i
            if best is not None:
                matched += 1; used.add(best)
        tp, fp, fn = matched, len(det) - matched, len(gt) - matched
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        rows.append({"id": sid, "gt_n": len(gt), "det_n": len(det), "tp": tp, "fp": fp, "fn": fn,
                     "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
                     "gt_radii": [round(x, 1) for x in gt], "det_radii": det})
    ps = [r["precision"] for r in rows]; rs = [r["recall"] for r in rows]; fs = [r["f1"] for r in rows]
    res = {"tag": tag, "center_mode": center_mode, "n": len(rows),
           "macro_precision": round(float(np.mean(ps)), 4), "macro_recall": round(float(np.mean(rs)), 4),
           "macro_f1": round(float(np.mean(fs)), 4), "rows": rows}
    print(f"[{tag}] ring ({center_mode} center) macro P={res['macro_precision']} R={res['macro_recall']} F1={res['macro_f1']}")
    return res


def main():
    import cv2  # noqa
    print("=" * 66)
    print("Phase 7: Holdout-independent retrain + evaluation")
    print("=" * 66)
    samples = load_samples(DATASET)
    print(f"loaded {len(samples)} samples: {sorted(samples)}")

    # ── Train v7 ──
    q_res = train_quality(samples, Q_TRAIN)
    c_res = train_center(samples, CR_TRAIN)
    r_res = train_ring(samples, CR_TRAIN)
    export_models(q_res, c_res, r_res, OUT_DIR)

    # ── Evaluate v7 on independent test ──
    q_model, q_cls, q_mean, q_std, _ = q_res
    q_dict = {"model": q_model.export_json(q_cls)}
    c_dict = {"model": c_res[0].export_json()}
    r_dict = {"model": r_res[0].export_json()}

    results = {}
    results["quality_v7"] = eval_quality(samples, Q_TEST, q_dict["model"], q_cls, q_mean, q_std, "v7")
    results["center_v7"] = eval_center(samples, CR_TEST, c_dict, "v7", use_refine=True)
    results["ring_v7_gtcenter"] = eval_ring(samples, CR_TEST, r_dict, "v7", center_mode="gt")
    results["ring_v7_refined"] = eval_ring(samples, CR_TEST, r_dict, "v7", center_mode="refined", center_model=c_dict)

    # ── Compare: deployed v6 (leaky) on the SAME test sets ──
    v6 = json.loads((PROJECT_ROOT / "models" / "quality_model.json").read_text(encoding="utf-8"))
    v6c = json.loads((PROJECT_ROOT / "models" / "center_model.json").read_text(encoding="utf-8"))
    v6r = json.loads((PROJECT_ROOT / "models" / "ring_model.json").read_text(encoding="utf-8"))
    results["quality_v6"] = eval_quality(samples, Q_TEST, v6["model"], v6["model"]["class_names"],
                                         v6["normalization"]["mean"], v6["normalization"]["std"], "v6")
    results["center_v6"] = eval_center(samples, CR_TEST, v6c, "v6", use_refine=True)
    results["ring_v6_gtcenter"] = eval_ring(samples, CR_TEST, v6r, "v6", center_mode="gt")
    results["ring_v6_refined"] = eval_ring(samples, CR_TEST, v6r, "v6", center_mode="refined", center_model=v6c)

    (OUT_DIR / "holdout_eval.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    eval_md = (PROJECT_ROOT.parent.parent / "物理论文" / "_model_independent_test_results.md")
    eval_md.write_text("# 独立测试集评测结果表（A2 交付，2026-09-08）\n\n```json\n"
                       + json.dumps(results, ensure_ascii=False, indent=2) + "\n```\n", encoding="utf-8")
    print(f"\n[OK] eval saved to {OUT_DIR / 'holdout_eval.json'}")
    print(f"[OK] markdown saved to {eval_md}")


if __name__ == "__main__":
    main()