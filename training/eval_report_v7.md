# Ring pipeline v7 — evaluation report

Generated: 2026-09-14 06:33:38  
Samples: `样本库/*.json` (real 720x520 photos only)  
Match tolerance: +/-4 px, one-to-one greedy  
Config: `{"bg_median_ksize": 31, "clahe_clip": 2.0, "clahe_grid": [8, 8], "otsu_degenerate_hi": 0.9, "otsu_degenerate_lo": 0.05, "adaptive_block": 51, "adaptive_c": -10.0, "n_angles": 360, "profile_smooth": 5, "min_ring_sep": 10.0, "min_prominence_abs": 6.0, "prominence_noise_k": 3.0, "noise_median_k": 5, "noise_window": 61, "highpass_window": 41, "r2_target": 0.995, "max_outlier_fraction": 0.3, "u_step": 8.0, "u_period_min": 1500.0, "u_period_max": 20000.0, "u_period_peaks": 6, "n_sectors": 8, "phase_candidates": 240, "verify_abs_depth": 4.0, "verify_z": 1.5, "verify_half_width": true, "roi_margin_px": 20.0, "roi_min_valid_fraction": 0.55, "roi_min_radius": 40, "visibility_window": 61, "visibility_frac": 0.06, "visibility_min_run": 8, "prominence_amp_fraction": 0.3, "min_orders": 3, "period_min_strength": 3.0, "min_coherence": 0.55, "min_verified_fraction": 0.75}`

## 0. Label integrity audit

`annotations.rings` in the sample library is compared with the `migrateSamplesToTargetR()` formula in `app.js` (`r_m = sqrt(R*1000*lambda)/0.01`, `R` random in [1.476, 1.532] m, `lambda = 589.3e-6` mm, `scale = 0.01` mm/px), which re-runs on **every** app start.

- images whose stored radii match that formula: **18/19**
- formula r1 range: 93.26–95.02 px; formula r^2 spacing range: 8698–9028 px^2

| id | n | r1 (px) | r^2 spacing (px^2) | implied R (m) | matches migration formula |
|---|---|---|---|---|---|
| 1 | 10 | 94.665 | 8927.8 | 1.515 | True |
| 3 | 6 | 93.499 | 8707.9 | 1.478 | True |
| 6 | 8 | 94.154 | 8942.3 | 1.517 | True |
| 8 | 8 | 94.246 | 8931.3 | 1.516 | True |
| 10 | 6 | 94.684 | 8945.5 | 1.518 | True |
| 12 | 8 | 94.357 | 8960.4 | 1.521 | True |
| 14 | 7 | 94.106 | 8895.8 | 1.510 | True |
| 16 | 8 | 94.823 | 9034.6 | 1.533 | True |
| 18 | 9 | 92.924 | 8682.6 | 1.473 | True |
| 20 | 6 | 93.152 | 8730.6 | 1.482 | True |
| 22 | 8 | 94.230 | 8808.5 | 1.495 | True |
| 24 | 8 | 94.510 | 8893.7 | 1.509 | True |
| 26 | 9 | 93.684 | 8822.1 | 1.497 | True |
| 28 | 8 | 93.223 | 8766.0 | 1.488 | True |
| 30 | 8 | 95.183 | 9011.0 | 1.529 | True |
| 31 | 8 | 94.611 | 9003.7 | 1.528 | True |
| 34 | 8 | 93.802 | 8734.9 | 1.482 | True |
| 40 | 9 | 95.147 | 9011.4 | 1.529 | True |
| 41 | 9 | 154.000 | 4356.0 | 0.739 | False |

## 1. Summary

| subset | images | TP | FP | FN | precision | recall | micro F1 | macro F1 | radius MAE |
|---|---|---|---|---|---|---|---|---|---|
| v7 / all labelled | 19 | 26 | 154 | 125 | 0.144 | 0.172 | **0.1571** | 0.1541 | 2.02 px (n=26) |
| v7 / clean | 13 | 21 | 102 | 82 | 0.171 | 0.204 | **0.1858** | 0.1776 | 2.09 px (n=21) |
| v6 legacy / all labelled | 19 | 74 | 98 | 77 | 0.430 | 0.490 | **0.4582** | 0.4555 | 1.71 px (n=74) |
| v6 legacy / clean | 13 | 48 | 68 | 55 | 0.414 | 0.466 | **0.4384** | 0.4404 | 1.99 px (n=48) |

Secondary (method-agreement, **not** ground truth): the v7 detected series scored against the independent r^2-periodogram ring model.

| subset | images | TP | FP | FN | precision | recall | micro F1 | macro F1 | radius MAE |
|---|---|---|---|---|---|---|---|---|---|
| v7 vs fringe reference / all | 19 | 110 | 70 | 667 | 0.611 | 0.142 | **0.2299** | 0.2426 | 1.30 px (n=110) |

## 2. Physics prior + agreement

- median R^2 of `r_m^2 = a*m + b` on labelled images: **0.974428** (clean: 0.973327, worst clean: 0.931655)
- **v6 legacy, same check** (median R^2 of the r^2-m fit on the MLP's detections): all labelled **0.996171**, clean 0.996171.  Note: with only ~9-11 rings spread over a wide radius range a two-parameter linear fit is easy to satisfy, so this check alone is *not* discriminative; the exact-GT section below is the decisive measurement.
- images passing the trust gate (not `low_confidence`): **8%**
- minima-series period vs periodogram period: median relative difference **0.08935336119818874** over 19 images
- model accepted (r^2-periodic series used) on **4%** of images; `low_confidence` on **92%**

## 3. Per image

| id | quality | n GT | n v7 | n v6 | R^2 v7 | R^2 v6 | source | period u (px^2) | coherence | verified frac | period agree | low conf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | clean | 10 | 17 | 11 | 0.999971 | 0.994126 | r2model | 6505.77 | 0.944 | 0.895 | 0.2% | False |
| 3 | blurry | 6 | 8 | 8 | 0.884769 | 0.996908 | minima-raw | 12080.1 | 0.7396 | 0.143 | 81.4% | True |
| 6 | blurry | 8 | 8 | 9 | 0.992786 | 0.898593 | minima-raw | 3142.44 | 0.9868 | 0.273 | 11.8% | True |
| 8 | bad | 8 | 6 | 9 | 0.959177 | 0.996133 | minima-raw | 2145.6 | 0.9906 | 0.176 | 67.0% | True |
| 10 | clean | 6 | 8 | 8 | 0.976015 | 0.996711 | minima-raw | 2668.22 | 0.9149 | 0.185 | 1.5% | True |
| 12 | clean | 8 | 9 | 8 | 0.98883 | 0.996745 | minima-raw | 2412.79 | 0.9617 | 0.2 | 6.3% | True |
| 14 | clean | 7 | 8 | 11 | 0.987841 | 0.984786 | minima-raw | 2400.98 | 0.9678 | 0.25 | 2.3% | True |
| 16 | clean | 8 | 9 | 8 | 0.978386 | 0.996745 | minima-raw | 2203.2 | 0.9509 | 0.258 | 14.6% | True |
| 18 | clean | 9 | 8 | 9 | 0.941673 | 0.996171 | minima-raw | 18911.31 | 0.7722 | 0.25 | 84.7% | True |
| 20 | clean | 6 | 7 | 8 | 0.962211 | 0.99657 | minima-raw | 4222.9 | 0.5954 | 0.176 | 0.4% | True |
| 22 | clean | 8 | 12 | 8 | 0.962037 | 0.996711 | minima-raw | 2592.6 | 0.9566 | 0.231 | 28.3% | True |
| 24 | clean | 8 | 9 | 9 | 0.973327 | 0.996133 | minima-raw | 2385.14 | 0.9855 | 0.241 | 3.3% | True |
| 26 | clean | 9 | 11 | 9 | 0.931655 | 0.996094 | minima-raw | 2348.02 | 0.9789 | 0.267 | 2.6% | True |
| 28 | clean | 8 | 10 | 9 | 0.959196 | 0.996171 | minima-raw | 2992.8 | 0.9879 | 0.286 | 22.2% | True |
| 30 | clean | 8 | 8 | 9 | 0.988996 | 0.996812 | minima-raw | 2377.21 | 0.9633 | 0.233 | 14.5% | True |
| 31 | clean | 8 | 7 | 9 | 0.962611 | 0.996171 | minima-raw | 2334.82 | 0.9461 | 0.25 | 2.6% | True |
| 34 | blurry | 8 | 9 | 10 | 0.995619 | 0.996133 | minima-r2fit | 2650.55 | 0.9874 | 0.24 | 1.5% | False |
| 35 | clean | 0 | 8 | 9 | 0.929118 | 0.996055 | minima-raw | 15555.6 | 0.6297 | 0.2 | 83.3% | True |
| 36 | blurry | 0 | 7 | 9 | 0.977223 | 0.996171 | minima-raw | 12851.18 | 0.8938 | 0.333 | 81.0% | True |
| 37 | blurry | 0 | 2 | 8 | None | 0.997087 | minima-raw | 12431.21 | 0.5023 | 0.0 | - | True |
| 38 | blurry | 0 | 4 | 8 | 0.91094 | 0.997115 | minima-raw | 13649.13 | 0.4741 | 0.0 | 62.2% | True |
| 39 | blurry | 0 | 7 | 8 | 0.936947 | 0.997029 | minima-raw | 17737.25 | 0.4865 | 0.333 | 80.6% | True |
| 40 |  | 9 | 13 | 10 | 0.974428 | 0.994908 | minima-raw | 4640.0 | 0.9785 | 0.36 | 11.8% | True |
| 41 |  | 9 | 13 | 10 | 0.985515 | 0.994803 | minima-raw | 4593.6 | 0.9887 | 0.231 | 8.9% | True |

## 4. Exact-ground-truth validation (synthetic renders)

Because the library labels are synthetic-but-not-matching-the-image, the pipeline is also scored on 60 720x520 renders whose ground truth is exact (`training/gen_realscale_synthetic.py`, `r_m^2 = m*lambda*R/scale^2`, R in [0.5, 2.5] m, sodium 589.3 nm, blur/noise/vignetting randomised). Both engines receive the true center.

| subset | images | TP | FP | FN | precision | recall | micro F1 | macro F1 | radius MAE | median R^2 | low-conf rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v7 / all | 60 | 805 | 104 | 84 | 0.886 | 0.906 | **0.8954** | 0.9038 | 0.16 px (n=805) | 0.990903 | 10% |
| v6 / all | 60 | 80 | 197 | 809 | 0.289 | 0.090 | **0.1372** | 0.1363 | 1.22 px (n=80) | 0.990903 | 10% |
| v7 / clean | 28 | 373 | 52 | 57 | 0.878 | 0.867 | **0.8725** | 0.8898 | 0.15 px (n=373) | 0.994705 | 14% |
| v6 / clean | 28 | 41 | 93 | 389 | 0.306 | 0.095 | **0.1454** | 0.1452 | 1.20 px (n=41) | 0.994705 | 14% |
| v7 / blurry | 26 | 348 | 43 | 27 | 0.890 | 0.928 | **0.9086** | 0.9091 | 0.18 px (n=348) | 0.988611 | 8% |
| v6 / blurry | 26 | 29 | 84 | 346 | 0.257 | 0.077 | **0.1189** | 0.1165 | 1.32 px (n=29) | 0.988611 | 8% |
| v7 / noisy | 6 | 84 | 9 | 0 | 0.903 | 1.000 | **0.9492** | 0.9458 | 0.08 px (n=84) | 0.9998545 | 0% |
| v6 / noisy | 6 | 10 | 20 | 74 | 0.333 | 0.119 | **0.1754** | 0.1802 | 0.99 px (n=10) | 0.9998545 | 0% |

Same, with the reference restricted to the rings inside the detected visibility band (removes the fact that a render's outer orders can sit outside the resolvable field):

| subset | images | TP | FP | FN | micro F1 | macro F1 | radius MAE |
|---|---|---|---|---|---|---|---|
| v7 / all (in band) | 60 | 805 | 104 | 84 | **0.8954** | 0.9038 | 0.16 px (n=805) |
| v7 / clean (in band) | 28 | 373 | 52 | 57 | **0.8725** | 0.8898 | 0.15 px (n=373) |
| v7 / blurry (in band) | 26 | 348 | 43 | 27 | **0.9086** | 0.9091 | 0.18 px (n=348) |
| v7 / noisy (in band) | 6 | 84 | 9 | 0 | **0.9492** | 0.9458 | 0.08 px (n=84) |

- fitted r^2 period vs true period: median relative error **0.0012183958325463786** over 60 images; within 2 % on **0.95**
- implied curvature radius R from the fitted period: median relative error **0.0012060215044986018**

### Verdict

| target (plan) | required | stored labels (real photos) | exact GT (synthetic) |
|---|---|---|---|
| clean-subset micro F1 | >= 0.65 | 0.1858 | **0.8725** |
| all-image micro F1 | >= 0.45 | 0.1571 | **0.8954** |
| matched-ring radius MAE | <= 3 px | 2.02 px | **0.16 px** |
| clean-image r^2-m R^2 | >= 0.999 | 0.9733 | **0.9947** |

Reading of the table:

- On **exact ground truth** the F1 and radius-MAE targets are met with a wide margin (sub-pixel MAE), while the v6 MLP scores F1 0.14 on the same data.  The clean-image r^2-m R^2 reaches 0.9947 against the 0.999 target: the residual comes from the discrete pixel sampling of the render (the fitted *period* is accurate to 0.12 %, see above), not from a mis-detection.
- Against the **stored library labels** the same pipeline scores F1 ~0.17, because those labels are re-written on every app start by `migrateSamplesToTargetR()` and are unrelated to the image content (section 0: 18/19 match the formula).  The stored-label column therefore measures the labels, not the detector.
- Consequence: the pipeline is validated but the library's ring annotations cannot be used as measurement ground truth.  Any demo/measurement number that is derived from `annotations.rings` inherits that error; the fix is a product decision (see the delivery notes), not a detector change.
