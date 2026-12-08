"""
Newton's Ring — classical CV ring-detection pipeline (v7)
=========================================================
Replaces the v6 radial-profile MLP for ring localisation. The v6 quality /
center models are untouched; the ring MLP stays available as ``legacy``.

Pipeline (all in grayscale, numpy + OpenCV only):

  1. grayscale decode (uint8)
  2. center        : intensity centroid  ->  angular-consistency refinement
                     (``server_models.refine_center``; real-image MAE ~0.8 px)
  3. ROI           : circular domain mask; outer boundary tightened from a
                     first-pass radial profile to "ring band edge + margin",
                     so background speckle outside the fringe field is masked
  4. background    : ``medianBlur(k=31)`` illumination estimate, flat-field
                     corrected  ->  ``gray - background + mean``
  5. CLAHE         : ``clipLimit=2.0, tileGridSize=(8, 8)``
  6. OTSU          : binarise inside the ROI mask; falls back to
                     ``adaptiveThreshold(GAUSSIAN, 51, -10)`` when the Otsu
                     foreground fraction degenerates (> 90 % or < 5 %)
  7. polar profile : deterministic bilinear polar unwrap (radial x 360 angles)
                     on the corrected + CLAHE image, angle-averaged over *valid*
                     pixels only
  8. minima        : adaptive prominence criterion
                     ``prominence >= max(6 gray, 2.5 * local noise sigma)``,
                     minimum separation 10 px, parabolic sub-pixel refinement
  9. r^2 - m check : the physical prior  r_m^2 proportional to m  (Newton's
                     rings) is fitted least-squares; the single worst outlier
                     is removed greedily while it improves R^2 (max 30 %),
                     final R^2 < 0.995 flags the result ``low_confidence``
 10. stages        : ROI overlay / Otsu / polar unwrap / profile-with-peaks
                     rendered as base64 PNG for the front end

Public entry point::

    analyze_rings(gray_uint8, cx=None, cy=None, with_stages=True) -> dict

The returned dict only *adds* keys; existing front-end fields are unchanged.
"""

from __future__ import annotations

import base64
import math

import cv2
import numpy as np

# ── Tunables (single place, so the eval script can sweep them) ────────────
DEFAULTS = dict(
    # 4. background correction
    bg_median_ksize=31,
    # 5. CLAHE
    clahe_clip=2.0,
    clahe_grid=(8, 8),
    # 6. OTSU / adaptive fallback
    otsu_degenerate_hi=0.90,
    otsu_degenerate_lo=0.05,
    adaptive_block=51,
    adaptive_c=-10.0,
    # 7. polar profile
    n_angles=360,
    profile_smooth=5,
    # 8. peak detection
    min_ring_sep=10.0,
    min_prominence_abs=6.0,
    prominence_noise_k=3.0,
    noise_median_k=5,
    noise_window=61,
    highpass_window=41,
    # 9. r^2-m consistency
    r2_target=0.995,
    max_outlier_fraction=0.30,
    # r^2-domain periodogram (Newton's-rings model fit)
    u_step=8.0,
    u_period_min=1500.0,
    u_period_max=20000.0,
    u_period_peaks=6,
    n_sectors=8,
    phase_candidates=240,
    verify_abs_depth=4.0,
    verify_z=1.5,
    verify_half_width=True,
    # ROI
    roi_margin_px=20.0,
    roi_min_valid_fraction=0.55,
    roi_min_radius=40,
    # visibility reporting / fringe-band detection
    visibility_window=61,
    visibility_frac=0.06,
    visibility_min_run=8,
    prominence_amp_fraction=0.30,
    min_orders=3,
    period_min_strength=3.0,
    min_coherence=0.55,
    min_verified_fraction=0.75,
)

# Ring-order colours used by the stage renderings (BGR)
_OVERLAY_RING_COLOR = (0, 215, 255)   # amber
_OVERLAY_ROI_COLOR = (0, 255, 0)      # green
_OVERLAY_CENTER_COLOR = (0, 0, 255)   # red


# ─────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────
def _to_uint8(gray) -> np.ndarray:
    """Accept float [0,1], float [0,255] or uint8 and return uint8."""
    a = np.asarray(gray)
    if a.dtype == np.uint8:
        return a
    a = a.astype(np.float32)
    if a.size and a.max() <= 1.0 + 1e-6:
        a = a * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def _png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    kernel = np.ones(int(k), dtype=np.float32) / float(k)
    return np.convolve(x, kernel, mode="same")


def _rolling_stat(x: np.ndarray, k: int, fn) -> np.ndarray:
    """Rolling statistic over a centred window (edge-padded)."""
    k = int(k) | 1
    pad = k // 2
    padded = np.pad(np.asarray(x, dtype=np.float32), pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return fn(windows, axis=-1).astype(np.float32)


def _median1d(x: np.ndarray, k: int) -> np.ndarray:
    """1-D median filter (edge padded)."""
    k = int(k) | 1
    pad = k // 2
    padded = np.pad(np.asarray(x, dtype=np.float32), pad, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, k), axis=-1).astype(np.float32)


def _noise_sigma(profile: np.ndarray, cfg: dict) -> np.ndarray:
    """Local pixel-level noise scale.

    A short median filter removes sample-to-sample noise but keeps interference
    fringes (their local period is tens of pixels), so the residual measures the
    noise floor rather than the fringe contrast.
    """
    p = np.asarray(profile, dtype=np.float32)
    resid = np.nan_to_num(p - _median1d(p, cfg["noise_median_k"]), copy=False)
    resid = np.clip(resid.astype(np.float32), -255.0, 255.0)
    return _rolling_stat(resid * resid, cfg["noise_window"], np.mean) ** 0.5


# ─────────────────────────────────────────────────────────────────────────
# step 3 — circular ROI
# ─────────────────────────────────────────────────────────────────────────
def valid_angle_fraction(h: int, w: int, cx: float, cy: float, r: np.ndarray) -> np.ndarray:
    """Fraction of the 360 sampled angles whose pixel at radius ``r`` is inside."""
    n = 360
    th = np.radians(np.arange(n, dtype=np.float32) * (360.0 / n))
    ca, sa = np.cos(th), np.sin(th)
    x = np.rint(cx + np.outer(r, ca)).astype(np.int32)
    y = np.rint(cy + np.outer(r, sa)).astype(np.int32)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return inside.mean(axis=1)


def fringe_amplitude(profile: np.ndarray, cfg: dict) -> np.ndarray:
    """Local oscillation amplitude of the radial profile (p90 - p10 of the
    high-passed signal inside a sliding window).  This is the quantity that
    decides where interference fringes are actually resolvable."""
    p = np.asarray(profile, dtype=np.float32).copy()
    finite = np.isfinite(p)
    if not finite.any():
        return np.zeros_like(p)
    p[~finite] = float(np.nanmean(p))
    hp = p - _smooth(p, cfg["highpass_window"])
    hi = _rolling_stat(hp, cfg["visibility_window"],
                       lambda w, axis: np.percentile(w, 90, axis=axis))
    lo = _rolling_stat(hp, cfg["visibility_window"],
                       lambda w, axis: np.percentile(w, 10, axis=axis))
    return np.maximum(hi - lo, 0.0)


def ring_band(profile: np.ndarray, radii: np.ndarray, cfg: dict):
    """Inner / outer radius of the resolvable fringe field.

    The band is the widest interval in which the local fringe amplitude stays
    above ``visibility_frac`` of its peak value; a run of ``min_run`` samples
    is required so that an isolated noisy sample cannot extend the band.
    Returns ``(r_in, r_out, amp)``.
    """
    amp = fringe_amplitude(profile, cfg)
    if amp.size == 0:
        return float(radii[0]), float(radii[-1]), amp
    peak = float(np.percentile(amp, 95))
    if peak <= 1e-6:
        return float(radii[0]), float(radii[-1]), amp
    need = max(cfg["visibility_frac"] * peak, 1.0)
    good = amp >= need
    min_run = max(4, int(cfg.get("visibility_min_run", 8)))

    def sustained_from(start, step):
        """Last index (walking ``step``) whose trailing run is >= min_run."""
        idx = start
        i = start
        run = 0
        while 0 <= i < len(good):
            if good[i]:
                run += 1
                if run >= min_run:
                    idx = i
            else:
                run = 0
            i += step
        return idx

    r_in = float(radii[sustained_from(0, 1)])
    r_out = float(radii[sustained_from(len(good) - 1, -1)])
    if r_out <= r_in:
        r_in, r_out = float(radii[0]), float(radii[-1])
    return r_in, r_out, amp


# ─────────────────────────────────────────────────────────────────────────
# step 4-6 — enhancement and binarisation
# ─────────────────────────────────────────────────────────────────────────
def background_correct(gray: np.ndarray, ksize: int = 31) -> np.ndarray:
    """Flat-field: subtract a median-blurred illumination estimate, keep the mean."""
    bg = cv2.medianBlur(gray, int(ksize) | 1)
    out = gray.astype(np.float32) - bg.astype(np.float32) + float(bg.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_clahe(img: np.ndarray, clip: float = 2.0, grid=(8, 8)) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid[0]), int(grid[1]))).apply(img)


def otsu_binary(img: np.ndarray, mask: np.ndarray | None, cfg: dict):
    """Otsu inside ``mask``; returns (binary, threshold, mode)."""
    src = img
    if mask is not None:
        vals = img[mask > 0]
        if vals.size < 32:
            mask = None
    if mask is not None:
        thr, binv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binv = cv2.bitwise_and(binv, binv, mask=mask)
        fg = float((binv > 0).sum()) / float(max(1, (mask > 0).sum()))
    else:
        thr, binv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = float((binv > 0).mean())
    if fg > cfg["otsu_degenerate_hi"] or fg < cfg["otsu_degenerate_lo"]:
        adaptive = cv2.adaptiveThreshold(
            src, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            int(cfg["adaptive_block"]) | 1, float(cfg["adaptive_c"]))
        if mask is not None:
            adaptive = cv2.bitwise_and(adaptive, adaptive, mask=mask)
        return adaptive, float(thr), "adaptive-fallback"
    return binv, float(thr), "otsu"


# ─────────────────────────────────────────────────────────────────────────
# step 7 — polar radial profile (valid-pixel masked mean)
# ─────────────────────────────────────────────────────────────────────────
def polar_profile(img: np.ndarray, cx: float, cy: float, r_max: int, n_angles: int = 360):
    """Angle-averaged radial profile + validity fraction.

    Returns ``(radii, profile, frac, polar_img)``; ``polar_img`` has shape
    ``(n_angles, r_max)`` with NaNs outside the image.

    The sampling is done with an explicit bilinear interpolation in numpy
    instead of ``cv2.warpPolar``: OpenCV's implementation is not bit-reproducible
    across calls (identical inputs can return a slightly different polar image),
    which made the ring count of otherwise identical analyses flicker.  The
    exact integer-arithmetic validity mask also avoids the coverage-threshold
    flicker of the ``warpPolar(ones)`` trick.
    """
    r_max = int(max(2, r_max))
    n_angles = int(max(1, n_angles))
    radii = np.arange(r_max, dtype=np.float32)
    th = np.radians(np.arange(n_angles, dtype=np.float32) * (360.0 / n_angles))
    cos_t = np.cos(th)
    sin_t = np.sin(th)

    # (r_max, n_angles) sampling grid, bilinear weights in float64 for stability
    xs = (float(cx) + np.outer(radii.astype(np.float64), cos_t.astype(np.float64)))
    ys = (float(cy) + np.outer(radii.astype(np.float64), sin_t.astype(np.float64)))
    h, w = img.shape
    x0 = np.floor(xs)
    y0 = np.floor(ys)
    fx = xs - x0
    fy = ys - y0
    x0i = x0.astype(np.int64)
    y0i = y0.astype(np.int64)
    inside = (x0i >= 0) & (x0i <= w - 2) & (y0i >= 0) & (y0i <= h - 2)
    xc = np.clip(x0i, 0, w - 2)
    yc = np.clip(y0i, 0, h - 2)
    src = img.astype(np.float32)
    v00 = src[yc, xc]
    v01 = src[yc, xc + 1]
    v10 = src[yc + 1, xc]
    v11 = src[yc + 1, xc + 1]
    fxf = fx.astype(np.float32)
    fyf = fy.astype(np.float32)
    vals = (v00 * (1.0 - fxf) * (1.0 - fyf) + v01 * fxf * (1.0 - fyf)
            + v10 * (1.0 - fxf) * fyf + v11 * fxf * fyf)
    pol = np.where(inside, vals, np.nan).T                      # (n_angles, r_max)

    finite = np.isfinite(pol)
    cnt = finite.sum(axis=0)
    tot = np.where(finite, pol, 0.0).sum(axis=0, dtype=np.float64)
    prof = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan).astype(np.float32)
    frac = cnt.astype(np.float32) / float(n_angles)
    return radii, prof, frac, pol


# ─────────────────────────────────────────────────────────────────────────
# step 8 — adaptive minima detection with sub-pixel refinement
# ─────────────────────────────────────────────────────────────────────────
def find_ring_minima(radii: np.ndarray, profile: np.ndarray, cfg: dict,
                     band: tuple | None = None):
    """Detect dark-ring minima on the radial profile.

    A candidate is a local minimum of the smoothed profile whose prominence
    exceeds all three of

    * ``min_prominence_abs``      — absolute gray-level floor,
    * ``prominence_noise_k * sigma`` — local high-pass noise scale,
    * ``prominence_amp_fraction * amp`` — a fraction of the local fringe
      peak-to-peak amplitude, so a real fringe must actually dip.

    ``band`` optionally restricts the search to ``(r_in, r_out)``.  Positions
    are refined by a parabola through the three samples around the minimum.
    """
    p = np.asarray(profile, dtype=np.float32).copy()
    finite = np.isfinite(p)
    if finite.sum() < 16:
        return []
    p[~finite] = float(np.nanmean(p))

    sm = _smooth(p, cfg["profile_smooth"])
    sigma = _noise_sigma(sm, cfg)
    amp = fringe_amplitude(sm, cfg)

    n = len(sm)
    win = int(round(cfg["min_ring_sep"] * 1.5))
    r_lo = band[0] if band else float(radii[0])
    r_hi = band[1] if band else float(radii[-1])
    out = []
    last_r = -1e9
    for i in range(2, n - 2):
        r = float(radii[i])
        if r < r_lo or r > r_hi:
            continue
        if not (sm[i] < sm[i - 1] and sm[i] <= sm[i + 1]):
            continue
        if not (sm[i] <= sm[i - 2] and sm[i] <= sm[i + 2]):
            continue
        lo, hi = max(0, i - win), min(n, i + win + 1)
        prom = float(np.max(sm[lo:hi]) - sm[i])
        need = max(cfg["min_prominence_abs"],
                   cfg["prominence_noise_k"] * float(sigma[i]),
                   cfg["prominence_amp_fraction"] * float(amp[i]))
        if prom < need:
            continue
        r = float(radii[i])
        if r - last_r < cfg["min_ring_sep"]:
            if out and sm[i] < out[-1]["_value"]:
                out[-1] = _ring_entry(radii, sm, sigma, i, prom)
                last_r = r
            continue
        out.append(_ring_entry(radii, sm, sigma, i, prom))
        last_r = r
    for r in out:
        r.pop("_value", None)
    return out


def _ring_entry(radii, sm, sigma, i, prom):
    """Sub-pixel minimum via a parabola through (i-1, i, i+1)."""
    y0, y1, y2 = float(sm[i - 1]), float(sm[i]), float(sm[i + 1])
    denom = (y0 - 2.0 * y1 + y2)
    delta = 0.0
    if abs(denom) > 1e-9:
        delta = 0.5 * (y0 - y2) / denom
        delta = float(np.clip(delta, -1.0, 1.0))
    step = float(radii[1] - radii[0]) if len(radii) > 1 else 1.0
    r_sub = float(radii[i]) + delta * step
    noise = max(float(sigma[i]), 1e-6)
    confidence = float(np.clip(prom / (prom + 3.0 * noise), 0.0, 1.0))
    return {
        "radius_px": round(r_sub, 3),
        "radius_px_integer": int(round(radii[i])),
        "prominence": round(prom, 3),
        "noise_sigma": round(noise, 3),
        "confidence": round(confidence, 4),
        "_value": float(sm[i]),
    }


# ─────────────────────────────────────────────────────────────────────────
# step 9 — r^2 proportional-to-m consistency check (calibration free)
# ─────────────────────────────────────────────────────────────────────────
def r2_consistency(rings, cfg: dict):
    """Fit r_m^2 = a * m + b, greedily dropping the worst outlier.

    The physical prior of Newton's rings is ``r_m^2 = m * lambda * R / scale``,
    so a *calibration-free* linearity check on ``r_m^2`` versus the ring order
    is a strong, image-independent validator of a detection.
    """
    rec = {"n_in": len(rings), "n_used": 0, "n_rejected": 0, "slope": None,
           "intercept": None, "r_squared": None, "rejected_orders": [],
           "residual_rmse_px2": None, "ok": False}
    if len(rings) < 3:
        return rec, list(rings)

    keep = list(range(len(rings)))
    order = list(range(1, len(rings) + 1))

    def fit(idx):
        r = np.array([rings[i]["radius_px"] for i in idx], dtype=np.float64)
        m = np.array(order[: len(rings)])[idx].astype(np.float64)
        A = np.vstack([m, np.ones(len(m))]).T
        (a, b), *_ = np.linalg.lstsq(A, r ** 2, rcond=None)
        pred = a * m + b
        ss_res = float(((r ** 2 - pred) ** 2).sum())
        ss_tot = float(((r ** 2 - (r ** 2).mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        return a, b, r2, r ** 2 - pred

    a, b, r2, resid = fit(keep)
    max_drop = int(cfg["max_outlier_fraction"] * len(rings))
    dropped = 0
    while dropped < max_drop and len(keep) > 3:
        # robust scale of the residuals, and a physical tolerance: a detection
        # more than ~40 % of one order away from the r^2-m law is not a ring
        sigma_r = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        tol = max(0.40 * abs(a), 4.0 * sigma_r)
        j = int(np.argmax(np.abs(resid)))
        if abs(resid[j]) <= tol:
            break
        trial = [k for k in keep if k != keep[j]]
        ta, tb, tr2, tresid = fit(trial)
        if tr2 < r2 - 1e-9:
            break
        rec["rejected_orders"].append(order[: len(rings)][keep[j]])
        keep = trial
        a, b, r2, resid = ta, tb, tr2, tresid
        dropped += 1

    r = np.array([rings[i]["radius_px"] for i in keep], dtype=np.float64)
    rec.update(
        n_used=len(keep),
        n_rejected=len(rec["rejected_orders"]),
        slope=round(float(a), 4),
        intercept=round(float(b), 3),
        r_squared=round(float(r2), 6),
        residual_rmse_px2=round(float(np.sqrt((resid ** 2).mean())), 3),
        r1_model_px=round(float(math.sqrt(max(a + b, 0.0))), 3),
        ok=bool(r2 >= cfg["r2_target"] and len(keep) >= 3),
    )
    return rec, [rings[i] for i in keep]


# ─────────────────────────────────────────────────────────────────────────
# stage 8b/9 — Newton's-rings model fit in the r^2 domain
#
# Newton's rings obey  r_m^2 = m * lambda * R / scale  =  m * Delta  (m = 0, 1, 2, ...),
# so in the variable  u = r^2  the fringe pattern is *periodic* with a single
# unknown period ``Delta``.  Detecting this period is far more robust than
# picking individual extrema (spurious structure such as constant-r-spacing
# artefacts is a *chirp* in u and therefore does not accumulate), and the
# period is exactly the calibration-free physical prior the plan calls for.
# ─────────────────────────────────────────────────────────────────────────
def _fill_finite(p: np.ndarray) -> np.ndarray:
    q = np.asarray(p, dtype=np.float32).copy()
    finite = np.isfinite(q)
    if finite.any():
        q[~finite] = float(np.mean(q[finite]))
    else:
        q[:] = 0.0
    return q


def _col_nanmean(blk: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    """Column-wise mean that ignores NaNs and interpolates all-NaN columns."""
    blk = np.asarray(blk, dtype=np.float64)
    valid = np.isfinite(blk)
    cnt = valid.sum(axis=0)
    vals = np.where(valid, blk, 0.0).sum(axis=0)
    m = np.where(cnt > 0, vals / np.maximum(cnt, 1), np.nan)
    bad = cnt == 0
    if bad.any() and int((~bad).sum()) >= 2:
        idx = np.arange(m.size)
        m[bad] = np.interp(idx[bad], idx[~bad], m[~bad])
    elif bad.any():
        m[bad] = float(fallback)
    return m.astype(np.float32)


def r2_periodogram(radii: np.ndarray, profile: np.ndarray, cfg: dict,
                   r_lo: float, r_hi: float, polar_img: np.ndarray | None = None,
                   r_offset: float = 0.0):
    """Rank candidate r^2-domain periods ``Delta`` (Newton's-rings model).

    Newton's rings are periodic in ``u = r^2``; interference fringes are
    *circularly symmetric*, so the same period must appear in every angular
    sector, whereas resampling / compression artefacts tend to be localised to
    some sectors.  The detection statistic is therefore the **median across
    angular sectors** of the periodogram, which keeps the circularly coherent
    signal and suppresses sector-localised structure.

    ``polar_img`` is the ``(n_angles, n_radii)`` polar unwrap used to build the
    sector profiles; when omitted a single global sector is used.

    Returns a list of candidate dicts sorted by ``score`` (each with ``delta``
    px^2, ``phase`` px^2 of the first dark ring, ``strength``, ``coherence``).
    """
    du = float(cfg["u_step"])
    u_lo, u_hi = float(r_lo) ** 2, float(r_hi) ** 2
    if not np.isfinite([u_lo, u_hi]).all() or u_hi - u_lo < 64 * du:
        return []
    u = np.arange(u_lo, u_hi, du)
    if u.size < 128:
        return []

    radius_axis = np.arange(len(profile), dtype=np.float32) + float(r_offset)

    def prep(sig):
        q = np.interp(np.sqrt(u), radius_axis, _fill_finite(sig))
        win = int(round(2.5 * cfg["u_period_max"] / du)) | 1
        win = min(win, max(9, (q.size // 3) | 1))
        return (q - _smooth(q, win)) * np.hanning(q.size)

    signals = []
    n_sectors = 1
    if polar_img is not None and polar_img.shape[0] >= 4:
        n_sectors = int(cfg["n_sectors"])
        n_sectors = max(1, min(n_sectors, polar_img.shape[0] // 4))
        step = polar_img.shape[0] // n_sectors
        for s in range(n_sectors):
            signals.append(prep(_col_nanmean(polar_img[s * step:(s + 1) * step])))
    signals.append(prep(profile))
    Q = np.vstack(signals)                      # (n_signals, n_u)
    p = _fill_finite(profile)
    q_global = Q[-1]

    # coarse periods from the FFT of the angle-averaged signal
    F = np.abs(np.fft.rfft(q_global))
    freqs = np.fft.rfftfreq(q_global.size, d=du)
    with np.errstate(divide="ignore"):
        periods = np.where(freqs > 0, 1.0 / np.maximum(freqs, 1e-12), np.inf)
    sel = (periods >= cfg["u_period_min"]) & (periods <= cfg["u_period_max"])
    if not sel.any():
        return []
    band = np.where(sel, F, -1.0)
    n_peaks = int(cfg["u_period_peaks"])
    order = np.argsort(band)[::-1][:n_peaks]
    med_band = float(np.median(F[sel]))

    def score(per):
        """Median-across-sector magnitude and cross-sector phase coherence."""
        z = np.exp(-2j * np.pi * u / per)
        c = Q @ z
        mags = np.abs(c[:n_sectors]) if n_sectors > 1 else np.abs(c[:1])
        med = float(np.median(mags))
        if n_sectors > 1:
            coh = float(np.abs(c[: n_sectors].sum()) / max(1e-9, mags.sum()))
        else:
            coh = 1.0
        return med, coh

    cands = []
    for i0 in order:
        coarse = float(periods[i0])
        grid = np.linspace(coarse * 0.90, coarse * 1.10, 61)
        best = None
        for per in grid:
            med, coh = score(per)
            sc = med * (0.5 + 0.5 * coh)
            if best is None or sc > best[0]:
                best = (sc, float(per), med, coh)
        sc, delta, med, coh = best
        if any(abs(delta - c["delta"]) <= 0.05 * delta for c in cands):
            continue
        cands.append({"delta": delta, "score": sc, "median_mag": med,
                      "coherence": coh, "strength": med / max(med_band, 1e-9)})

    # phase per candidate: dark rings sit at u = phase + k * delta.  The phase
    # is chosen by *contrast* (bright rings between the predicted dark rings
    # minus the predicted dark rings themselves), which is immune to the smooth
    # illumination slope that biases a plain "darkest" objective.
    n_ph = int(cfg["phase_candidates"])
    out = []
    for c in cands:
        delta = c["delta"]
        best_ph = None
        for ph in np.linspace(0.0, delta, n_ph, endpoint=False):
            uu = np.arange(ph, u_hi, delta)
            uu = uu[uu >= u_lo]
            if uu.size < 2:
                continue
            vals = np.interp(np.sqrt(uu), radius_axis, p)
            anti = np.interp(np.sqrt(np.clip(uu + 0.5 * delta, 0.0, u_hi)), radius_axis, p)
            contrast = float(np.mean(anti) - np.mean(vals))
            dark = float(np.mean(vals))
            if best_ph is None or contrast > best_ph[0]:
                best_ph = (contrast, float(ph), dark)
        ph = best_ph[1] if best_ph else 0.0
        out.append({
            "delta": round(float(delta), 2),
            "phase": round(float(ph), 2),
            "contrast": round(float(best_ph[0]), 3) if best_ph else None,
            "score": round(float(c["score"]), 2),
            "strength": round(float(c["strength"]), 3),
            "coherence": round(float(c["coherence"]), 4),
            "n_sectors": int(n_sectors),
            "n_u": int(u.size),
            "n_orders_in_band": int(max(0.0, (u_hi - ph) // delta)),
        })
    return out


def verify_series(radii: np.ndarray, profile: np.ndarray, series: dict, cfg: dict,
                  r_lo: float, r_hi: float):
    """Matched-filter verification of the r^2-periodic ring model.

    For every predicted dark ring the profile is averaged over a window
    centred on the prediction (``in``) and over the two equal windows shifted
    by half a period, i.e. centred on the neighbouring bright rings (``anti``).
    A ring is accepted when ``anti - in`` exceeds both an absolute floor and
    ``verify_z`` times the local noise scale, which is exactly the statement
    "there is a resolvable dark fringe here".

    Returns ``(accepted_rings, n_predicted, n_resolvable)`` so the caller can require the
    model to explain essentially *all* the dark rings that the image can resolve.
    Predicted rings that fall outside the resolvable fringe band (where the
    local fringe amplitude is below the visibility floor) are not counted: an
    image that only resolves the first few orders must not be penalised for the
    orders it cannot show.
    """
    delta = float(series["delta"])
    phase = float(series["phase"])
    p = _fill_finite(profile)
    sm = _smooth(p, cfg["profile_smooth"])
    sigma = _noise_sigma(sm, cfg)
    amp = fringe_amplitude(sm, cfg)
    peak_amp = float(np.percentile(amp, 95)) if amp.size else 0.0
    amp_floor = max(cfg["visibility_frac"] * peak_amp, 1.0)
    resolvable = amp >= amp_floor
    out = []
    u = phase
    order = 0
    n_pred = 0
    while True:
        r = math.sqrt(u)
        u_next = u + delta
        if r > r_hi:
            break
        if r >= r_lo:
            i = int(np.clip(np.searchsorted(radii, r), 0, len(sigma) - 1))
            if resolvable[i]:
                n_pred += 1
                dr = delta / (2.0 * max(r, 1.0))       # radial period at this r
                half = max(2.0, min(dr / 6.0, cfg["min_ring_sep"] * 0.5))
                def mean_at(rc):
                    lo = np.searchsorted(radii, rc - half)
                    hi = np.searchsorted(radii, rc + half)
                    if hi <= lo:
                        return np.nan
                    return float(np.mean(sm[lo:hi]))
                v_in = mean_at(r)
                v_a1, v_a2 = mean_at(r - 0.5 * dr), mean_at(r + 0.5 * dr)
                cands = [v for v in (v_a1, v_a2) if np.isfinite(v)]
                v_anti = float(np.mean(cands)) if cands else np.nan
                depth = v_anti - v_in
                z = depth / max(float(sigma[i]), 1e-6)
                if np.isfinite(depth) and depth >= cfg["verify_abs_depth"] and z >= cfg["verify_z"]:
                    out.append({
                        "radius_px": round(float(r), 3),
                        "order": int(order),
                        "depth": round(float(depth), 3),
                        "z": round(float(z), 3),
                        "confidence": round(float(np.clip(depth / (depth + 3.0 * max(float(sigma[i]), 1e-6)), 0.0, 1.0)), 4),
                    })
        order += 1
        u = u_next
    return out, n_pred, int(resolvable.sum())


def match_candidates(series_rings, candidates, tol=3.0):
    """How many raw minima candidates are explained by the fitted model."""
    if not series_rings:
        return 0, []
    offs = []
    hits = 0
    cr = [c["radius_px"] for c in candidates]
    for r in series_rings:
        if not cr:
            break
        d = [abs(x - r["radius_px"]) for x in cr]
        j = int(np.argmin(d))
        offs.append(round(float(d[j]), 2))
        if d[j] <= tol:
            hits += 1
    return hits, offs


# ─────────────────────────────────────────────────────────────────────────
# stage renderings
# ─────────────────────────────────────────────────────────────────────────
def _stage_roi(gray, cx, cy, r_outer, rings) -> np.ndarray:
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(vis, (int(round(cx)), int(round(cy))), int(round(r_outer)), _OVERLAY_ROI_COLOR, 2)
    for r in rings:
        cv2.circle(vis, (int(round(cx)), int(round(cy))),
                   int(round(r["radius_px"])), _OVERLAY_RING_COLOR, 1)
    cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), _OVERLAY_CENTER_COLOR,
                   cv2.MARKER_CROSS, 18, 2)
    return vis


def _stage_otsu(binary, cx, cy) -> np.ndarray:
    vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), _OVERLAY_CENTER_COLOR,
                   cv2.MARKER_CROSS, 18, 2)
    return vis


def _stage_polar(polar01: np.ndarray) -> np.ndarray:
    img = np.nan_to_num(np.clip(polar01, 0, 255), nan=0.0).astype(np.uint8)
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)  # radius grows downwards
    if img.shape[1] > 1200:
        s = 1200.0 / img.shape[1]
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _stage_profile(radii, profile, rings, r_max, height=260) -> np.ndarray:
    """Line plot of the radial profile with detected minima marked."""
    W = 900
    H = height
    canvas = np.full((H, W, 3), 255, np.uint8)
    p = np.asarray(profile, dtype=np.float32).copy()
    finite = np.isfinite(p)
    if finite.sum() < 2:
        return canvas
    p[~finite] = float(np.nanmean(p))
    lo, hi = float(p.min()), float(p.max())
    if hi - lo < 1e-6:
        hi = lo + 1.0
    pad = 26
    xs = np.linspace(pad, W - pad, len(p))
    ys = H - pad - (p - lo) / (hi - lo) * (H - 2 * pad)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    cv2.polylines(canvas, [pts], False, (60, 60, 60), 1, cv2.LINE_AA)
    for r in rings:
        x = pad + r["radius_px"] / max(1e-6, r_max) * (W - 2 * pad)
        cv2.line(canvas, (int(x), pad), (int(x), H - pad), (0, 160, 255), 1, cv2.LINE_AA)
        cv2.circle(canvas, (int(x), int(np.interp(r["radius_px"], radii, ys))), 3,
                   (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, "radius (px) ->", (pad, H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"gray [{lo:.0f}, {hi:.0f}]", (W - 170, pad - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


# ─────────────────────────────────────────────────────────────────────────
# main entry point
# ─────────────────────────────────────────────────────────────────────────
def analyze_rings(gray, cx=None, cy=None, with_stages=True, config=None, mask_narrow=True):
    """Run the v7 classical ring pipeline.

    Parameters
    ----------
    gray : uint8 / float ndarray
        Grayscale image.
    cx, cy : float, optional
        Center.  When omitted the intensity centroid is used and refined by
        ``server_models.refine_center``.
    with_stages : bool
        Attach base64 PNG stage images (ROI / Otsu / polar / profile).
    config : dict, optional
        Overrides for :data:`DEFAULTS`.

    Returns
    -------
    dict
        ``rings`` (list of ``{radius_px, confidence, order, prominence}``),
        ``count``, ``low_confidence``, ``fit`` (r^2-m consistency),
        ``visibility``, ``profile`` and optionally ``stages``.
    """
    cfg = dict(DEFAULTS)
    if config:
        cfg.update(config)

    gray = _to_uint8(gray)
    arr01 = gray.astype(np.float32) / 255.0
    h, w = gray.shape

    # ── 2. center ────────────────────────────────────────────────────────
    center_src = "provided"
    if cx is None or cy is None:
        wv = 1.0 - arr01.mean(axis=1)
        wh = 1.0 - arr01.mean(axis=0)
        cx = float(np.average(np.arange(w), weights=wh)) if wh.sum() > 0 else w / 2.0
        cy = float(np.average(np.arange(h), weights=wv)) if wv.sum() > 0 else h / 2.0
        center_src = "centroid"
        try:                                    # optional opencv refinement
            from server_models import refine_center
            cx, cy = refine_center(arr01, cx, cy, search_range=25)
            center_src = "centroid+refined"
        except Exception:
            pass
    cx, cy = float(cx), float(cy)

    # ── geometry / ROI maximum radius ────────────────────────────────────
    r_geom = int(min(
        np.hypot(cx, cy), np.hypot(w - cx, cy),
        np.hypot(cx, h - cy), np.hypot(w - cx, h - cy))) - 2
    r_geom = max(r_geom, cfg["roi_min_radius"])
    # keep readings at >= roi_min_valid_fraction coverage
    radii_all = np.arange(2, r_geom, 1.0, dtype=np.float32)
    frac_all = valid_angle_fraction(h, w, cx, cy, radii_all)
    ok = np.where(frac_all >= cfg["roi_min_valid_fraction"])[0]
    r_geo_ok = int(radii_all[ok[-1]]) if ok.size else min(cfg["roi_min_radius"], r_geom)

    # ── first pass (raw) to find the ring band ─────────────────────────
    _, prof0, _, _ = polar_profile(gray, cx, cy, r_geo_ok, cfg["n_angles"])
    r_band_in, edge, _amp0 = ring_band(prof0, radii_all[: len(prof0)], cfg)
    r_outer = int(min(r_geo_ok, max(edge + cfg["roi_margin_px"], cfg["roi_min_radius"])))
    if not mask_narrow:
        r_outer = r_geo_ok

    # ── circular ROI mask ───────────────────────────────────────────────
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(round(cx)), int(round(cy))), r_outer, 255, -1)

    # ── 4. background correction (inside the ROI) ───────────────────────
    roi = cv2.bitwise_and(gray, gray, mask=mask)
    bg = cv2.medianBlur(roi, int(cfg["bg_median_ksize"]) | 1).astype(np.float32)
    mean_bg = float(bg[mask > 0].mean()) if (mask > 0).any() else float(gray.mean())
    corrected = np.clip(gray.astype(np.float32) - bg + mean_bg, 0, 255).astype(np.uint8)

    # ── 5. CLAHE ────────────────────────────────────────────────────────
    enhanced = apply_clahe(corrected, cfg["clahe_clip"], cfg["clahe_grid"])

    # ── 6. OTSU ─────────────────────────────────────────────────────────
    binary, thr, bmode = otsu_binary(enhanced, mask, cfg)

    # ── 7. polar radial profile on the enhanced image ───────────────────
    radii, prof, frac, polar01 = polar_profile(enhanced, cx, cy, r_outer, cfg["n_angles"])
    prof = np.where(frac >= cfg["roi_min_valid_fraction"], prof, np.nan)

    # ── 8. candidate dark-ring minima (inside the band) ─────────────────
    candidates = find_ring_minima(radii, prof, cfg)
    r_lo = max(r_band_in * 0.75, 6.0)
    r_hi = edge + cfg["roi_margin_px"] * 0.5
    candidates = [r for r in candidates if r_lo <= r["radius_px"] <= r_hi]

    # ── 8b/9. Newton's-rings model: r^2-periodic fit + matched filter ────
    series_cands = r2_periodogram(radii, prof, cfg, r_lo, r_hi, polar_img=polar01)
    modelled, chosen, used_model = [], None, False
    for s in series_cands:
        acc, n_pred, n_res = verify_series(radii, prof, s, cfg, r_lo, r_hi)
        s["orders_verified"] = len(acc)
        s["orders_predicted"] = int(n_pred)
        s["resolvable_samples"] = int(n_res)
        s["verified_fraction"] = round(len(acc) / max(1, n_pred), 3)
        s["rings"] = acc
        if (len(acc) >= cfg["min_orders"]
                and s["verified_fraction"] >= cfg["min_verified_fraction"]):
            modelled.append(s)
    if modelled:
        # prefer the model that resolves the most rings, then the most coherent
        chosen = max(modelled, key=lambda s: (s["orders_verified"], s["coherence"]))
        used_model = True
    # ── 9. r^2 - m consistency on the *independently detected* minima ───
    # The physical prior r_m^2 = m*lambda*R/scale is checked on the raw extrema
    # candidates (a genuine, calibration-free validation).  The same check
    # applied to a series that was *derived* from an r^2-periodic model would be
    # tautological, so the model path is validated separately by the matched
    # filter in ``verify_series``.
    n_before = len(candidates)
    cand_fit, cand_kept = r2_consistency(candidates, cfg)
    if cand_fit["n_rejected"]:
        cand_fit["note"] = (f"{cand_fit['n_rejected']} outlier(s) of {n_before} removed by the "
                            f"r^2-m linearity check")
    fit = cand_fit
    fit["checked_on"] = "candidate-minima (independent extrema)"

    if used_model:
        rings = chosen["rings"]
        series_source = "r2model"       # individually verified against the profile
        fit["model_validated"] = True
    elif cand_fit["ok"]:
        rings = cand_kept
        series_source = "minima-r2fit"
    else:
        rings = candidates
        series_source = "minima-raw"
    for i, r in enumerate(rings, start=1):
        r["order"] = i

    matched, candidate_offsets = match_candidates(rings, candidates)
    model_info = None
    if series_cands:
        best_s = chosen if chosen else series_cands[0]
        model_info = {
            "period_u_px2": round(float(best_s["delta"]), 2),
            "phase_u_px2": round(float(best_s["phase"]), 2),
            "strength": best_s["strength"],
            "coherence": best_s.get("coherence"),
            "n_sectors": best_s.get("n_sectors"),
            "used": bool(used_model),
            "orders_verified": best_s.get("orders_verified"),
            "orders_predicted": best_s.get("orders_predicted"),
            "verified_fraction": best_s.get("verified_fraction"),
            "candidates": [
                {k: s[k] for k in ("period_u_px2", "coherence", "strength", "orders_verified",
                                   "orders_predicted", "verified_fraction", "score")}
                for s in ({"period_u_px2": c["delta"], "coherence": c["coherence"],
                           "strength": c["strength"], "score": c["score"],
                           "orders_verified": c.get("orders_verified"),
                           "orders_predicted": c.get("orders_predicted"),
                           "verified_fraction": c.get("verified_fraction")}
                          for c in series_cands)
            ],
            "candidates_matched": int(matched),
            "candidate_offsets_px": candidate_offsets[:24],
            "implied_first_ring_px": round(math.sqrt(max(best_s["phase"], 0.0)), 2),
        }

    # ── visibility limit reporting ──────────────────────────────────────
    visibility = {
        "resolved_orders": len(rings),
        "last_ring_radius_px": rings[-1]["radius_px"] if rings else None,
        "ring_band_inner_px": round(float(r_band_in), 2),
        "ring_band_outer_px": round(float(edge), 2),
        "roi_radius_px": int(r_outer),
        "roi_valid_fraction_at_edge": round(float(frac[min(r_outer - 1, len(frac) - 1)]), 3),
    }

    result = {
        "method": ("cv-radial-v7+r2model" if used_model else "cv-radial-v7"),
        "series_source": series_source,
        "center": {"x": round(cx, 3), "y": round(cy, 3), "source": center_src},
        "roi": {"radius_px": int(r_outer), "geometric_max_px": int(r_geo_ok),
                "band_inner_px": round(float(r_band_in), 2),
                "edge_px": round(float(edge), 2)},
        "preprocessing": {
            "background_ksize": int(cfg["bg_median_ksize"]) | 1,
            "clahe": {"clip": cfg["clahe_clip"], "grid": list(cfg["clahe_grid"])},
            "binary": {"mode": bmode, "threshold": round(thr, 2)},
        },
        "profile": {
            "radius": [round(float(x), 2) for x in radii],
            "intensity": [None if not np.isfinite(v) else round(float(v), 2) for v in prof],
            "valid_fraction": [round(float(x), 3) for x in frac],
        },
        "rings": [{"radius_px": r["radius_px"], "confidence": r["confidence"],
                   "order": r["order"], "prominence": r.get("prominence"),
                   "depth": r.get("depth"), "z": r.get("z")}
                  for r in rings],
        "count": len(rings),
        "candidates": [{"radius_px": c["radius_px"], "confidence": c["confidence"],
                        "prominence": c["prominence"]} for c in candidates],
        "model": model_info,
        # A result is trusted when *either* an r^2-periodic model explained the
        # profile (every reported ring individually verified by the matched
        # filter) *or* the independently detected minima themselves satisfy the
        # calibration-free r^2-m law.
        "low_confidence": (len(rings) < cfg["min_orders"]
                           or not (used_model or fit["ok"])),
        "fit": fit,
        "visibility": visibility,
    }

    if with_stages:
        result["stages"] = {
            "roi_overlay": _png_b64(_stage_roi(gray, cx, cy, r_outer, rings)),
            "otsu": _png_b64(_stage_otsu(binary, cx, cy)),
            "polar": _png_b64(_stage_polar(polar01)),
            "profile_plot": _png_b64(_stage_profile(radii, prof, rings, r_outer)),
        }
    return result


# ─────────────────────────────────────────────────────────────────────────
# convenience for the eval script
# ─────────────────────────────────────────────────────────────────────────
def true_fringe_positions(gray, cx=None, cy=None, config=None, mode="min"):
    """Return all detected extrema (``mode='min'`` dark rings / ``'max'`` bright)."""
    cfg = dict(DEFAULTS)
    if config:
        cfg.update(config)
    gray = _to_uint8(gray)
    h, w = gray.shape
    if cx is None or cy is None:
        cx, cy = w / 2.0, h / 2.0
    r_geom = int(min(np.hypot(cx, cy), np.hypot(w - cx, cy),
                     np.hypot(cx, h - cy), np.hypot(w - cx, h - cy))) - 2
    radii, prof, frac, _ = polar_profile(gray, cx, cy, r_geom, cfg["n_angles"])
    prof = np.where(frac >= cfg["roi_min_valid_fraction"], prof, np.nan)
    if mode == "max":
        prof = -prof
    return find_ring_minima(radii, prof, cfg)
