"""
Newton's Ring AI Inference Server (Phase 5)
===========================================
FastAPI backend serving ML model inference for the Newton's Ring platform.
All models loaded at startup, inference via HTTP API.

Usage:
  pip install fastapi uvicorn pillow numpy
  python server.py [--port 18080]

Endpoints:
  POST /api/analyze   — full analysis (center + rings + quality)
  POST /api/quality   — quality classification only
  POST /api/center    — center detection only
  POST /api/rings     — ring detection only (v7 classical CV, legacy MLP fallback)
  GET  /api/health    — server status + loaded models
  GET  /              — API docs redirect

Ring detection: the v7 classical CV pipeline in ``ring_pipeline.py``
(ROI -> flat-field -> CLAHE -> OTSU -> warpPolar radial profile -> adaptive
minima -> r^2-m physical consistency check) drives /api/analyze and /api/rings.
The v6 radial-profile MLP stays available: pass ``legacy_rings: true`` to get it
back under ``ring_mlp_legacy``, and it is used automatically if ring_pipeline
cannot be imported.  Responses only add fields.
"""

import sys, os, time, argparse, base64, re, threading, json
from pathlib import Path

# PyInstaller compatibility: detect if running as frozen executable
def _get_base_dir():
    if getattr(sys, 'frozen', False):
        # Running as PyInstaller exe
        return Path(sys.executable).resolve().parent
    # Running as Python script
    return Path(__file__).resolve().parent

# Ensure the script directory is on path
sys.path.insert(0, str(_get_base_dir()))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import numpy as np

from server_models import (
    load_all_models, decode_image,
    predict_quality, predict_center, predict_rings, refine_center, full_analysis
)

# 推理是纯 CPU 同步计算：端点一律用 def（FastAPI 会丢进线程池），
# 再用信号量限制同时在跑的推理数，避免多请求把 CPU 打满。
_INFER_SLOTS = threading.BoundedSemaphore(4)


def _guarded(fn, *args, **kwargs):
    """在信号量保护下执行一次推理，防止并发请求互相拖死。"""
    with _INFER_SLOTS:
        return fn(*args, **kwargs)

# v7 classical CV ring pipeline (ROI -> flat-field -> CLAHE -> OTSU -> warpPolar
# radial profile -> adaptive minima -> r^2-m physical consistency check).
# Optional: the server still boots with the v6 MLP ring path when it is missing.
try:
    import ring_pipeline
    _RING_PIPELINE_ERROR = None
except Exception as _e:  # pragma: no cover
    ring_pipeline = None
    _RING_PIPELINE_ERROR = str(_e)
    print(f"[server] ring_pipeline unavailable, using legacy ring MLP: {_e}")


# ── Ring engine helpers ───────────────────────────────────────────────────
def _centroid_center(arr):
    """Robust intensity-centroid seed, then the warpPolar refinement."""
    h, w = arr.shape
    wv = 1.0 - arr.mean(axis=1)
    wh = 1.0 - arr.mean(axis=0)
    cx0 = float(np.average(np.arange(w), weights=wh)) if wh.sum() > 0 else w / 2
    cy0 = float(np.average(np.arange(h), weights=wv)) if wv.sum() > 0 else h / 2
    return refine_center(arr, cx0, cy0, search_range=25), cx0, cy0


def _detect_rings(arr, cx, cy, with_stages=False):
    """Run the v7 pipeline; returns (result, engine) or (None, None)."""
    if ring_pipeline is None:
        return None, None
    try:
        res = ring_pipeline.analyze_rings(arr, cx, cy, with_stages=with_stages)
        return res, "cv-radial-v7"
    except Exception as e:  # never take the endpoint down for a detector bug
        print(f"[server] ring_pipeline failed, falling back to legacy MLP: {e}")
        return None, None

app = FastAPI(
    title="Newton's Ring AI Inference Server",
    description="ML-powered Newton's ring experiment analysis API. Serves Phase 2-4 models.",
    version="7.0.1"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup ───────────────────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    print("[server] Loading AI models...")
    info = load_all_models()
    print(f"[server] Models loaded: {info}")
    app.state.model_info = info
    app.state.startup_time = time.time()
    app.state.request_count = 0

# ── Request models ────────────────────────────────────────────────────────

class ImageRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image (data:image/... or raw base64)")
    quality: bool = Field(True, description="Run quality classification")
    center: bool = Field(True, description="Run center detection")
    rings: bool = Field(True, description="Run ring detection")
    stages: bool = Field(False, description="Attach v7 preprocessing stage images (base64 PNG)")
    legacy_rings: bool = Field(False, description="Also run the v6 ring MLP and return it under ring_mlp_legacy")

class AnalysisResponse(BaseModel):
    ok: bool = True
    elapsed_ms: float
    quality: dict | None = None
    center: dict | None = None
    rings: dict | None = None

class QualityResponse(BaseModel):
    ok: bool = True
    elapsed_ms: float
    class_: str = Field(alias="class")
    confidence: float
    probabilities: dict
    usable: bool
    features: dict

# ── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": "7.0.1",
        "models": app.state.model_info,
        "ring_engine": "cv-radial-v7" if ring_pipeline is not None else "ring-mlp-v6",
        "ring_engine_error": _RING_PIPELINE_ERROR,
        "uptime_s": time.time() - app.state.startup_time,
        "requests": app.state.request_count
    }

@app.post("/api/analyze")
def analyze(req: ImageRequest):
    """Full analysis: quality + center + rings.

    The ``rings`` block is produced by the v7 classical CV pipeline
    (``ring_pipeline.analyze_rings``).  When that module is unavailable the v6
    ring MLP is used instead and ``rings.engine`` says so.  All v6 response
    fields are preserved; v7 only adds keys.
    """
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    result = {"ok": True, "elapsed_ms": 0}
    if req.quality:
        result["quality"] = _guarded(predict_quality, arr)
    if req.center:
        result["center"] = _guarded(predict_center, arr)
    if req.rings:
        (cx_ref, cy_ref), cx0, cy0 = _guarded(_centroid_center, arr)
        if result.get("center"):
            result["center"]["cx_pixel_refined"] = cx_ref
            result["center"]["cy_pixel_refined"] = cy_ref
            result["center"]["cx_centroid"] = cx0
            result["center"]["cy_centroid"] = cy0

        v7, engine = _guarded(_detect_rings, arr, cx_ref, cy_ref, req.stages)
        if v7 is not None:
            v7["engine"] = engine
            v7["profile_length"] = len(v7.get("profile", {}).get("radius", []))
            # center block mirrors the calibrated center used by the detector
            result["rings"] = v7
        else:
            legacy = _guarded(predict_rings, arr, cx_ref, cy_ref)
            legacy["engine"] = "ring-mlp-v6"
            result["rings"] = legacy

        if req.legacy_rings:
            result["ring_mlp_legacy"] = _guarded(predict_rings, arr, cx_ref, cy_ref)

    result["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
    return result

@app.post("/api/quality")
def quality(req: ImageRequest):
    """Quality classification only."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    q = _guarded(predict_quality, arr)
    return {
        "ok": True,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "class": q["class"],
        "confidence": q["confidence"],
        "probabilities": q["probabilities"],
        "usable": q["usable"],
        "features": q["features"]
    }

@app.post("/api/center")
def center(req: ImageRequest):
    """Center detection only."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    c = _guarded(predict_center, arr)
    return {"ok": True, "elapsed_ms": round((time.time() - t0) * 1000, 1), **c}

@app.post("/api/rings")
def rings(req: ImageRequest):
    """Ring detection only (v7 classical CV pipeline, legacy MLP fallback)."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    (cx_ref, cy_ref), cx0, cy0 = _guarded(_centroid_center, arr)
    v7, engine = _guarded(_detect_rings, arr, cx_ref, cy_ref, req.stages)
    if v7 is not None:
        v7["engine"] = engine
        v7["profile_length"] = len(v7.get("profile", {}).get("radius", []))
        body = v7
    else:
        body = _guarded(predict_rings, arr, cx_ref, cy_ref)
        body["engine"] = "ring-mlp-v6"
        body["center"] = {"x": cx_ref, "y": cy_ref}
    if req.legacy_rings:
        body["ring_mlp_legacy"] = _guarded(predict_rings, arr, cx_ref, cy_ref)
    return {"ok": True, "elapsed_ms": round((time.time() - t0) * 1000, 1), "cx_centroid": cx0,
            "cy_centroid": cy0, "cx_pixel_refined": cx_ref, "cy_pixel_refined": cy_ref, **body}

# ── Sample Library (File Storage) ─────────────────────────────────────────
SAMPLES_DIR = _get_base_dir() / "样本库"
SLIM_EXCLUDE = ("imageData",)   # 列表接口默认不下发的字段（原图 base64）

def _ensure_samples_dir():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "images").mkdir(exist_ok=True)

def _sample_files():
    _ensure_samples_dir()
    return [f for f in SAMPLES_DIR.glob("*.json") if f.stem.isdigit()]

def _next_id():
    existing = [int(f.stem) for f in _sample_files()]
    return max(existing) + 1 if existing else 1

def _read_sample(sample_id):
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    if not filepath.exists():
        return None
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def _slim(sample):
    """列表项瘦身：去掉原图 base64，保留缩略图并给出取图 URL。"""
    slim = {k: v for k, v in sample.items() if k not in SLIM_EXCLUDE}
    sid = sample.get("id")
    if sid is not None:
        slim["imageUrl"] = f"/api/samples/{sid}/image"
    slim["hasImage"] = bool(sample.get("imageData"))
    return slim

@app.get("/api/samples")
def list_samples(page: int = 1, size: int = 50, full: bool = False):
    """样本列表（分页 + 默认瘦身）。

    - 默认每页 50 条，不含 imageData（原图用 /api/samples/{id}/image 取）
    - full=true 时返回完整样本，供「导出数据集 / 重训」使用
    """
    files = sorted(_sample_files(), key=lambda p: p.stat().st_mtime, reverse=True)
    total = len(files)
    size = max(1, min(size, 500))
    page = max(1, page)
    start = (page - 1) * size
    samples = []
    for f in files[start:start + size]:
        try:
            with open(f, "r", encoding="utf-8") as fp:
                data = json.load(fp)
        except Exception:
            continue
        samples.append(data if full else _slim(data))
    return {
        "ok": True, "samples": samples, "count": total,
        "page": page, "size": size, "returned": len(samples),
        "has_more": start + len(samples) < total,
    }

@app.get("/api/samples/count")
def sample_count():
    """获取样本数量"""
    return {"ok": True, "count": len(_sample_files())}

@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: int):
    """获取单个样本（完整，含原图 base64）"""
    sample = _read_sample(sample_id)
    if sample is None:
        raise HTTPException(404, f"Sample #{sample_id} not found")
    return {"ok": True, "sample": sample}

@app.get("/api/samples/{sample_id}/image")
def get_sample_image(sample_id: int):
    """取样本原图（从 JSON 内嵌 base64 解码后按二进制返回，可被 <img> 直接用）"""
    sample = _read_sample(sample_id)
    if sample is None:
        raise HTTPException(404, f"Sample #{sample_id} not found")
    raw = sample.get("imageData") or sample.get("thumbnail")
    if not raw:
        raise HTTPException(404, f"Sample #{sample_id} has no image")
    m = re.match(r"data:([\w/.+-]+);base64,(.*)", raw, re.S)
    media_type, b64 = (m.group(1), m.group(2)) if m else ("image/jpeg", raw)
    try:
        payload = base64.b64decode(b64)
    except Exception as e:
        raise HTTPException(400, f"Bad image payload: {e}")
    return Response(content=payload, media_type=media_type,
                    headers={"Cache-Control": "public, max-age=86400"})

@app.post("/api/samples")
def create_sample(req: ImageRequest):
    """保存新样本到文件系统"""
    _ensure_samples_dir()
    sample_id = _next_id()
    # req.image 可能是完整 JSON 字符串 (来自前端 dbAddSample) 或 base64 图片
    try:
        parsed = json.loads(req.image) if req.image.startswith("{") else None
    except:
        parsed = None
    
    if parsed and isinstance(parsed, dict):
        # 完整样本数据 (含 annotations, metadata 等)
        sample_data = parsed
        sample_data["id"] = sample_id
    else:
        # 仅图片
        sample_data = {
            "id": sample_id,
            "imageData": req.image,
            "metadata": {
                "createdAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "source": "upload"
            },
            "annotations": {},
            "hasAnnotation": False,
            "tags": []
        }
    sample_data.setdefault("metadata", {}).setdefault("createdAt", time.strftime("%Y-%m-%dT%H:%M:%S"))
    sample_data["metadata"]["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    return {"ok": True, "id": sample_id}

@app.put("/api/samples/{sample_id}")
def update_sample(sample_id: int, req: ImageRequest):
    """更新已有样本"""
    _ensure_samples_dir()
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    if not filepath.exists():
        raise HTTPException(404, f"Sample #{sample_id} not found")
    try:
        update_data = json.loads(req.image)
        existing = json.loads(open(filepath, 'r', encoding='utf-8').read())
        for k, v in update_data.items():
            existing[k] = v
        existing.setdefault("metadata", {})["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        return {"ok": True, "id": sample_id}
    except Exception as e:
        raise HTTPException(400, f"Update failed: {e}")

@app.delete("/api/samples/{sample_id}")
def delete_sample(sample_id: int):
    """删除样本"""
    _ensure_samples_dir()
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    if filepath.exists():
        filepath.unlink()
    return {"ok": True, "deleted": sample_id}

# ── Static Files Serving ───────────────────────────────────────────────────
PROJECT_DIR = _get_base_dir()
PROJECT_ROOT = PROJECT_DIR.resolve()

# 白名单：只有这些前端资源允许直接下载。
# 其余文件（server.py / ring_pipeline.py / training/ / .venv / dist / 样本库 JSON / 日志）
# 一律不通过静态路由暴露，避免把源码和虚拟环境整包下载走。
PUBLIC_FILES = {
    "index.html", "app.js", "styles.css", "sw.js", "manifest.json",
    "icon-192.svg", "icon-512.svg", "favicon.ico",
}
PUBLIC_DIRS = {"preview", "models"}


def _is_public(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return False
    if parts[0] in PUBLIC_DIRS:
        return True
    return len(parts) == 1 and parts[0] in PUBLIC_FILES


@app.middleware("http")
async def no_cache_js(request: Request, call_next):
    """禁止缓存 .js / .html / sw.js"""
    path = request.url.path
    if path.endswith((".js", ".html")) or path in ("/sw.js", "/"):
        response = await call_next(request)
        for h in ("Cache-Control", "Pragma", "Expires"):
            response.headers[h] = "no-store"
        return response
    return await call_next(request)

@app.get("/")
async def serve_index():
    return FileResponse(PROJECT_DIR / "index.html")

@app.get("/{full_path:path}")
async def serve_static(full_path: str):
    # Resolve first so ".." / symlinks cannot escape PROJECT_DIR
    try:
        filepath = (PROJECT_DIR / full_path).resolve()
        rel = filepath.relative_to(PROJECT_ROOT)
    except (ValueError, OSError):
        raise HTTPException(status_code=404, detail="Not found")
    if filepath.is_file():
        if not _is_public(rel):
            raise HTTPException(status_code=404, detail="Not found")
        ext = filepath.suffix.lower()
        media_types = {
            ".css": "text/css", ".js": "application/javascript",
            ".svg": "image/svg+xml", ".json": "application/json",
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".ico": "image/x-icon", ".txt": "text/plain",
            ".mp4": "video/mp4", ".webm": "video/webm",
        }
        return FileResponse(filepath, media_type=media_types.get(ext))
    # Fallback to index.html for SPA routing
    return FileResponse(PROJECT_DIR / "index.html")

# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Newton's Ring AI Server")
    parser.add_argument("--port", type=int, default=18080, help="Server port (default: 18080)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    args = parser.parse_args()

    print("=" * 60)
    print("Newton's Ring AI Platform v7.0.1")
    print(f"Frontend : http://localhost:{args.port}/")
    print(f"API docs : http://localhost:{args.port}/docs")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
