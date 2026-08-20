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
  POST /api/rings     — ring detection only
  GET  /api/health    — server status + loaded models
  GET  /              — API docs redirect
"""

import sys, os, time, argparse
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
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import numpy as np

from server_models import (
    load_all_models, decode_image,
    predict_quality, predict_center, predict_rings, refine_center, full_analysis
)

app = FastAPI(
    title="Newton's Ring AI Inference Server",
    description="ML-powered Newton's ring experiment analysis API. Serves Phase 2-4 models.",
    version="6.0.0"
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
        "version": "6.0.0",
        "models": app.state.model_info,
        "uptime_s": time.time() - app.state.startup_time,
        "requests": app.state.request_count
    }

@app.post("/api/analyze")
async def analyze(req: ImageRequest):
    """Full analysis: quality + center + rings."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    result = {"ok": True, "elapsed_ms": 0}
    if req.quality:
        result["quality"] = predict_quality(arr)
    if req.center:
        result["center"] = predict_center(arr)
    if req.rings:
        h, w = arr.shape
        # Fast centroid as robust starting point for refinement
        wv = 1.0 - arr.mean(axis=1); wh = 1.0 - arr.mean(axis=0)
        cx0 = float(np.average(np.arange(w), weights=wh)) if wh.sum() > 0 else w / 2
        cy0 = float(np.average(np.arange(h), weights=wv)) if wv.sum() > 0 else h / 2
        cx_ref, cy_ref = refine_center(arr, cx0, cy0, search_range=25)
        if result.get("center"):
            result["center"]["cx_pixel_refined"] = cx_ref
            result["center"]["cy_pixel_refined"] = cy_ref
            result["center"]["cx_centroid"] = cx0
            result["center"]["cy_centroid"] = cy0
        result["rings"] = predict_rings(arr, cx_ref, cy_ref)

    result["elapsed_ms"] = round((time.time() - t0) * 1000, 1)
    return result

@app.post("/api/quality")
async def quality(req: ImageRequest):
    """Quality classification only."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    q = predict_quality(arr)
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
async def center(req: ImageRequest):
    """Center detection only."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    c = predict_center(arr)
    return {"ok": True, "elapsed_ms": round((time.time() - t0) * 1000, 1), **c}

@app.post("/api/rings")
async def rings(req: ImageRequest):
    """Ring detection only."""
    t0 = time.time()
    app.state.request_count += 1

    try:
        _, arr = decode_image(req.image)
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    h, w = arr.shape
    # Fast centroid as robust starting point for refinement (same as /api/analyze)
    wv = 1.0 - arr.mean(axis=1); wh = 1.0 - arr.mean(axis=0)
    cx0 = float(np.average(np.arange(w), weights=wh)) if wh.sum() > 0 else w / 2
    cy0 = float(np.average(np.arange(h), weights=wv)) if wv.sum() > 0 else h / 2
    cx_ref, cy_ref = refine_center(arr, cx0, cy0, search_range=25)
    r = predict_rings(arr, cx_ref, cy_ref)
    return {"ok": True, "elapsed_ms": round((time.time() - t0) * 1000, 1), **r}

import json
from pathlib import Path

# ── Sample Library (File Storage) ─────────────────────────────────────────
SAMPLES_DIR = _get_base_dir() / "样本库"

def _ensure_samples_dir():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / "images").mkdir(exist_ok=True)

def _next_id():
    _ensure_samples_dir()
    existing = [int(f.stem) for f in SAMPLES_DIR.glob("*.json") if f.stem.isdigit()]
    return max(existing) + 1 if existing else 1

@app.get("/api/samples")
async def list_samples():
    """返回所有样本列表"""
    _ensure_samples_dir()
    samples = []
    for f in sorted(SAMPLES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if f.stem.isdigit():
            with open(f, 'r', encoding='utf-8') as fp:
                try:
                    samples.append(json.load(fp))
                except:
                    pass
    return {"ok": True, "samples": samples, "count": len(samples)}

@app.post("/api/samples")
async def create_sample(req: ImageRequest):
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
async def update_sample(sample_id: int, req: ImageRequest):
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
async def delete_sample(sample_id: int):
    """删除样本"""
    _ensure_samples_dir()
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    if filepath.exists():
        filepath.unlink()
    return {"ok": True, "deleted": sample_id}

@app.get("/api/samples/count")
async def sample_count():
    """获取样本数量"""
    _ensure_samples_dir()
    count = len([f for f in SAMPLES_DIR.glob("*.json") if f.stem.isdigit()])
    return {"ok": True, "count": count}

@app.get("/api/samples/{sample_id}")
async def get_sample(sample_id: int):
    """获取单个样本"""
    _ensure_samples_dir()
    filepath = SAMPLES_DIR / f"{sample_id}.json"
    if not filepath.exists():
        raise HTTPException(404, f"Sample #{sample_id} not found")
    with open(filepath, 'r', encoding='utf-8') as f:
        sample = json.load(f)
    return {"ok": True, "sample": sample}

# ── Static Files Serving ───────────────────────────────────────────────────
PROJECT_DIR = _get_base_dir()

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

# Mount static files directory
app.mount("/static", StaticFiles(directory=str(PROJECT_DIR)), name="static")

@app.get("/")
async def serve_index():
    return FileResponse(PROJECT_DIR / "index.html")

@app.get("/{full_path:path}")
async def serve_static(full_path: str):
    # Resolve first so ".." / symlinks cannot escape PROJECT_DIR
    filepath = (PROJECT_DIR / full_path).resolve()
    try:
        filepath.relative_to(PROJECT_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found")
    if filepath.is_file():
        ext = filepath.suffix.lower()
        media_types = {
            ".css": "text/css", ".js": "application/javascript",
            ".svg": "image/svg+xml", ".json": "application/json",
            ".png": "image/png", ".jpg": "image/jpeg",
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
    print("Newton's Ring AI Platform v6.0.0")
    print(f"Frontend : http://localhost:{args.port}/")
    print(f"API docs : http://localhost:{args.port}/docs")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
