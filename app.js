const knowledgeBase = [
  {
    type: "实验概述",
    source: "实验讲义",
    topic: "目的 仪器 步骤",
    content: "牛顿环实验用于观察等厚干涉现象，测量平凸透镜曲率半径R，并学习读数显微镜。仪器包括牛顿环装置、钠光灯、读数显微镜。测量各级暗环直径后，可用最小二乘法计算R。"
  },
  {
    type: "理论推导",
    source: "实验讲义",
    topic: "中心暗斑 等厚干涉 半波损失",
    content: "平凸透镜与平面玻璃之间形成空气薄膜。反射光干涉时，下表面反射存在半波损失，暗环条件为2e=mλ。由几何关系r²≈Re，可得r_m²=mRλ，直径形式为D_m²=4Rλm。中心空气膜厚度趋近于0，但因半波损失满足相消条件，所以中心为暗斑。"
  },
  {
    type: "操作指南",
    source: "仪器说明",
    topic: "读数显微镜 消视差 单向读数",
    content: "读数显微镜应先调节目镜看清十字叉丝，再调物镜找到清晰干涉环。移动眼睛时叉丝与环无相对移动，说明视差已消除。测量时鼓轮始终单向转动，避免空程差；叉丝应对准暗环中央。"
  },
  {
    type: "数据处理",
    source: "实验讲义",
    topic: "计算半径R 曲率半径",
    content: "计算半径R：利用D_{m+k}²-D_m²=4Rλk，R=Δ(D²)/(4λk)。能消除常数项偏移，并充分利用多组数据。"
  },
  {
    type: "数据处理",
    source: "扩展资料",
    topic: "最小二乘 线性拟合",
    content: "最小二乘法以m为自变量、D_m²为因变量，拟合D_m²=a m+b。斜率a=4Rλ，所以R=a/(4λ)。截距b反映中心接触不理想或系统偏移，R²越接近1说明数据线性越好。"
  },
  {
    type: "故障排查",
    source: "教师经验",
    topic: "条纹不清 R偏大 偏小 环不圆",
    content: "看不到干涉环时应检查钠光灯预热、显微镜对焦和光路。条纹不圆可能来自压力不均，环不对称或中心偏移常见于灰尘。R偏大常由级次数错、叉丝未切环、调焦不准、空程差或单位换算错误导致。"
  },
  {
    type: "拓展思考",
    source: "教师经验",
    topic: "白光 液体 折射率 劈尖",
    content: "白光会在中心附近形成彩色环，级次稍高时因不同波长重叠而模糊。若空气膜中填充折射率n的液体，暗环公式修正为D_m²=4Rλm/n。劈尖干涉是等间距直条纹，牛顿环是间距递减的圆环。"
  },
  {
    type: "误差分析",
    source: "实验讲义",
    topic: "不确定度 误差 置信区间",
    content: "曲率半径R的不确定度来自直径测量、波长和级次识别。直径误差通常是主要来源。建议多次测量取平均，并检查残差是否有明显异常点。"
  }
];

const quickQuestions = [
  "为什么牛顿环中心是暗斑？",
  "怎么计算曲率半径R？",
  "读数显微镜如何消除视差？",
  "为什么测出来的R偏大？",
  "用白光代替钠光会看到什么？",
  "最小二乘法和计算R有什么区别？"
];

// ===== GLOBAL CONFIG =====
const CONFIG = {
  REF_R: 1.02  // 理论参考曲率半径 (m)，可在此修改
};

const state = {
  questions: 0,
  fits: 0,
  reports: 0,
  activities: [],
  lastFit: null,
  detectedRings: [],
  customKnowledge: [],
  webcamStream: null,
  webcamRunning: false,
  webcamAnimId: null,
  // Sample library
  samples: [],
  selectedSampleId: null,
  annotationMode: false,
  annotating: { center: null, rings: [], quality: "", notes: "" }
};

// ===== INDEXEDDB: IMAGE SAMPLE DATABASE =====
const DB_NAME = "newton-rings-dataset";
const DB_VERSION = 1;
const STORE_NAME = "samples";

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = (ev) => {
      const db = ev.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: "id", autoIncrement: true });
        store.createIndex("createdAt", "metadata.createdAt", { unique: false });
        store.createIndex("quality", "annotations.quality", { unique: false });
        store.createIndex("hasAnnotation", "hasAnnotation", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbAddSample(sample) {
  // Save to backend file storage (persistent)
  try {
    const resp = await fetch(API_BASE + "/api/samples", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: JSON.stringify(sample) })
    });
    const result = await resp.json();
    if (result.ok) {
      sample.id = result.id;
      return result.id;
    }
  } catch(e) { console.warn("Backend save failed:", e); }
  // Fallback to IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.add(sample);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbGetAllSamples() {
  // Load from backend file storage (persistent).
  // 列表接口默认瘦身：不含 imageData（原图按需走 /api/samples/{id}/image 或详情接口）
  try {
    const resp = await fetch(API_BASE + "/api/samples?size=500");
    const result = await resp.json();
    if (result.ok && result.samples.length > 0) {
      return result.samples;
    }
  } catch(e) { console.warn("Backend load failed:", e); }
  // Fallback to IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbGetSample(id) {
  // Load from backend file storage
  try {
    const resp = await fetch(API_BASE + "/api/samples/" + id);
    const result = await resp.json();
    if (result.ok && result.sample) return result.sample;
  } catch(e) {}
  // Fallback to IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.get(id);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbUpdateSample(sample) {
  // Update on backend file storage
  try {
    const payload = JSON.stringify(sample);
    await fetch(API_BASE + "/api/samples/" + sample.id, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: payload })
    });
  } catch(e) { console.warn("Backend update failed:", e); }
  // Also update in IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.put(sample);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function dbDeleteSample(id) {
  // Delete from backend file storage
  try {
    await fetch(API_BASE + "/api/samples/" + id, { method: "DELETE" });
  } catch(e) { console.warn("Backend delete failed:", e); }
  // Also delete from IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const req = store.delete(id);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

async function dbGetSampleCount() {
  // Count from backend file storage
  try {
    const resp = await fetch(API_BASE + "/api/samples/count");
    const result = await resp.json();
    if (result.ok) return result.count;
  } catch(e) {}
  // Fallback to IndexedDB
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    const req = store.count();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

const $ = (id) => document.getElementById(id);

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
  }[ch]));
}

// ===== CALIBRATION MODULE (pixel → mm) =====
const CALIBRATION_KEY = "nr_calibration_scale";

function loadCalibration() {
  const saved = localStorage.getItem(CALIBRATION_KEY);
  if (saved) {
    const scale = Number(saved);
    if (scale > 0) {
      $("pixelScale").value = scale;
      $("pixelScaleDisplay").textContent = `${(scale * 1000).toFixed(2)} μm/px`;
      $("resetCalibrationBtn").style.display = "inline-block";
    }
  }
}

function saveCalibration(scaleMmPerPx) {
  localStorage.setItem(CALIBRATION_KEY, String(scaleMmPerPx));
  $("pixelScale").value = scaleMmPerPx;
  $("pixelScaleDisplay").textContent = `${(scaleMmPerPx * 1000).toFixed(2)} μm/px`;
  $("resetCalibrationBtn").style.display = "inline-block";
}

function resetCalibration() {
  localStorage.removeItem(CALIBRATION_KEY);
  $("pixelScale").value = 0.01;
  $("pixelScaleDisplay").textContent = "未标定";
  $("resetCalibrationBtn").style.display = "none";
  addActivity("重置标定", "已清除标尺数据");
}

// ===== TWO-CLICK CALIBRATION =====
const calibrationState = {
  active: false,
  points: [],       // [{x, y}] — 0, 1, or 2 points placed
  lineThickness: 3,
  gridVisible: false
};

function startCalibration() {
  calibrationState.active = true;
  calibrationState.points = [];
  $("calibrationBar").style.display = "flex";
  $("uploadZone").style.display = "none";
  $("calibrateBtn").textContent = "📏 标定中...";
  $("calibrateBtn").classList.add("secondary");
  $("overlaySharpness").innerHTML = "📏 点击第一个点";
  $("overlayRings").textContent = "";
  $("calibrationDist").textContent = "-- px";
  $("visionOverlay").style.display = "flex";
  redrawVisionCanvas();
}

function cancelCalibration() {
  calibrationState.active = false;
  calibrationState.points = [];
  $("calibrationBar").style.display = "none";
  $("uploadZone").style.display = "grid";
  $("calibrateBtn").textContent = "📏 标定";
  $("calibrateBtn").classList.remove("secondary");
  redrawVisionCanvas();
}

function finishCalibration() {
  if (calibrationState.points.length < 2) {
    alert("请先在图像上点击两个点。");
    return;
  }
  const p0 = calibrationState.points[0];
  const p1 = calibrationState.points[1];
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const pixelDist = Math.sqrt(dx * dx + dy * dy);
  if (pixelDist < 10) {
    alert("两点距离太短（<10px），请选择距离更远的两个点。");
    return;
  }
  const realMm = parseFloat(prompt(
    `两点间距 = ${pixelDist.toFixed(1)} 像素\n请输入对应的真实距离（单位：mm）：\n（例如：物镜测微尺上N格 × 0.01mm）`,
    "1.00"
  ));
  if (!realMm || realMm <= 0) return;
  const scale = realMm / pixelDist;
  saveCalibration(scale);
  cancelCalibration();
  addActivity("标定完成", `${pixelDist.toFixed(0)}px = ${realMm.toFixed(3)}mm → ${(scale*1000).toFixed(2)}μm/px`);
}

function redrawVisionCanvas() {
  const canvas = $("visionCanvas");
  const ctx = canvas.getContext("2d");
  if (!state._lastVisionData) return;
  ctx.putImageData(state._lastVisionData, 0, 0);

  // Coordinate grid (if toggled on)
  if (calibrationState.gridVisible) drawCoordinateGrid(ctx, canvas.width, canvas.height);

  // Ring detections
  if (state.detectedRings.length && state._lastCenter) {
    drawDetectionsOnCanvas(ctx, state._lastCenter, state.detectedRings.map(r => r.radiusPx), state._lastSharpScore || 50);
  }

  // Calibration line
  if (calibrationState.active && calibrationState.points.length >= 1) {
    drawCalibrationOverlay(ctx);
  }
}

// ---- Coordinate Grid ----
function drawCoordinateGrid(ctx, w, h) {
  const cx = state._lastCenter ? state._lastCenter.x : w / 2;
  const cy = state._lastCenter ? state._lastCenter.y : h / 2;
  const step = 50; // grid spacing in pixels

  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,.35)";
  ctx.lineWidth = 0.5;
  ctx.setLineDash([4, 6]);

  // Vertical lines
  for (let x = cx % step; x < w; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  // Horizontal lines
  for (let y = cy % step; y < h; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  // Axes (solid, slightly thicker)
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgba(255,255,255,.55)";
  ctx.lineWidth = 1;
  // X axis
  ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(w, cy); ctx.stroke();
  // Y axis
  ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, h); ctx.stroke();

  // Origin cross
  ctx.strokeStyle = "rgba(34,197,94,.8)";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.stroke();

  // Axis arrows
  ctx.fillStyle = "rgba(255,255,255,.7)";
  ctx.font = "11px monospace";
  ctx.fillText("x", w - 18, cy - 8);
  ctx.fillText("y", cx + 10, 18);

  ctx.restore();
}

function toggleGrid() {
  calibrationState.gridVisible = !calibrationState.gridVisible;
  const btn = $("gridToggleBtn");
  if (calibrationState.gridVisible) {
    btn.classList.add("active");
    btn.textContent = "🧭 网格✓";
  } else {
    btn.classList.remove("active");
    btn.textContent = "🧭 网格";
  }
  redrawVisionCanvas();
  if (!calibrationState.active && !calibrationState.gridVisible) {
    // Restore clean image
    const canvas = $("visionCanvas");
    const ctx = canvas.getContext("2d");
    if (state._lastVisionData) ctx.putImageData(state._lastVisionData, 0, 0);
    if (state.detectedRings.length && state._lastCenter) {
      drawDetectionsOnCanvas(ctx, state._lastCenter, state.detectedRings.map(r => r.radiusPx), state._lastSharpScore || 50);
    }
  }
}

// ---- Two-click handlers ----
function getCanvasPos(e) {
  const rect = $("visionCanvas").getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * ($("visionCanvas").width / rect.width),
    y: (e.clientY - rect.top) * ($("visionCanvas").height / rect.height)
  };
}

function handleCalibrationMouseDown(e) {
  if (!calibrationState.active) return;
  const pos = getCanvasPos(e);

  // Check if clicking near an existing point to drag it
  const dragThreshold = 12;
  let hitIdx = -1;
  calibrationState.points.forEach((p, i) => {
    const d = Math.hypot(pos.x - p.x, pos.y - p.y);
    if (d < dragThreshold) hitIdx = i;
  });

  if (hitIdx >= 0) {
    calibrationState.dragging = hitIdx;
    return;
  }

  // Place a new point (max 2)
  if (calibrationState.points.length < 2) {
    calibrationState.points.push(pos);
    if (calibrationState.points.length === 1) {
      $("overlaySharpness").innerHTML = "📏 点击第二个点";
    } else {
      const p0 = calibrationState.points[0];
      const p1 = calibrationState.points[1];
      const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
      $("calibrationDist").textContent = `${dist.toFixed(1)} px`;
      $("overlaySharpness").innerHTML = "📏 可拖动点调整位置";
    }
    redrawVisionCanvas();
  }
}

function handleCalibrationMouseMove(e) {
  if (!calibrationState.active) return;
  // Drag existing point
  if (calibrationState.dragging !== undefined && calibrationState.dragging >= 0) {
    const pos = getCanvasPos(e);
    calibrationState.points[calibrationState.dragging] = pos;
    if (calibrationState.points.length === 2) {
      const p0 = calibrationState.points[0];
      const p1 = calibrationState.points[1];
      const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
      $("calibrationDist").textContent = `${dist.toFixed(1)} px`;
    }
    redrawVisionCanvas();
  }
}

function handleCalibrationMouseUp() {
  if (!calibrationState.active) return;
  calibrationState.dragging = undefined;
}

function drawCalibrationOverlay(ctx) {
  const pts = calibrationState.points;
  const lw = calibrationState.lineThickness;

  // Line between points
  if (pts.length === 2) {
    ctx.strokeStyle = "#ff6b35";
    ctx.lineWidth = lw;
    ctx.setLineDash([10, 6]);
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    ctx.lineTo(pts[1].x, pts[1].y);
    ctx.stroke();
    ctx.setLineDash([]);

    // Perpendicular ticks at 1/4, 1/2, 3/4 positions
    const dx = pts[1].x - pts[0].x;
    const dy = pts[1].y - pts[0].y;
    const len = Math.sqrt(dx * dx + dy * dy);
    if (len > 20) {
      const nx = -dy / len;  // unit normal
      const ny = dx / len;
      const tickLen = 8;
      [0.25, 0.5, 0.75].forEach(t => {
        const tx = pts[0].x + dx * t;
        const ty = pts[0].y + dy * t;
        ctx.strokeStyle = "rgba(255,107,53,.6)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(tx - nx * tickLen, ty - ny * tickLen);
        ctx.lineTo(tx + nx * tickLen, ty + ny * tickLen);
        ctx.stroke();
      });
    }

    // Distance label at midpoint
    const midX = (pts[0].x + pts[1].x) / 2;
    const midY = (pts[0].y + pts[1].y) / 2;
    ctx.fillStyle = "rgba(0,0,0,.78)";
    ctx.font = `bold ${Math.max(12, lw + 8)}px monospace`;
    ctx.fillText(`${len.toFixed(1)} px`, midX + lw + 10, midY - lw - 6);
  }

  // Draw points
  pts.forEach((p, i) => {
    const radius = 5 + lw;
    // Outer ring
    ctx.strokeStyle = i === 0 ? "#22c55e" : "#ef4444";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(p.x, p.y, radius + 3, 0, Math.PI * 2); ctx.stroke();
    // Inner dot
    ctx.fillStyle = i === 0 ? "#22c55e" : "#ef4444";
    ctx.beginPath(); ctx.arc(p.x, p.y, radius, 0, Math.PI * 2); ctx.fill();
    // Label
    ctx.fillStyle = "#fff";
    ctx.font = "bold 12px monospace";
    ctx.textAlign = "center";
    ctx.fillText(i === 0 ? "P1" : "P2", p.x, p.y - radius - 10);
    ctx.textAlign = "start";
  });
}

// ===== CORRECTION MODE (Phase 6) =====
const correctionState = {
  active: false,
  center: null,          // {x, y} — current corrected center
  rings: [],             // [{radius, m}] — current rings
  dragging: null,        // "center" | ring_index
  hoveredRing: -1,       // ring index being hovered
  sourceSampleId: null   // sample being corrected (if from library)
};

function enterCorrectionMode() {
  if (!state._lastVisionData || !state._lastCenter) {
    alert("请先分析一张图片再进入修正模式。");
    return;
  }
  correctionState.active = true;
  correctionState.center = { ...state._lastCenter };
  correctionState.rings = state.detectedRings.map(r => ({
    m: r.m || 0, radiusPx: r.radiusPx || r
  }));
  correctionState.dragging = null;
  correctionState.hoveredRing = -1;

  $("correctionBar").style.display = "flex";
  $("uploadZone").style.display = "none";
  $("calibrationBar").style.display = "none";
  $("correctModeBtn").classList.add("active");
  $("correctModeBtn").textContent = "✏️ 修正中...";
  $("overlaySharpness").innerHTML = "✏️ 拖拽修正位置";
  $("overlayRings").textContent = `环: ${correctionState.rings.length}`;
  $("visionOverlay").style.display = "flex";

  redrawWithCorrection();
}

function exitCorrectionMode() {
  correctionState.active = false;
  correctionState.dragging = null;
  $("correctionBar").style.display = "none";
  $("uploadZone").style.display = "grid";
  $("correctModeBtn").classList.remove("active");
  $("correctModeBtn").textContent = "✏️ 修正";
  redrawVisionCanvas();
}

function redrawWithCorrection() {
  const canvas = $("visionCanvas");
  const ctx = canvas.getContext("2d");
  const d = state._lastVisionData;
  if (!d) return;
  ctx.putImageData(d, 0, 0);

  if (calibrationState.gridVisible) drawCoordinateGrid(ctx, canvas.width, canvas.height);

  // Draw rings
  const center = correctionState.center;
  const rings = correctionState.rings;

  // Center marker (large draggable)
  const cx = center.x, cy = center.y;
  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 3;
  ctx.setLineDash([6, 3]);
  ctx.beginPath(); ctx.arc(cx, cy, 16, 0, Math.PI * 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(239,68,68,.85)";
  ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.font = "bold 11px monospace";
  ctx.textAlign = "center";
  ctx.fillText("中心", cx, cy - 18);
  ctx.textAlign = "start";

  // Ring circles
  rings.forEach((ring, idx) => {
    const r = ring.radiusPx;
    const isHovered = idx === correctionState.hoveredRing;
    const alpha = isHovered ? 1 : 0.7;
    ctx.strokeStyle = `rgba(34,197,94,${alpha})`;
    ctx.lineWidth = isHovered ? 3 : 2;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();

    // Handle dot at rightmost point
    const hx = cx + r, hy = cy;
    ctx.fillStyle = isHovered ? "#22c55e" : "rgba(34,197,94,.7)";
    ctx.beginPath(); ctx.arc(hx, hy, isHovered ? 7 : 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "bold 10px monospace";
    ctx.fillText(`m${ring.m || idx+1}`, hx + 10, hy + 4);

    // Delete hint when hovered
    if (isHovered) {
      ctx.fillStyle = "rgba(239,68,68,.9)";
      ctx.beginPath(); ctx.arc(hx, hy - 16, 12, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = "bold 14px monospace";
      ctx.textAlign = "center";
      ctx.fillText("×", hx, hy - 12);
      ctx.textAlign = "start";
      ctx.fillStyle = "#fff";
      ctx.font = "10px monospace";
      ctx.fillText("右键删除", hx + 6, hy + 18);
    }
  });

  // Correction hint
  ctx.fillStyle = "rgba(0,0,0,.7)";
  ctx.font = "12px monospace";
  ctx.fillText("拖拽中心标记移动圆心", 10, 20);
  ctx.fillText("拖拽绿色手柄调整环半径", 10, 38);
  ctx.fillText("点击空白处添加环 · 右键环删除", 10, 56);
}

// Correction canvas event handlers
function handleCorrectionMouseDown(e) {
  if (!correctionState.active) return;
  const pos = getCanvasPos(e);

  // Check center
  const cx = correctionState.center.x, cy = correctionState.center.y;
  if (Math.hypot(pos.x - cx, pos.y - cy) < 18) {
    correctionState.dragging = "center";
    return;
  }

  // Check ring handles (rightmost point: cx + r, cy)
  for (let i = correctionState.rings.length - 1; i >= 0; i--) {
    const r = correctionState.rings[i].radiusPx;
    const hx = cx + r, hy = cy;
    if (Math.hypot(pos.x - hx, pos.y - hy) < 10) {
      correctionState.dragging = i;
      return;
    }
  }

  // Right-click on a ring to delete it (handled in contextmenu)
}

function handleCorrectionMouseMove(e) {
  if (!correctionState.active) return;
  const pos = getCanvasPos(e);
  const cx = correctionState.center.x, cy = correctionState.center.y;

  if (correctionState.dragging === "center") {
    correctionState.center.x = pos.x;
    correctionState.center.y = pos.y;
    redrawWithCorrection();
    return;
  }

  if (typeof correctionState.dragging === "number" && correctionState.dragging >= 0) {
    const i = correctionState.dragging;
    const newR = Math.hypot(pos.x - cx, pos.y - cy);
    if (newR > 3) {
      correctionState.rings[i].radiusPx = newR;
      redrawWithCorrection();
    }
    return;
  }

  // Hover detection
  let hovered = -1;
  for (let i = correctionState.rings.length - 1; i >= 0; i--) {
    const r = correctionState.rings[i].radiusPx;
    const hx = cx + r, hy = cy;
    if (Math.hypot(pos.x - hx, pos.y - hy) < 10) {
      hovered = i;
      break;
    }
  }
  if (hovered !== correctionState.hoveredRing) {
    correctionState.hoveredRing = hovered;
    redrawWithCorrection();
  }
}

function handleCorrectionMouseUp(e) {
  if (!correctionState.active) return;
  if (correctionState.dragging !== null) {
    correctionState.dragging = null;
    // Re-sort rings by radius after drag
    correctionState.rings.sort((a, b) => a.radiusPx - b.radiusPx);
    for (let i = 0; i < correctionState.rings.length; i++) correctionState.rings[i].m = i + 1;
    redrawWithCorrection();
  }
}

function handleCorrectionDblClick(e) {
  /* Double-click adds a ring at the radius of the click position. */
  if (!correctionState.active) return;
  const pos = getCanvasPos(e);
  const cx = correctionState.center.x, cy = correctionState.center.y;
  const newR = Math.hypot(pos.x - cx, pos.y - cy);

  // Don't add if too close to center or too far
  if (newR < 5 || newR > Math.min(cx, cy)) return;

  // Don't add if too close to existing ring
  const tooClose = correctionState.rings.some(r => Math.abs(r.radiusPx - newR) < 8);
  if (tooClose) return;

  correctionState.rings.push({ m: 0, radiusPx: newR });
  correctionState.rings.sort((a, b) => a.radiusPx - b.radiusPx);
  for (let i = 0; i < correctionState.rings.length; i++) correctionState.rings[i].m = i + 1;
  redrawWithCorrection();
}

function handleCorrectionContextMenu(e) {
  /* Right-click on a ring handle to delete it. */
  if (!correctionState.active) return;
  e.preventDefault();
  const pos = getCanvasPos(e);
  const cx = correctionState.center.x, cy = correctionState.center.y;

  for (let i = correctionState.rings.length - 1; i >= 0; i--) {
    const r = correctionState.rings[i].radiusPx;
    if (Math.hypot(pos.x - (cx + r), pos.y - cy) < 14) {
      correctionState.rings.splice(i, 1);
      for (let j = 0; j < correctionState.rings.length; j++) correctionState.rings[j].m = j + 1;
      redrawWithCorrection();
      return;
    }
  }
}

function saveCorrection() {
  if (!correctionState.active) return;

  // Update state with corrected values
  state._lastCenter = { ...correctionState.center };
  state.detectedRings = correctionState.rings.map(r => ({ m: r.m, radiusPx: r.radiusPx }));
  state._centerMethod = "corrected";
  state._lastAICenter = correctionState.center;

  // If this is from the library, save back to DB
  if (correctionState.sourceSampleId) {
    const sample = state.samples.find(s => s.id === correctionState.sourceSampleId);
    if (sample) {
      sample.annotations.center = { ...correctionState.center };
      sample.annotations.rings = correctionState.rings.map(r => ({ radius: r.radiusPx }));
      sample.hasAnnotation = true;
      dbUpdateSample(sample).then(() => {
        addActivity("保存修正", `样本 #${sample.id}: ${correctionState.rings.length} 环`);
      });
    }
  }

  addActivity("修正完成", `圆心和 ${correctionState.rings.length} 条暗环已修正`);
  exitCorrectionMode();

  // Redraw with corrected values
  redrawVisionCanvas();
  $("overlaySharpness").innerHTML = `✏️ 已修正 · ${correctionState.rings.length} 环`;
  $("overlayRings").textContent = "";
  $("visionOverlay").style.display = "flex";
}

// Open a library sample in correction mode
function openSampleForCorrection(sampleId) {
  const sample = state.samples.find(s => s.id === sampleId);
  if (!sample) return;

  // Load sample image onto vision canvas
  const img = new Image();
  img.onload = () => {
    switchView("vision");
    const canvas = $("visionCanvas");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    state._lastVisionData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    // Set center and rings from annotations (or from auto-detection)
    state._lastCenter = sample.annotations.center || sample.metadata.autoCenter || {
      x: canvas.width / 2, y: canvas.height / 2
    };
    state.detectedRings = (sample.annotations.rings || []).length > 0
      ? sample.annotations.rings.map((r, i) => ({ m: i+1, radiusPx: r.radius }))
      : (sample.metadata.autoRings || []).map((r, i) => ({ m: i+1, radiusPx: r.radius }));

    correctionState.sourceSampleId = sampleId;
    enterCorrectionMode();
  };
  img.src = sample.imageData;
}

function addActivity(title, detail) {
  state.activities.unshift({ title, detail, time: new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }) });
  state.activities = state.activities.slice(0, 12);
  renderDashboard();
}

function switchView(viewId) {
  document.querySelectorAll(".view").forEach((view) => view.classList.toggle("active", view.id === viewId));
  document.querySelectorAll(".nav-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.view === viewId));
  const labels = {
    assistant: "AI实验助教",
    simulation: "干涉仿真",
    vision: "图像识别测量",
    data: "数据拟合与诊断",
    library: "样本库与标注",
    report: "报告中心",
    teacher: "教师视图"
  };
  $("viewTitle").textContent = labels[viewId] || "平台";
  if (viewId === "simulation") drawRings();
  if (viewId === "data") { drawFit(); refreshSampleDropdown(); }
  if (viewId === "library") loadLibrarySamples();
  if (viewId !== "vision" && state.webcamRunning) stopWebcam();
  if (viewId !== "vision") $("visionOverlay").style.display = "none";
}

function scoreKnowledge(query, item) {
  const text = `${item.topic} ${item.type} ${item.content}`.toLowerCase();
  const tokens = query
    .toLowerCase()
    .replace(/[^\u4e00-\u9fa5a-z0-9]/g, " ")
    .split(/\s+/)
    .filter(Boolean);
  let score = 0;
  tokens.forEach((token) => {
    if (text.includes(token)) score += token.length > 1 ? 3 : 1;
  });
  const keyMap = [
    ["暗斑", ["中心", "半波损失", "相消"]],
    ["偏大", ["故障", "级次", "空程差", "调焦"]],
    ["计算R", ["曲率半径", "计算R"]],
    ["最小二乘", ["线性拟合", "斜率"]],
    ["视差", ["显微镜", "叉丝"]],
    ["白光", ["拓展", "彩色环"]],
    ["误差", ["不确定度", "残差"]]
  ];
  keyMap.forEach(([key, boosters]) => {
    if (query.includes(key)) boosters.forEach((word) => { if (text.includes(word)) score += 5; });
  });
  return score;
}

function retrieve(query, limit = 3) {
  return [...knowledgeBase, ...state.customKnowledge]
    .map((item) => ({ ...item, score: scoreKnowledge(query, item) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function answerQuestion(query) {
  const refs = retrieve(query);
  const hasHit = refs.some((item) => item.score > 0);
  if (!hasHit) {
    return {
      text: "这个问题在当前知识库里没有足够依据。建议把对应讲义、评分标准或教师说明补进知识库后再回答，这样回答会更可控、可追溯。",
      refs
    };
  }

  let lead = "先给结论：";
  if (query.includes("暗斑") || query.includes("中心")) {
    lead += "中心是暗斑的关键原因是反射时存在半波损失，中心处空气膜厚度近似为0，两束反射光满足相消条件。";
  } else if (query.includes("偏大")) {
    lead += "R偏大通常不是公式本身的问题，更常见是级次数错、叉丝未对准、调焦/视差问题、鼓轮空程差或单位换算错误。";
  } else if (query.includes("计算R")) {
    lead += "计算半径R：利用D_{m+k}²-D_m²=4Rλk，把常数项偏移抵消掉，再由R=Δ(D²)/(4λk)求曲率半径。";
  } else if (query.includes("最小二乘") || query.includes("拟合")) {
    lead += "最小二乘法把D_m²对m做直线拟合，斜率a=4Rλ，因此R=a/(4λ)，同时可用R²和残差检查数据质量。";
  } else if (query.includes("视差") || query.includes("显微镜")) {
    lead += "先看清十字叉丝，再调物镜让条纹清晰；移动眼睛时叉丝和环没有相对移动，才算消除了视差。";
  } else if (query.includes("白光")) {
    lead += "白光会让中心附近出现彩色环，但高阶环会因为不同波长位置重叠而迅速变模糊。";
  } else {
    lead += refs[0].content;
  }

  const detail = refs.map((item, idx) => `${idx + 1}. ${item.content}`).join("\n\n");
  const guide = "你可以进一步把原始读数或图片放到“数据拟合”“图像识别”模块里，让平台帮你检查异常点。";
  return { text: `${lead}\n\n依据知识库：\n${detail}\n\n${guide}`, refs };
}

function addMessage(role, text, refs = []) {
  const row = document.createElement("div");
  row.className = `msg ${role}`;
  const label = role === "user" ? "我" : "AI";
  const refText = refs.length ? `<div class="refs">参考：${refs.map((r) => `${r.type}-${r.source}`).join("，")}</div>` : "";
  row.innerHTML = `<div class="avatar">${label}</div><div class="bubble">${escapeHtml(text)}${refText}</div>`;
  $("chatLog").appendChild(row);
  $("chatLog").scrollTop = $("chatLog").scrollHeight;
}

function ask(query) {
  if (!query.trim()) return;
  addMessage("user", query);
  const result = answerQuestion(query);
  addMessage("assistant", result.text, result.refs);
  state.questions += 1;
  addActivity("学生提问", query);
}

function renderQuickQuestions() {
  $("quickQuestions").innerHTML = quickQuestions
    .map((q) => `<button type="button" data-question="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
    .join("");
}

function drawRings() {
  const canvas = $("ringsCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h / 2;
  const R = Number($("radiusSlider").value);
  const lambda = Number($("lambdaSlider").value);
  const offset = Number($("offsetSlider").value);
  const noise = Number($("noiseSlider").value) / 100;
  $("radiusOut").textContent = R.toFixed(2);
  $("lambdaOut").textContent = lambda.toFixed(1);
  $("offsetOut").textContent = offset.toFixed(0);
  $("noiseOut").textContent = `${Math.round(noise * 100)}%`;
  $("simSummary").textContent = `R=${R.toFixed(2)} m · λ=${lambda.toFixed(1)} nm`;

  const img = ctx.createImageData(w, h);
  const scale = 0.0000065 / Math.sqrt(R);
  const lambdaM = lambda * 1e-9;
  const hue = wavelengthToHue(lambda);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const rPx = Math.sqrt(dx * dx + dy * dy);
      const rM = rPx * scale;
      const phase = (2 * Math.PI * (rM * rM / (R * lambdaM))) + offset / 18;
      let intensity = 0.5 - 0.5 * Math.cos(phase);
      intensity = 1 - intensity;
      intensity += (Math.random() - 0.5) * noise;
      const vignette = Math.max(0.25, 1 - rPx / 620);
      const rgb = hslToRgb(hue / 360, 0.42, Math.max(0.04, Math.min(0.88, intensity * vignette)));
      const i = (y * w + x) * 4;
      img.data[i] = rgb[0];
      img.data[i + 1] = rgb[1];
      img.data[i + 2] = rgb[2];
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  ctx.strokeStyle = "rgba(255,255,255,.22)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - 20, cy);
  ctx.lineTo(cx + 20, cy);
  ctx.moveTo(cx, cy - 20);
  ctx.lineTo(cx, cy + 20);
  ctx.stroke();

  const d10 = Math.sqrt(4 * R * lambdaM * 10) * 1000;
  const d20 = Math.sqrt(4 * R * lambdaM * 20) * 1000;
  $("ringSpacingText").textContent = `第10个暗环直径约 ${d10.toFixed(3)} mm，第20个约 ${d20.toFixed(3)} mm；序号越大，环间距越小。`;
}

function wavelengthToHue(lambda) {
  if (lambda < 470) return 250;
  if (lambda < 520) return 190;
  if (lambda < 580) return 118;
  if (lambda < 610) return 48;
  return 8;
}

function hslToRgb(h, s, l) {
  const hue2rgb = (p, q, t) => {
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  let r, g, b;
  if (s === 0) {
    r = g = b = l;
  } else {
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    const p = 2 * l - q;
    r = hue2rgb(p, q, h + 1 / 3);
    g = hue2rgb(p, q, h);
    b = hue2rgb(p, q, h - 1 / 3);
  }
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

async function analyzeImage(sourceCanvas) {
  const canvas = $("visionCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const maxW = canvas.width;
  const maxH = canvas.height;
  const ratio = Math.min(maxW / sourceCanvas.width, maxH / sourceCanvas.height);
  const dw = sourceCanvas.width * ratio;
  const dh = sourceCanvas.height * ratio;
  const ox = (maxW - dw) / 2;
  const oy = (maxH - dh) / 2;
  ctx.drawImage(sourceCanvas, ox, oy, dw, dh);

  const data = ctx.getImageData(0, 0, maxW, maxH);
  state._lastVisionData = data;

  // ── Try backend first (Phase 5), fall back to client-side ──
  const backendResult = await apiAnalyze(ctx.canvas);

  let center, rings, quality, sharpScore;
  let centerMethod = "centroid";

  if (backendResult && backendResult.center && backendResult.rings) {
    // Backend result — prefer refined center (warpPolar angular consistency)
    centerMethod = "backend";
    const bc = backendResult.center;
    state._lastAICenter = { x: bc.cx_pixel, y: bc.cy_pixel };
    state._lastCentroidCenter = estimateCenter(data, maxW, maxH);
    // Use refined center from OpenCV warpPolar if available, else centroid
    if (bc.cx_pixel_refined != null && bc.cy_pixel_refined != null) {
      center = { x: bc.cx_pixel_refined, y: bc.cy_pixel_refined };
      centerMethod = "backend";
    } else {
      center = state._lastCentroidCenter;
      centerMethod = "backend+centroid";
    }

    rings = backendResult.rings.rings.map((r, idx) => ({ m: idx + 1, radiusPx: r.radius_px, confidence: r.confidence }));
    if (rings.length > 18) rings = rings.slice(0, 18);
    state.detectedRings = rings.map((r, idx) => ({ m: idx + 1, radiusPx: r.radiusPx }));
    state._lastBackendRings = backendResult.rings;
    state._lastAnalyzedCanvas = ctx.canvas;
    state._lastStagesLoaded = false;

    // Build quality from backend response
    const bq = backendResult.quality;
    quality = {
      composite: Math.round(bq.confidence * 100),
      grade: bq.class === "clean" ? "A" : bq.class === "bad" ? "D" : "B",
      gradeColor: bq.class === "clean" ? "#065f46" : bq.class === "bad" ? "#9b1c1c" : "#92400f",
      recommendation: `后端分析: ${bq.class} (${(bq.confidence*100).toFixed(0)}%)`,
      aiResult: bq,
      metrics: [{ name: "后端质量分类", score: Math.round(bq.confidence * 100), weight: 100,
        detail: `${bq.class}: ${Object.entries(bq.probabilities).map(([k,v]) => `${k}=${(v*100).toFixed(0)}%`).join(", ")}` }]
    };
    sharpScore = Math.round(bq.confidence * 100);
  } else {
    // Client-side fallback
    state._lastBackendRings = null;
    state._lastAnalyzedCanvas = ctx.canvas;
    state._lastStagesLoaded = false;
    const centroidCenter = estimateCenter(data, maxW, maxH);
    const aiCenter = aiDetectCenter(data, maxW, maxH);
    center = aiCenter || centroidCenter;
    centerMethod = aiCenter ? "ai" : "centroid";
    state._lastAICenter = aiCenter;
    state._lastCentroidCenter = centroidCenter;

    const profile = radialProfile(data, maxW, maxH, center.x, center.y);
    const profileNorm = profile.map(v => v / 255);
    const mlRingScores = enhanceRingDetection(profileNorm);
    rings = detectDarkRings(profile, mlRingScores).slice(0, 18);
    state.detectedRings = rings.map((r, idx) => ({ m: idx + 1, radiusPx: r }));

    quality = assessImageQuality(data, maxW, maxH, rings);
    sharpScore = quality.metrics[0].score;
  }

  state._lastCenter = center;
  state._centerMethod = centerMethod;
  state._lastSharpScore = sharpScore;

  // Draw grid first (under rings), then detections on top
  if (calibrationState.gridVisible) drawCoordinateGrid(ctx, maxW, maxH);
  const ringList = rings.map ? rings.map(r => (typeof r === "object" && r !== null ? r.radiusPx : r)) : rings;
  drawDetectionsOnCanvas(ctx, center, ringList, sharpScore);
  updateVisionSidePanel(center, rings.map ? rings.map((r, idx) => {
    const radiusPx = (typeof r === "object" && r !== null) ? r.radiusPx : r;
    const confidence = (typeof r === "object" && r !== null) ? r.confidence : undefined;
    return { m: idx + 1, radiusPx, confidence };
  }) : rings, sharpScore, quality);

  // Overlay
  $("visionOverlay").style.display = "flex";
  const modeLabel = centerMethod === "backend+centroid" ? " (后端+质心)" : centerMethod === "backend" ? " (后端精化)" : centerMethod === "ai" ? " (AI本地)" : "";
  const qColor = sharpScore > 80 ? "#22c55e" : sharpScore > 60 ? "#f59e0b" : "#ef4444";
  $("overlaySharpness").innerHTML = `清晰度 <span style="color:${qColor}">${sharpScore}</span> · 模式<span style="color:var(--blue)">${modeLabel}</span>`;
  $("overlayRings").textContent = `暗环 ${rings.length || rings.rings?.length || 0} 条`;
  updatePreprocessingPanel(state._lastBackendRings);
  addActivity("图像识别", `检测到 ${rings.length || rings.rings?.length || 0} 条暗环 · ${centerMethod}模式 · 可靠性${quality.grade}(${quality.composite}分)`);

  // Auto-save to library for persistence
  if (state._lastCenter && state.detectedRings.length > 0) {
    // Debounce: avoid saving same result twice
    const hash = `${center.x.toFixed(1)}_${center.y.toFixed(1)}_${state.detectedRings.length}`;
    if (hash !== state._lastAutoSaveHash) {
      state._lastAutoSaveHash = hash;
      saveCurrentToLibrary().then(() => {
        console.log('[AutoSave] Analysis saved to library');
      }).catch(e => console.warn("[AutoSave] Failed:", e));
    }
  }

}

function estimateCenter(data, w, h) {
  let sumX = 0, sumY = 0, weightSum = 0;
  for (let y = Math.floor(h * .15); y < h * .85; y += 3) {
    for (let x = Math.floor(w * .15); x < w * .85; x += 3) {
      const i = (y * w + x) * 4;
      const brightness = (data.data[i] + data.data[i + 1] + data.data[i + 2]) / 3;
      const weight = 255 - brightness;
      sumX += x * weight;
      sumY += y * weight;
      weightSum += weight;
    }
  }
  return weightSum ? { x: sumX / weightSum, y: sumY / weightSum } : { x: w / 2, y: h / 2 };
}

function radialProfile(data, w, h, cx, cy) {
  const maxR = Math.floor(Math.min(cx, cy, w - cx, h - cy));
  const sums = new Array(maxR).fill(0);
  const counts = new Array(maxR).fill(0);
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const r = Math.floor(Math.hypot(x - cx, y - cy));
      if (r < maxR) {
        const i = (y * w + x) * 4;
        sums[r] += (data.data[i] + data.data[i + 1] + data.data[i + 2]) / 3;
        counts[r] += 1;
      }
    }
  }
  return sums.map((sum, idx) => counts[idx] ? sum / counts[idx] : 255);
}

function detectDarkRings(profile, mlScores = null) {
  const smooth = profile.map((_, i) => {
    let sum = 0, count = 0;
    for (let j = i - 3; j <= i + 3; j++) {
      if (profile[j] !== undefined) { sum += profile[j]; count++; }
    }
    return sum / count;
  });
  const rings = [];
  for (let i = 12; i < smooth.length - 12; i++) {
    const isMin = smooth[i] < smooth[i - 5] && smooth[i] < smooth[i + 5] && smooth[i] < 155;
    // ML boost: if model available, require ML confidence > 0.25 at ring position
    const mlOk = !mlScores || mlScores[i] > 0.25;
    if (isMin && mlOk && (!rings.length || i - rings[rings.length - 1] > 14)) rings.push(i);
    // Also detect rings that ML strongly supports even if threshold is borderline
    if (!isMin && mlScores && mlScores[i] > 0.7 && smooth[i] < 175
        && smooth[i] < smooth[i - 4] && smooth[i] < smooth[i + 4]
        && (!rings.length || i - rings[rings.length - 1] > 14)) rings.push(i);
  }
  return rings;
}

function metric(label, value) {
  return `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`;
}

function renderDataTable() {
  const mode = $("dataMode").value;
  $("dataHead").innerHTML = mode === "diameter"
    ? "<tr><th>第m个</th><th>直径 D / mm</th><th>备注</th></tr>"
    : "<tr><th>第m个</th><th>左读数 / mm</th><th>右读数 / mm</th><th>备注</th></tr>";
  if (!$("dataBody").children.length) seedData();
}

function rowTemplate(m = "", a = "", b = "", mode = $("dataMode").value) {
  if (mode === "diameter") {
    return `<td><input data-field="m" type="number" value="${m}"></td><td><input data-field="d" type="number" step="0.001" value="${a}"></td><td><input data-field="note" value="${b}"></td>`;
  }
  return `<td><input data-field="m" type="number" value="${m}"></td><td><input data-field="left" type="number" step="0.001" value="${a}"></td><td><input data-field="right" type="number" step="0.001" value="${b}"></td><td><input data-field="note"></td>`;
}

function addDataRow(m = "", a = "", b = "") {
  const tr = document.createElement("tr");
  tr.innerHTML = rowTemplate(m, a, b);
  $("dataBody").appendChild(tr);
}

function seedData() {
  $("dataBody").innerHTML = "";
  const R = CONFIG.REF_R;
  const lambda = 589.3e-6;
  for (let m = 5; m <= 25; m += 2) {
    const d = Math.sqrt(4 * R * lambda * m) * (1 + (Math.random() - 0.5) * 0.006);
    addDataRow(m, d.toFixed(3), "");
  }
  addActivity("示例数据", "已填入牛顿环直径数据");
}

function readDataRows() {
  const mode = $("dataMode").value;
  return [...$("dataBody").querySelectorAll("tr")].map((row) => {
    const m = Number(row.querySelector("[data-field='m']")?.value);
    let d = NaN;
    if (mode === "diameter") d = Number(row.querySelector("[data-field='d']")?.value);
    else {
      const left = Number(row.querySelector("[data-field='left']")?.value);
      const right = Number(row.querySelector("[data-field='right']")?.value);
      d = Math.abs(left - right);
    }
    return { m, d };
  }).filter((row) => Number.isFinite(row.m) && Number.isFinite(row.d) && row.d > 0);
}

function linearFit(rows) {
  const n = rows.length;
  const xs = rows.map((r) => r.m);
  const ys = rows.map((r) => r.d * r.d);
  const sx = xs.reduce((a, b) => a + b, 0);
  const sy = ys.reduce((a, b) => a + b, 0);
  const sxx = xs.reduce((a, b) => a + b * b, 0);
  const sxy = xs.reduce((sum, x, i) => sum + x * ys[i], 0);
  const denom = n * sxx - sx * sx;
  const slope = (n * sxy - sx * sy) / denom;
  const intercept = (sy - slope * sx) / n;
  const yMean = sy / n;
  const residuals = ys.map((y, i) => y - (slope * xs[i] + intercept));
  const ssRes = residuals.reduce((a, b) => a + b * b, 0);
  const ssTot = ys.reduce((a, y) => a + (y - yMean) ** 2, 0);
  const r2 = 1 - ssRes / ssTot;
  const lambdaMm = Number($("dataLambda").value) * 1e-6;
  const R = slope / (4 * lambdaMm) / 1000;  // mm -> m
  const rmse = Math.sqrt(ssRes / Math.max(1, n - 2));
  return { n, slope, intercept, r2, R, residuals, rmse, rows };
}

function runFit() {
  const rows = readDataRows();
  if (rows.length < 3) {
    $("diagnosisBox").textContent = "至少需要3组有效数据才能拟合。";
    return null;
  }
  const result = linearFit(rows);
  state.lastFit = result;
  state.fits += 1;
  $("fitQuality").textContent = `R²=${result.r2.toFixed(5)}`;
  renderFitResult(result);
  drawFit(result);
  addActivity("最小二乘拟合", `R=${result.R.toFixed(4)} m，R²=${result.r2.toFixed(5)}`);
  return result;
}

function runDifference() {
  const rows = readDataRows().sort((a, b) => a.m - b.m);
  if (rows.length < 4) {
    $("diagnosisBox").textContent = "计算R至少需要4组数据。";
    return;
  }
  const half = Math.floor(rows.length / 2);
  const lambdaMm = Number($("dataLambda").value) * 1e-6;
  const values = [];
  for (let i = 0; i < half; i++) {
    const a = rows[i];
    const b = rows[rows.length - half + i];
    const k = b.m - a.m;
    if (k > 0) values.push(((b.d * b.d) - (a.d * a.d)) / (4 * lambdaMm * k) / 1000);  // mm -> m
  }
  const avg = values.reduce((a, b) => a + b, 0) / values.length;
  const sd = Math.sqrt(values.reduce((s, v) => s + (v - avg) ** 2, 0) / Math.max(1, values.length - 1));
  $("diagnosisBox").innerHTML = `<strong>计算半径R</strong><br>R = ${avg.toFixed(4)} m，标准差 = ${sd.toFixed(4)} m，共使用 ${values.length} 组数据。`;
  addActivity("计算半径R", `R=${avg.toFixed(4)} m`);
}

function renderFitResult(result) {
  const maxResidual = Math.max(...result.residuals.map((v) => Math.abs(v)));
  const suspect = result.rows
    .map((row, idx) => ({ ...row, residual: result.residuals[idx] }))
    .filter((row) => Math.abs(row.residual) > result.rmse * 2.2);
  $("fitMetrics").innerHTML = [
    metric("曲率半径 R", `${result.R.toFixed(5)} m`),
    metric("斜率 a", `${result.slope.toFixed(6)} mm²/级`),
    metric("截距 b", `${result.intercept.toFixed(6)} mm²`),
    metric("最大残差", `${maxResidual.toExponential(2)} mm²`)
  ].join("");

  // ===== DEEP ROOT CAUSE REASONING ENGINE =====
  const diagnosis = analyzeRootCauses(result, suspect);
  $("diagnosisBox").innerHTML = diagnosis;
}

function analyzeRootCauses(result, suspect) {
  const { n, slope, intercept, r2, residuals, rmse, rows } = result;
  const causes = [];
  const lambda = Number($("dataLambda").value) * 1e-6;
  const expectedSlope = 4 * 1.02 * lambda; // Rough expected slope for R≈1m

  // ---- 0. Overall quality assessment ----
  let qualityTag, qualityColor;
  if (r2 > 0.999)      { qualityTag = "优秀"; qualityColor = "ok"; }
  else if (r2 > 0.997) { qualityTag = "良好"; qualityColor = "ok"; }
  else if (r2 > 0.99)  { qualityTag = "一般"; qualityColor = "warn"; }
  else                 { qualityTag = "较差"; qualityColor = "error"; }

  // ---- 1. Residual pattern analysis ----
  const xs = rows.map(r => r.m);
  const ms = xs;

  // 1a: Trend test — do residuals systematically increase/decrease with m?
  let trendSum = 0;
  for (let i = 1; i < residuals.length; i++) {
    trendSum += Math.sign(residuals[i] - residuals[i - 1]);
  }
  const hasTrend = Math.abs(trendSum) >= residuals.length * 0.65;
  const trendDir = trendSum > 0 ? "递增" : "递减";

  // 1b: Zigzag test — alternating sign pattern suggests counting errors
  let signChanges = 0;
  for (let i = 1; i < residuals.length; i++) {
    if (Math.sign(residuals[i]) !== Math.sign(residuals[i - 1]) && Math.abs(residuals[i]) > rmse * 0.5) {
      signChanges++;
    }
  }
  const hasZigzag = signChanges >= residuals.length * 0.5;

  // 1c: Clustered residuals — group of consecutive same-sign residuals
  let maxRun = 0, currentRun = 1;
  for (let i = 1; i < residuals.length; i++) {
    if (Math.sign(residuals[i]) === Math.sign(residuals[i - 1])) {
      currentRun++;
    } else {
      maxRun = Math.max(maxRun, currentRun);
      currentRun = 1;
    }
  }
  maxRun = Math.max(maxRun, currentRun);
  const hasCluster = maxRun >= 3;

  // 1d: Outlier detection — points beyond 3σ
  const outliers = rows.filter((_, i) => Math.abs(residuals[i]) > rmse * 3);

  // ---- 2. Systematic error diagnosis ----

  // 2a: Intercept analysis — large intercept indicates center contact / system offset
  const interceptRatio = Math.abs(intercept) / Math.abs(slope);
  let interceptSeverity = "normal";
  if (interceptRatio > 5) interceptSeverity = "severe";
  else if (interceptRatio > 2) interceptSeverity = "moderate";

  // 2b: Slope deviation from expected
  const slopeDev = Math.abs(slope - expectedSlope) / expectedSlope;

  // 2c: Scatter analysis — RMSE relative to slope
  const scatterRatio = rmse / Math.abs(slope);

  // ---- 3. Root cause inference ----
  const rootCauses = [];

  // Cause: Intercept bias → center contact issue
  if (interceptSeverity === "severe") {
    rootCauses.push({
      cause: "中心接触不良或系统偏移",
      severity: "error",
      detail: `截距 b=${intercept.toExponential(2)} mm²，相当于偏离原点${(interceptRatio*100).toFixed(0)}%的斜率跨度。平凸透镜与平板玻璃可能未紧密接触，或存在灰尘颗粒，导致中心附近的空气膜厚度不为零。`,
      fix: "清洁牛顿环仪接触面，重新轻压透镜使其与平板贴合；若仪器本身存在系统偏移，在报告中记录截距值作为修正项。"
    });
  } else if (interceptSeverity === "moderate") {
    rootCauses.push({
      cause: "截距轻微偏大",
      severity: "warn",
      detail: `截距 b=${intercept.toExponential(2)} mm²，可能存在轻微的中心接触偏移或读数零点未校准。`,
      fix: "检查读数显微镜零位是否正确，确认牛顿环仪安装稳固。"
    });
  }

  // Cause: Residual trend → ring order / counting error
  if (hasTrend && outliers.length > 0) {
    rootCauses.push({
      cause: "第m个环可能存在系统偏差",
      severity: "error",
      detail: `残差随第m个呈${trendDir}趋势，且存在${outliers.length}个离群点。若趋势为递增，可能是漏数了中间某个暗环（后续环的D²值整体偏小）；若趋势为递减，可能是多数了某个。`,
      fix: `回到原始图像，重点检查m=${outliers.map(o => o.m).join("、")}附近的环纹，确认第m个标注是否准确。建议在图像识别模块中查看标注结果。`
    });
  } else if (hasTrend) {
    rootCauses.push({
      cause: `残差呈${trendDir}趋势，数据存在系统偏差`,
      severity: "warn",
      detail: "残差不是随机分布而是随第m个单调变化，说明测量过程存在系统性的累积偏差。",
      fix: "检查是否所有环的读数都偏在同一侧（如叉丝始终略偏向环的某一侧），或测微鼓轮存在空程差。"
    });
  }

  // Cause: Zigzag pattern → counting / identification errors
  if (hasZigzag) {
    rootCauses.push({
      cause: "暗环第m个可能存在跳变错误",
      severity: "error",
      detail: `残差符号频繁交替（${signChanges}次符号变化/${residuals.length}个数据点），说明相邻环的测量值波动异常。典型原因是部分环被重复计数或遗漏，也可能是第m个较大处环纹密集难以辨识导致读数随机跳变。`,
      fix: "在图像识别结果中逐环核对，特别注意环间距较小的区域（m>20）。建议使用摄像头的实时检测功能辅助判断暗环位置。"
    });
  }

  // Cause: Large scatter → reading inconsistency
  if (scatterRatio > 0.015) {
    rootCauses.push({
      cause: "读数重复性差，随机误差较大",
      severity: "warn",
      detail: `RMSE=${rmse.toExponential(2)} mm²，数据点相对拟合直线离散度偏高。可能原因：十字叉丝未严格切准暗环最暗处、目镜视差未消除、环境振动导致条纹漂移。`,
      fix: "多次测量同一暗环取平均；测量前确认消除了目镜视差（移动眼睛时叉丝与环无相对移动）；等待环境稳定后再读数。"
    });
  }

  // Cause: Outlier points
  if (outliers.length === 1) {
    rootCauses.push({
      cause: `m=${outliers[0].m} 级暗环数据异常`,
      severity: "warn",
      detail: `该点残差达到 ${Math.abs(result.residuals[ms.indexOf(outliers[0].m)]).toExponential(2)}，超过3倍RMSE。可能是该级读数时发生了操作失误（如鼓轮反转、读错刻度）。`,
      fix: `建议剔除m=${outliers[0].m}的数据后重新拟合，观察R²是否显著提升。若剔除后拟合质量大幅改善，可确认该点为操作失误。`
    });
  } else if (outliers.length >= 2) {
    rootCauses.push({
      cause: `存在${outliers.length}个显著异常数据点`,
      severity: "error",
      detail: `异常点位于 m=${outliers.map(o => o.m).join("、")}，偏离拟合直线超过3σ。多个异常点通常不是偶然失误，而指向系统性的操作问题或环纹识别错误。`,
      fix: "建议先排除这些异常点重新拟合，然后对比两次拟合的R值差异。若排除后R更接近理论值且R²明显提高，说明原始数据确实存在操作问题。"
    });
  }

  // Cause: R² too low → fundamental quality issue
  if (r2 < 0.99) {
    rootCauses.push({
      cause: "线性关系偏弱，数据整体可信度不足",
      severity: "error",
      detail: `R²=${r2.toFixed(5)}，D²-m的理论线性关系未得到充分验证。在理想实验条件下R²通常应>0.998。`,
      fix: "从基础操作开始排查：钠光灯是否充分预热（≥10分钟）、45°半反镜角度是否正确、读数显微镜调焦是否精确、暗环第m个是否从中心向外正确计数。"
    });
  }

  // ---- 4. Calculate error contribution ranking ----
  const errorContributions = [];
  const totalResidualPower = residuals.reduce((s, r) => s + r * r, 0);

  if (interceptRatio > 2) {
    const interceptPower = intercept * intercept * n / totalResidualPower;
    errorContributions.push({ name: "截距/系统偏移", pct: Math.round(Math.min(80, interceptPower * 100)) });
  }
  if (hasTrend || hasZigzag) {
    errorContributions.push({ name: "第m个识别错误", pct: hasZigzag && hasTrend ? 45 : 30 });
  }
  if (scatterRatio > 0.01) {
    errorContributions.push({ name: "读数随机误差", pct: Math.round(Math.min(60, scatterRatio * 1000)) });
  }

  // Sort by contribution
  errorContributions.sort((a, b) => b.pct - a.pct);

  // ---- 5. Build diagnosis HTML ----
  let html = `<span class="diag-tag ${qualityColor}">拟合质量：${qualityTag}</span>`;
  html += `<span style="font-size:13px;color:var(--muted);margin-left:8px">R²=${r2.toFixed(5)} · RMSE=${rmse.toExponential(2)} · n=${n}</span>`;
  html += `<div style="margin-top:12px"></div>`;

  // Error contribution bars
  if (errorContributions.length) {
    html += `<div class="diag-section"><h4>📊 误差来源占比估计</h4>`;
    errorContributions.forEach(ec => {
      const barColor = ec.pct > 40 ? "var(--red)" : ec.pct > 20 ? "#d97706" : "var(--muted)";
      html += `<div class="diag-bar"><span style="width:110px;font-size:12px;color:var(--muted)">${ec.name}</span><span style="flex:1;background:#e5e7eb;border-radius:4px;height:8px;display:inline-block"><span style="display:block;width:${ec.pct}%;height:8px;border-radius:4px;background:${barColor}"></span></span><span style="width:36px;text-align:right;font-size:13px;font-weight:700">${ec.pct}%</span></div>`;
    });
    html += `</div>`;
  }

  // Root cause cards
  html += `<div class="diag-section"><h4>🔍 根本原因推理（${rootCauses.length}项）</h4>`;
  rootCauses.forEach((rc, idx) => {
    html += `<div style="margin-bottom:10px;padding:10px;background:#fff;border-radius:6px;border-left:3px solid ${rc.severity==='error'?'var(--red)':'var(--gold)'}">`;
    html += `<span class="diag-tag ${rc.severity==='error'?'error':'warn'}">${rc.severity==='error'?'严重':'注意'}</span>`;
    html += `<strong>${idx+1}. ${rc.cause}</strong>`;
    html += `<p style="margin:6px 0;font-size:13px;color:#4a5568">${rc.detail}</p>`;
    html += `<p style="margin:0;font-size:13px;color:#065f46"><strong>建议：</strong>${rc.fix}</p>`;
    html += `</div>`;
  });
  html += `</div>`;

  // Suspect data table
  if (suspect.length || outliers.length) {
    html += `<div class="diag-section"><h4>⚠️ 数据质量详情</h4>`;
    html += `<table class="diag-table"><thead><tr><th>第m个</th><th>D² (mm²)</th><th>残差</th><th>σ倍数</th><th>状态</th></tr></thead><tbody>`;
    rows.forEach((row, i) => {
      const res = residuals[i];
      const sigmaMult = Math.abs(res) / rmse;
      const isSuspect = sigmaMult > 2.2;
      const isOutlier = sigmaMult > 3;
      const rowClass = isOutlier ? "suspect" : isSuspect ? "normal" : "";
      const status = isOutlier ? "⚠ 异常" : isSuspect ? "？可疑" : "✓";
      html += `<tr class="${rowClass}"><td>${row.m}</td><td>${(row.d*row.d).toFixed(5)}</td><td>${res.toExponential(2)}</td><td>${sigmaMult.toFixed(1)}σ</td><td>${status}</td></tr>`;
    });
    html += `</tbody></table></div>`;
  }

  // Quick actions
  html += `<div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">`;
  if (outliers.length) {
    const outlierMs = outliers.map(o => o.m);
    html += `<button class="small-btn" style="background:var(--red)" id="excludeOutliersBtn">剔除异常点(m=${outlierMs.join(",")})重新拟合</button>`;
  }
  html += `<button class="small-btn secondary" id="compareRefBtn">对比理论值 R=${CONFIG.REF_R}m</button>`;
  html += `</div>`;

  return html;
}

function drawFit(result = state.lastFit) {
  const canvas = $("fitCanvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#dbe2e8";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const y = 40 + i * 64;
    ctx.beginPath();
    ctx.moveTo(58, y);
    ctx.lineTo(canvas.width - 24, y);
    ctx.stroke();
  }
  if (!result) {
    ctx.fillStyle = "#687483";
    ctx.font = "18px Microsoft YaHei";
    ctx.fillText("完成拟合后显示 D²-m 线性图", 230, 210);
    return;
  }
  const xs = result.rows.map((r) => r.m);
  const ys = result.rows.map((r) => r.d * r.d);
  const minX = Math.min(...xs) - 1;
  const maxX = Math.max(...xs) + 1;
  const minY = Math.min(...ys, result.slope * minX + result.intercept);
  const maxY = Math.max(...ys, result.slope * maxX + result.intercept);
  const px = (x) => 58 + ((x - minX) / (maxX - minX)) * (canvas.width - 90);
  const py = (y) => canvas.height - 44 - ((y - minY) / (maxY - minY)) * (canvas.height - 88);
  ctx.strokeStyle = "#2864ad";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(px(minX), py(result.slope * minX + result.intercept));
  ctx.lineTo(px(maxX), py(result.slope * maxX + result.intercept));
  ctx.stroke();
  result.rows.forEach((row) => {
    ctx.fillStyle = "#168074";
    ctx.beginPath();
    ctx.arc(px(row.m), py(row.d * row.d), 5, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = "#314052";
  ctx.font = "13px Microsoft YaHei";
  ctx.fillText("m", canvas.width - 38, canvas.height - 18);
  ctx.fillText("D²", 18, 34);
}

function importVisionData() {
  if (!state.detectedRings.length) {
    $("diagnosisBox").textContent = "还没有图像识别结果。请先在“图像识别”里分析图片。";
    return;
  }
  const scale = Number($("pixelScale").value);
  $("dataMode").value = "diameter";
  $("dataBody").innerHTML = "";
  state.detectedRings.slice(0, 12).forEach((r, idx) => {
    addDataRow(idx + 1, (r.radiusPx * 2 * scale).toFixed(3), "图像导入");
  });
  renderDataTable();
  addActivity("导入识别数据", `导入 ${Math.min(12, state.detectedRings.length)} 组直径`);
}

function importSampleToFit(sampleId) {
  const sample = state.samples.find(s => s.id === sampleId);
  if (!sample) return;
  const a = sample.annotations || {};
  const rings = (a.rings && a.rings.length) ? a.rings : (sample.metadata.autoRings || []);
  if (!rings.length) { alert("该样本没有暗环数据。"); return; }
  let scale = a.pixelScale || 0.01;
  switchView("data");
  $("dataMode").value = "diameter";
  $("dataBody").innerHTML = "";
  const ringList = rings.slice(0, 12).filter(r => (r.radius || r.radiusPx || 0) > 0);
  ringList.forEach((r, idx) => {
    const px = r.radius || r.radiusPx || 0;
    addDataRow(idx + 1, (px * 2 * scale).toFixed(3), "样本#" + sampleId);
  });
  renderDataTable();
  addActivity("样本库导入", `样本 #${sampleId}: ${ringList.length} 组直径`);
}

function refreshSampleDropdown() {
  const sel = $("sampleImportSelect");
  if (!sel) return;
  sel.innerHTML = '<option value="">📚 从样本库导入…</option>';
  (state.samples || []).forEach(s => {
    const opt = document.createElement("option");
    opt.value = s.id;
    const a = s.annotations || {};
    const rings = (a.rings && a.rings.length) ? a.rings : (s.metadata?.autoRings || []);
    opt.textContent = `样本 #${s.id} (${rings.length}环)`;
    sel.appendChild(opt);
  });
}

function exportCsvTable() {
  const rows = readDataRows();
  if (!rows.length) { alert("表格无数据可导出。"); return; }
  const lambda = Number($("dataLambda").value);
  let csv = "第m个,直径D(mm),D平方(mm^2)\n";
  rows.forEach(r => { csv += `${r.m},${r.d.toFixed(3)},${(r.d*r.d).toFixed(5)}\n`; });
  csv += `\n波长,${lambda} nm\n`;
  if (state.lastFit) csv += `R(最小二乘),${state.lastFit.R.toFixed(5)} m\n`;
  const blob = new Blob(["\uFEFF"+csv], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "牛顿环数据_" + new Date().toISOString().slice(0,10) + ".csv";
  a.click();
  URL.revokeObjectURL(a.href);
  addActivity("导出表格", `CSV ${rows.length} 行`);
}

function exportFitChart() {
  const canvas = $("fitCanvas");
  if (!canvas || canvas.width === 0) { alert("请先执行拟合。"); return; }
  canvas.toBlob(blob => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "牛顿环拟合图_" + new Date().toISOString().slice(0,10) + ".png";
    a.click();
    URL.revokeObjectURL(a.href);
  });
  addActivity("导出图片", "拟合图 PNG");
}

function generateReport() {
  const fit = state.lastFit || runFit();
  if (!fit) return;
  const score = scoreExperiment(fit);
  state.reports += 1;
  $("scoreValue").textContent = score.total;
  $("rubricList").innerHTML = score.items.map((item) =>
    `<div class="rubric-item"><strong>${item.name}：${item.points}分</strong><span>${item.comment}</span></div>`
  ).join("");
  const rowsText = fit.rows.map((r) => `m=${r.m}, D=${r.d.toFixed(3)} mm, D²=${(r.d * r.d).toFixed(5)} mm²`).join("\n");
  $("reportText").value = `牛顿环干涉智能测量实验报告草稿

一、实验目的
观察牛顿环等厚干涉现象，利用暗环直径与第m个的线性关系测量平凸透镜曲率半径，并分析主要误差来源。

二、实验原理
平凸透镜与平面玻璃之间形成厚度逐渐变化的空气薄膜。反射光存在半波损失，暗环满足 2e=mλ。结合几何关系得到 D_m²=4Rλm，因此可通过 D_m²-m 直线拟合求得 R。

三、实验数据
${rowsText}

四、数据处理
采用最小二乘法拟合 D_m²=a m+b。
斜率 a=${fit.slope.toFixed(6)} mm²/级，截距 b=${fit.intercept.toFixed(6)} mm²。
波长 λ=${Number($("dataLambda").value).toFixed(1)} nm，计算得 R=a/(4λ)=${fit.R.toFixed(5)} m。
拟合优度 R²=${fit.r2.toFixed(5)}。

五、误差诊断
${$("diagnosisBox").innerText}

六、结论
本次测得平凸透镜曲率半径约为 ${fit.R.toFixed(5)} m。后续应重点控制读数显微镜视差、鼓轮空程差、暗环第m个识别和单位换算。`;
  addActivity("生成报告", `综合评分 ${score.total} 分`);
  renderDashboard();
}

function scoreExperiment(fit) {
  const items = [];
  let total = 0;
  const dataPoints = Math.min(20, fit.n * 2);
  items.push({ name: "数据完整性", points: dataPoints, comment: fit.n >= 10 ? "数据点较充分。" : "建议增加暗环第m个数量。" });
  total += dataPoints;
  const fitPoints = fit.r2 > 0.998 ? 30 : fit.r2 > 0.99 ? 24 : fit.r2 > 0.97 ? 18 : 12;
  items.push({ name: "线性拟合质量", points: fitPoints, comment: `R²=${fit.r2.toFixed(5)}。` });
  total += fitPoints;
  const interceptPenalty = Math.abs(fit.intercept) < fit.slope * 2 ? 20 : 14;
  items.push({ name: "系统误差控制", points: interceptPenalty, comment: Math.abs(fit.intercept) < fit.slope * 2 ? "截距处于可接受范围。" : "截距较大，应检查中心接触和读数偏移。" });
  total += interceptPenalty;
  const analysisPoints = $("diagnosisBox").innerText.length > 30 ? 20 : 12;
  items.push({ name: "误差分析", points: analysisPoints, comment: "已生成残差和操作误差诊断。" });
  total += analysisPoints;
  const reportPoints = 10;
  items.push({ name: "报告表达", points: reportPoints, comment: "报告包含目的、原理、数据、处理与结论。" });
  total += reportPoints;
  return { total: Math.min(100, total), items };
}

function addKnowledge() {
  const text = $("knowledgeInput").value.trim();
  if (!text) return;
  state.customKnowledge.push({
    type: "教师补充",
    source: "本地输入",
    topic: text.slice(0, 20),
    content: text
  });
  $("knowledgeInput").value = "";
  renderKnowledge();
  addActivity("补充知识库", text.slice(0, 28));
}

function renderKnowledge() {
  $("kbCount").textContent = String(knowledgeBase.length + state.customKnowledge.length);
  const all = [...knowledgeBase, ...state.customKnowledge];
  $("knowledgeList").innerHTML = all.map((item) =>
    `<div class="knowledge-item"><strong>${item.type} · ${item.source}</strong><p>${escapeHtml(item.content)}</p></div>`
  ).join("");
}

function renderDashboard() {
  $("dashQuestions").textContent = state.questions;
  $("dashFits").textContent = state.fits;
  $("dashReports").textContent = state.reports;
  $("dashAvgR").textContent = state.lastFit ? `${state.lastFit.R.toFixed(3)} m` : "--";
  $("activityTimeline").innerHTML = state.activities.length
    ? state.activities.map((a) => `<div class="activity-item"><strong>${a.time} ${escapeHtml(a.title)}</strong><span>${escapeHtml(a.detail)}</span></div>`).join("")
    : `<div class="activity-item"><strong>暂无记录</strong><span>完成问答、识别、拟合或报告后会显示在这里。</span></div>`;
}

function exportState() {
  const payload = {
    exportedAt: new Date().toISOString(),
    counters: { questions: state.questions, fits: state.fits, reports: state.reports },
    lastFit: state.lastFit ? {
      R: state.lastFit.R,
      r2: state.lastFit.r2,
      slope: state.lastFit.slope,
      intercept: state.lastFit.intercept
    } : null,
    detectedRings: state.detectedRings,
    report: $("reportText").value
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "newton-rings-platform-record.json";
  a.click();
  URL.revokeObjectURL(url);
}

function loadImageFile(file) {
  const img = new Image();
  img.onload = () => {
    const temp = document.createElement("canvas");
    temp.width = img.width;
    temp.height = img.height;
    temp.getContext("2d").drawImage(img, 0, 0);
    analyzeImage(temp);
  };
  img.src = URL.createObjectURL(file);
}

// ===== WEBCAM REAL-TIME DETECTION =====

function computeSharpness(imageData, w, h) {
  // Laplacian variance — standard no-reference sharpness metric
  let sum = 0, sumSq = 0, count = 0;
  const d = imageData.data;
  const kernel = [0, 1, 0, 1, -4, 1, 0, 1, 0];
  for (let y = 2; y < h - 2; y += 3) {
    for (let x = 2; x < w - 2; x += 3) {
      let lap = 0;
      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const idx = ((y + ky) * w + (x + kx)) * 4;
          const gray = (d[idx] + d[idx + 1] + d[idx + 2]) / 3;
          lap += gray * kernel[(ky + 1) * 3 + (kx + 1)];
        }
      }
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  if (!count) return 0;
  const variance = (sumSq - (sum * sum) / count) / count;
  return variance;
}

function sharpnessToScore(variance) {
  const raw = Math.min(100, Math.max(0, variance * 1.6));
  return Math.round(raw);
}

// ===== BACKEND AI CLIENT (Phase 5) =====
// Falls back to client-side inference when backend is unavailable.

const API_BASE = "http://localhost:18080";
let _backendAvailable = false;
let _backendCheckDone = false;

async function checkBackend() {
  try {
    const resp = await fetch(API_BASE + "/api/health", { signal: AbortSignal.timeout(2000) });
    const data = await resp.json();
    _backendAvailable = data.status === "ok";
    if (_backendAvailable) {
      console.log("[API] Backend available: v" + data.version + " | models:", data.models);
      addActivity("后端连接", `服务 v${data.version} 已就绪`);
    }
  } catch (e) {
    _backendAvailable = false;
    console.log("[API] Backend not available — using client-side inference");
  }
  _backendCheckDone = true;
}

async function apiAnalyze(canvas, opts) {
  /* Send canvas image to backend for full analysis. Returns { quality, center, rings } or null.
     opts.stages       — attach the v7 preprocessing stage images (base64 PNG)
     opts.legacyRings  — also return the v6 ring MLP under ring_mlp_legacy */
  if (!_backendAvailable) return null;
  try {
    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
    const body = { image: dataUrl };
    if (opts && opts.stages) body.stages = true;
    if (opts && opts.legacyRings) body.legacy_rings = true;
    const resp = await fetch(API_BASE + "/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(opts && opts.stages ? 30000 : 15000)
    });
    if (!resp.ok) return null;
    return await resp.json();
  } catch (e) {
    console.warn("[API] Request failed:", e.message);
    return null;
  }
}

async function apiQuality(canvas) {
  if (!_backendAvailable) return null;
  try {
    const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
    const resp = await fetch(API_BASE + "/api/quality", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
      signal: AbortSignal.timeout(10000)
    });
    if (!resp.ok) return null;
    return await resp.json();
  } catch (e) { return null; }
}

// ===== AI QUALITY CLASSIFICATION MODEL (Phase 2) =====
// Pure-JS neural network inference — no dependencies

let _qualityModel = null;

async function loadQualityModel() {
  try {
    const resp = await fetch("./models/quality_model.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    _qualityModel = await resp.json();
    console.log(`[AI] Quality model loaded: ${_qualityModel.model.class_names.join(", ")}`);
  } catch (e) {
    console.warn("[AI] Quality model not available — using rule-based assessment only.", e.message);
  }
}

function aiQualityPredict(features6) {
  /* Pure-JS forward pass: 6 features → hidden (ReLU) → 4-class softmax.
     Matches Python SmallNet architecture and normalization. */
  if (!_qualityModel) return null;
  const { model, normalization } = _qualityModel;
  const { input_size, hidden_size, n_classes, W1, b1, W2, b2, class_names } = model;

  // 1. Z-score normalize
  const norm = features6.map((v, i) => (v - normalization.mean[i]) / normalization.std[i]);

  // 2. Hidden layer: ReLU(W1 @ norm + b1)
  const hidden = new Array(hidden_size);
  for (let j = 0; j < hidden_size; j++) {
    let sum = b1[0][j];
    for (let i = 0; i < input_size; i++) sum += norm[i] * W1[i][j];
    hidden[j] = Math.max(0, sum);
  }

  // 3. Output layer: W2 @ hidden + b2
  const logits = new Array(n_classes);
  for (let k = 0; k < n_classes; k++) {
    let sum = b2[0][k];
    for (let j = 0; j < hidden_size; j++) sum += hidden[j] * W2[j][k];
    logits[k] = sum;
  }

  // 4. Softmax
  const maxL = Math.max(...logits);
  const exp = logits.map(v => Math.exp(v - maxL));
  const sumExp = exp.reduce((a, b) => a + b, 0);
  const probs = exp.map(v => v / sumExp);

  const bestIdx = probs.indexOf(Math.max(...probs));
  return {
    class: class_names[bestIdx],
    probabilities: probs,
    confidence: probs[bestIdx],
    usable: class_names[bestIdx] === "clean"
  };
}

// ===== AI CENTER DETECTION MODEL (Phase 3) =====
// Pure-JS MLP: 32×32 grayscale → 1024 → 64 → 24 → 2 → Sigmoid
// Output (cx, cy) normalized to [0, 1] in 32×32 grid

let _centerModel = null;

async function loadCenterModel() {
  try {
    const resp = await fetch("./models/center_model.json");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    _centerModel = await resp.json();
    console.log("[AI] Center model loaded:", _centerModel.model._arch.input_size + " inputs");
  } catch (e) {
    console.warn("[AI] Center model not available — using centroid fallback.", e.message);
  }
}

function downsampleTo32(imageData, w, h) {
  /* Downsample image to 32×32 grayscale normalized to [0, 1]. */
  const out = new Float32Array(1024);
  const xScale = w / 32;
  const yScale = h / 32;
  const d = imageData.data;

  for (let y = 0; y < 32; y++) {
    const sy = Math.floor(y * yScale);
    const ey = Math.floor((y + 1) * yScale);
    for (let x = 0; x < 32; x++) {
      const sx = Math.floor(x * xScale);
      const ex = Math.floor((x + 1) * xScale);
      let sum = 0, count = 0;
      for (let py = sy; py <= ey && py < h; py++) {
        for (let px = sx; px <= ex && px < w; px++) {
          const idx = (py * w + px) * 4;
          sum += (d[idx] + d[idx + 1] + d[idx + 2]) / 3;
          count++;
        }
      }
      out[y * 32 + x] = count ? sum / count / 255 : 0;
    }
  }
  return out;
}

function centerMLPForward(pixels) {
  /* MLP forward pass: 1024 > 64(ReLU) > 24(ReLU) > 2(Sigmoid).
     pixels: Float32Array of 1024 values [0, 1]. Returns [cx, cy] in [0, 1]. */
  const m = _centerModel.model;
  const S = 1024, H1 = 64, H2 = 24, O = 2;

  // Layer 1: 1024 -> 64, ReLU
  const a1 = new Float32Array(H1);
  for (let j = 0; j < H1; j++) {
    let s = m.b1[j];
    for (let i = 0; i < S; i++) s += pixels[i] * m.W1[i][j];
    a1[j] = Math.max(0, s);
  }

  // Layer 2: 64 -> 24, ReLU
  const a2 = new Float32Array(H2);
  for (let j = 0; j < H2; j++) {
    let s = m.b2[j];
    for (let i = 0; i < H1; i++) s += a1[i] * m.W2[i][j];
    a2[j] = Math.max(0, s);
  }

  // Layer 3: 24 -> 2, Sigmoid
  const z3 = new Float32Array(O);
  for (let j = 0; j < O; j++) {
    let s = m.b3[j];
    for (let i = 0; i < H2; i++) s += a2[i] * m.W3[i][j];
    z3[j] = 1.0 / (1.0 + Math.exp(-s));
  }

  return z3; // [cx, cy] normalized to [0, 1] in 32×32 grid
}

function aiDetectCenter(imageData, w, h) {
  /* Predict ring center using the AI model.
     Returns { x, y } in original image pixel coordinates, or null. */
  if (!_centerModel) return null;
  const pixels = downsampleTo32(imageData, w, h);
  const norm = centerMLPForward(pixels);
  return {
    x: norm[0] * w,   // scale from [0,1] to image width
    y: norm[1] * h    // scale from [0,1] to image height
  };
}

// ===== AI RING SEGMENTATION MODEL (Phase 4) =====
// Sliding-window MLP on radial profile: 31-pixel window > 32 > 16 > 1(Sigmoid)
// Enhances the threshold-based detectDarkRings with ML confidence scores.

let _ringModel = null;
const RING_WINDOW = 15;

async function loadRingModel() {
  try {
    const resp = await fetch("./models/ring_model.json");
    if (!resp.ok) throw new Error("HTTP " + resp.status);
    _ringModel = await resp.json();
    console.log("[AI] Ring model loaded");
  } catch (e) {
    console.warn("[AI] Ring model not available.", e.message);
  }
}

function ringMLPForward(window) {
  /* MLP forward pass: 31 values > 32(ReLU) > 16(ReLU) > 1(Sigmoid).
     window: array-like of 31 values (profile patch). Returns probability in [0,1]. */
  const m = _ringModel.model;
  const H1 = 32, H2 = 16;

  const a1 = new Float32Array(H1);
  for (let j = 0; j < H1; j++) {
    let s = m.b1[j];
    for (let i = 0; i <= 2 * RING_WINDOW; i++) s += window[i] * m.W1[i][j];
    a1[j] = Math.max(0, s);
  }

  const a2 = new Float32Array(H2);
  for (let j = 0; j < H2; j++) {
    let s = m.b2[j];
    for (let i = 0; i < H1; i++) s += a1[i] * m.W2[i][j];
    a2[j] = Math.max(0, s);
  }

  let s3 = m.b3[0];
  for (let i = 0; i < H2; i++) s3 += a2[i] * m.W3[i][0];
  return 1.0 / (1.0 + Math.exp(-s3));
}

function enhanceRingDetection(profile) {
  /* Compute ML-based ring confidence for each radius position.
     profile: array of normalized intensities [0, 1].
     Returns: Float32Array of ring probabilities (same length as profile). */
  if (!_ringModel) return null;

  const L = profile.length;
  const padded = new Float32Array(L + 2 * RING_WINDOW);
  // Edge padding: repeat edge values
  for (let i = 0; i < RING_WINDOW; i++) padded[i] = profile[0];
  for (let i = 0; i < L; i++) padded[i + RING_WINDOW] = profile[i];
  for (let i = 0; i < RING_WINDOW; i++) padded[L + RING_WINDOW + i] = profile[L - 1];

  const scores = new Float32Array(L);
  const window = new Float32Array(2 * RING_WINDOW + 1);
  for (let r = 0; r < L; r++) {
    for (let w = 0; w <= 2 * RING_WINDOW; w++) window[w] = padded[r + w];
    scores[r] = ringMLPForward(window);
  }
  return scores; // probability of being a ring at each radius
}

// ── Multi-metric reliability assessment + AI classification ──
function assessImageQuality(imageData, w, h, rings) {
  const d = imageData.data;

  // 1. Laplacian sharpness
  const lapVar = computeSharpness(imageData, w, h);
  const sharpScore = sharpnessToScore(lapVar);

  // 2. Michelson contrast (central region, most relevant for ring detection)
  let contrastScore = 0;
  {
    const cx = Math.floor(w / 2), cy = Math.floor(h / 2);
    const sampleR = Math.floor(Math.min(w, h) * 0.35);
    let minGray = 255, maxGray = 0;
    let samples = 0;
    for (let y = cy - sampleR; y < cy + sampleR; y += 4) {
      for (let x = cx - sampleR; x < cx + sampleR; x += 4) {
        if (x < 0 || x >= w || y < 0 || y >= h) continue;
        const gray = (d[(y * w + x) * 4] + d[(y * w + x) * 4 + 1] + d[(y * w + x) * 4 + 2]) / 3;
        if (gray < minGray) minGray = gray;
        if (gray > maxGray) maxGray = gray;
        samples++;
      }
    }
    if (samples > 50) {
      const contrast = (maxGray - minGray) / (maxGray + minGray + 1);
      contrastScore = Math.round(Math.min(100, contrast * 200));
    }
  }

  // 3. Ring detectability — how many rings found vs expected
  let ringScore = 0;
  if (rings.length >= 12) ringScore = 100;
  else if (rings.length >= 8) ringScore = 75;
  else if (rings.length >= 5) ringScore = 50;
  else if (rings.length >= 2) ringScore = 25;

  // 4. Edge density — percentage of pixels classified as edge by naive gradient
  let edgeScore = 0;
  {
    let edgePixels = 0, total = 0;
    for (let y = 4; y < h - 4; y += 5) {
      for (let x = 4; x < w - 4; x += 5) {
        const i00 = (y * w + x) * 4;
        const i10 = (y * w + x + 4) * 4;
        const i01 = ((y + 4) * w + x) * 4;
        const gx = (d[i10] + d[i10 + 1] + d[i10 + 2]) / 3 - (d[i00] + d[i00 + 1] + d[i00 + 2]) / 3;
        const gy = (d[i01] + d[i01 + 1] + d[i01 + 2]) / 3 - (d[i00] + d[i00 + 1] + d[i00 + 2]) / 3;
        if (Math.abs(gx) > 15 || Math.abs(gy) > 15) edgePixels++;
        total++;
      }
    }
    const edgeDensity = total ? edgePixels / total : 0;
    edgeScore = Math.round(Math.min(100, edgeDensity * 400));
  }

  // 5. Radial symmetry — how consistent the ring pattern is at different angles
  let symmetryScore = 50;
  if (rings.length >= 6) {
    const cx = Math.floor(w / 2), cy = Math.floor(h / 2);
    const angles = [0, 45, 90, 135];
    const radiusEstimates = angles.map(angle => {
      const rad = angle * Math.PI / 180;
      const rMax = Math.floor(Math.min(w, h) * 0.4);
      const profile = [];
      for (let r = 0; r < rMax; r++) {
        const x = Math.round(cx + r * Math.cos(rad));
        const y = Math.round(cy + r * Math.sin(rad));
        if (x >= 0 && x < w && y >= 0 && y < h) {
          const idx = (y * w + x) * 4;
          profile.push((d[idx] + d[idx + 1] + d[idx + 2]) / 3);
        }
      }
      return detectDarkRings(profile).length;
    });
    const std = Math.sqrt(radiusEstimates.reduce((s, v) => s + (v - radiusEstimates[0]) ** 2, 0) / angles.length);
    symmetryScore = Math.round(Math.max(0, 100 - std * 20));
  }

  // 6. Average brightness (for AI model — detects over/underexposed)
  let brightnessFeat = 50;
  {
    let sum = 0, count = 0;
    for (let y = 0; y < h; y += 4) {
      for (let x = 0; x < w; x += 4) {
        const idx = (y * w + x) * 4;
        sum += (d[idx] + d[idx + 1] + d[idx + 2]) / 3;
        count++;
      }
    }
    brightnessFeat = count ? (sum / count / 255 * 100) : 50;
  }

  // ── AI model inference ──
  const aiFeatures = [sharpScore, contrastScore, edgeScore, ringScore, symmetryScore, brightnessFeat];
  const aiResult = aiQualityPredict(aiFeatures);

  // ── Adjust composite with AI signal ──
  let aiBoost = 0;
  if (aiResult) {
    if (aiResult.class === "clean") aiBoost = 8;
    else if (aiResult.class === "noisy") aiBoost = -4;
    else if (aiResult.class === "blurry") aiBoost = -6;
    else if (aiResult.class === "bad") aiBoost = -12;
  }

  // Composite reliability index (weighted + AI boost)
  const composite = Math.max(0, Math.min(100, Math.round(
    sharpScore * 0.28 +
    contrastScore * 0.22 +
    ringScore * 0.22 +
    edgeScore * 0.08 +
    symmetryScore * 0.08 +
    (aiResult ? aiResult.confidence * 12 : 0) +
    (aiBoost > 0 ? aiBoost : 0)
  )));

  // Reliability grade
  let grade, gradeColor, recommendation;
  if (composite >= 80) {
    grade = "A"; gradeColor = "#065f46";
    recommendation = "图像质量优秀，检测结果高度可信，可直接用于测量。";
  } else if (composite >= 60) {
    grade = "B"; gradeColor = "#92400f";
    recommendation = "图像质量可接受，建议微调焦距或增强光照后重新采集。";
  } else if (composite >= 40) {
    grade = "C"; gradeColor = "#b45309";
    recommendation = "图像质量偏低，环纹检测可能不完整。请调节显微镜调焦旋钮，确保钠光灯充分预热。";
  } else {
    grade = "D"; gradeColor = "#9b1c1c";
    recommendation = "图像质量不足，无法可靠检测暗环。请检查：①钠光灯预热≥10分钟 ②45°半反镜角度 ③显微镜对焦。";
  }

  // Add AI quality badge to recommendation
  let aiBadge = "";
  if (aiResult) {
    const clsLabels = { clean: "可用", blurry: "模糊", noisy: "噪点过多", bad: "不可用" };
    aiBadge = ` [AI: ${clsLabels[aiResult.class] || aiResult.class} ${Math.round(aiResult.confidence * 100)}%]`;
    if (aiResult.class === "bad" && composite > 40) {
      recommendation += " AI模型认为图像存在严重退化（过曝或偏心），建议重新采集。";
    }
  }

  // Build metrics array with AI
  const metrics = [
    { name: "锐度 (Laplacian)", score: sharpScore, weight: 30, detail: `方差=${lapVar.toFixed(1)}` },
    { name: "对比度 (Michelson)", score: contrastScore, weight: 25, detail: `中心区域明暗比` },
    { name: "环纹检出率", score: ringScore, weight: 25, detail: `检出${rings.length}条暗环` },
    { name: "边缘密度", score: edgeScore, weight: 10, detail: `梯度边缘占比` },
    { name: "径向对称性", score: symmetryScore, weight: 10, detail: `多方向一致性` },
  ];
  if (aiResult) {
    const idx = _qualityModel.model.class_names.indexOf(aiResult.class);
    metrics.push({ name: "AI 质量分类", score: Math.round(aiResult.confidence * 100), weight: 12,
      detail: `${aiResult.class} (${aiResult.probabilities.map((p,i) => `${_qualityModel.model.class_names[i]}=${(p*100).toFixed(0)}%`).join(", ")})` });
  }

  return {
    composite, grade, gradeColor, recommendation: recommendation + aiBadge,
    aiResult, aiFeatures,
    metrics
  };
}

async function startWebcam() {
  try {
    const video = $("webcamVideo");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" }
    });
    video.srcObject = stream;
    state.webcamStream = stream;
    state.webcamRunning = true;

    $("webcamStatus").style.display = "flex";
    $("webcamStatus").querySelector(".live-dot").classList.add("active");
    $("webcamInfo").textContent = "摄像头已连接 · 实时检测中";
    $("uploadZone").style.display = "none";
    $("webcamToggleBtn").textContent = "⏹ 停止摄像头";
    $("visionModePill").textContent = "实时检测";
    $("webcamToggleBtn").classList.add("secondary");

    // Wait for video metadata
    await new Promise(r => { video.onloadedmetadata = r; });
    video.play();
    webcamLoop();
    addActivity("开启摄像头", "实时检测模式");
  } catch (err) {
    alert("无法访问摄像头: " + err.message);
    stopWebcam();
  }
}

function stopWebcam() {
  state.webcamRunning = false;
  if (state.webcamAnimId) {
    cancelAnimationFrame(state.webcamAnimId);
    state.webcamAnimId = null;
  }
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach(t => t.stop());
    state.webcamStream = null;
  }
  $("webcamVideo").srcObject = null;
  $("webcamStatus").style.display = "none";
  $("webcamStatus").querySelector(".live-dot").classList.remove("active");
  $("uploadZone").style.display = "grid";
  $("webcamToggleBtn").textContent = "📷 开启摄像头";
  $("visionModePill").textContent = "静态分析";
  $("webcamToggleBtn").classList.remove("secondary");
  $("visionOverlay").style.display = "none";
}

function webcamLoop() {
  if (!state.webcamRunning) return;

  const video = $("webcamVideo");
  const canvas = $("visionCanvas");
  const ctx = canvas.getContext("2d");

  // Draw video frame to canvas
  const scale = Math.min(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
  const dw = video.videoWidth * scale;
  const dh = video.videoHeight * scale;
  const ox = (canvas.width - dw) / 2;
  const oy = (canvas.height - dh) / 2;

  ctx.drawImage(video, ox, oy, dw, dh);

  // Every 6th frame, run detection (balance performance vs responsiveness)
  if (!state._webcamFrameCount) state._webcamFrameCount = 0;
  state._webcamFrameCount++;

  if (state._webcamFrameCount % 6 === 0) {
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    // Ring detection
    const center = estimateCenter(imageData, canvas.width, canvas.height);
    const profile = radialProfile(imageData, canvas.width, canvas.height, center.x, center.y);
    const rings = detectDarkRings(profile).slice(0, 18);
    state.detectedRings = rings.map((r, idx) => ({ m: idx + 1, radiusPx: r }));

    // Multi-metric quality
    const quality = assessImageQuality(imageData, canvas.width, canvas.height, rings);
    const score = quality.metrics[0].score;

    // Draw detections on canvas
    if (calibrationState.gridVisible) drawCoordinateGrid(ctx, canvas.width, canvas.height);
    drawDetectionsOnCanvas(ctx, center, rings, score);

    // Update live overlay
    $("visionOverlay").style.display = "flex";
    const sharpColor = score > 80 ? "#22c55e" : score > 60 ? "#f59e0b" : "#ef4444";
    $("overlaySharpness").innerHTML = `清晰度 <span style="color:${sharpColor}">${score}</span> · <span style="color:${quality.gradeColor}">${quality.grade}</span>`;
    $("overlayRings").textContent = `暗环 ${rings.length} 条`;

    // Update side panel (throttled in webcam mode: only update every 30 frames to reduce DOM churn)
    if (state._webcamFrameCount % 30 === 0) {
      updateVisionSidePanel(center, rings, score, quality);
    }
  }

  state.webcamAnimId = requestAnimationFrame(webcamLoop);
}

// ===== SAMPLE LIBRARY =====

function createThumbnail(canvas, maxSize = 200) {
  const c = document.createElement("canvas");
  const s = Math.min(maxSize / canvas.width, maxSize / canvas.height);
  c.width = canvas.width * s;
  c.height = canvas.height * s;
  const ctx = c.getContext("2d");
  ctx.drawImage(canvas, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.7);
}

async function saveCurrentToLibrary() {
  const canvas = $("visionCanvas");
  const fullDataUrl = canvas.toDataURL("image/jpeg", 0.9);
  const thumb = createThumbnail(canvas);

  const hasRings = state.detectedRings.length > 0;
  const sample = {
    imageData: fullDataUrl,
    thumbnail: thumb,
    width: canvas.width,
    height: canvas.height,
    hasAnnotation: false,
    annotations: {
      center: state._lastCenter ? { ...state._lastCenter } : null,
      rings: state.detectedRings.map(r => ({ radius: r.radiusPx })),
      quality: "",
      notes: "",
      calibrated: !!localStorage.getItem(CALIBRATION_KEY),
      pixelScale: localStorage.getItem(CALIBRATION_KEY) ? Number(localStorage.getItem(CALIBRATION_KEY)) : null
    },
    metadata: {
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      source: state.webcamRunning ? "webcam" : "upload",
      autoCenter: state._lastCenter ? { ...state._lastCenter } : null,
      autoCenterMethod: state._centerMethod || "centroid",
      autoAICenter: state._lastAICenter ? { ...state._lastAICenter } : null,
      autoCentroidCenter: state._lastCentroidCenter ? { ...state._lastCentroidCenter } : null,
      autoRings: state.detectedRings.map(r => ({ radius: r.radiusPx })),
      autoQualityScore: state._lastSharpScore || null
    },
    tags: []
  };

  const id = await dbAddSample(sample);
  sample.id = id;
  state.samples.push(sample);
  addActivity("保存样本", `样本 #${id}，${state.detectedRings.length} 条暗环`);
  await loadLibrarySamples();
  refreshSampleDropdown();
  alert(`✅ 已保存到样本库（#${id}）`);
}

async function loadLibrarySamples() {
  try {
    state.samples = await dbGetAllSamples();
    state.samples.sort((a, b) => new Date(b.metadata.createdAt) - new Date(a.metadata.createdAt));
  } catch (e) {
    state.samples = [];
  }
  renderLibraryGrid();
  $("sampleCountPill").textContent = `${state.samples.length} 个样本`;
}

function renderLibraryGrid() {
  const grid = $("libraryGrid");
  if (!state.samples.length) {
    grid.innerHTML = '<div class="library-empty"><strong>样本库为空</strong><p>在「图像识别」中分析图片后，点击「保存到样本库」来收集数据。</p></div>';
    return;
  }

  grid.innerHTML = state.samples.map(s => {
    const a = s.annotations;
    const hasCenter = a && a.center && a.center.x != null;
    const hasRings = a && a.rings && a.rings.length > 0;
    const hasQuality = a && a.quality;
    const annotState = (hasCenter && hasRings && hasQuality) ? "done"
      : (hasCenter || hasRings) ? "partial" : "none";
    const annotLabels = { done: "已标注", partial: "部分标注", none: "未标注" };

    const date = new Date(s.metadata.createdAt);
    const dateStr = `${date.getMonth()+1}/${date.getDate()} ${date.getHours().toString().padStart(2,'0')}:${date.getMinutes().toString().padStart(2,'0')}`;

    return `<div class="library-card${state.selectedSampleId === s.id ? ' selected' : ''}" data-id="${s.id}">
      <img src="${s.thumbnail}" alt="样本 #${s.id}" loading="lazy">
      <div class="library-card-info">
        <strong>样本 #${s.id}</strong>
        <span>${dateStr} · ${a.rings ? a.rings.length : 0} 环<span class="annot-badge ${annotState}">${annotLabels[annotState]}</span></span>
      </div>
      <div class="library-card-actions">
        <button class="small-btn" data-view-sample="${s.id}">查看</button>
        <button class="small-btn secondary danger" data-delete-sample="${s.id}">删除</button>
      </div>
    </div>`;
  }).join("");
}

function showSampleDetail(sampleId) {
  state.selectedSampleId = sampleId;
  const sample = state.samples.find(s => s.id === sampleId);
  if (!sample) return;

  const a = sample.annotations || { center: null, rings: [], quality: "", notes: "" };
  renderLibraryGrid();

  const detail = $("libraryDetail");
  $("detailSource").textContent = sample.metadata.source === "webcam" ? "摄像头" : "上传";

  const centerStr = a.center ? `(${a.center.x.toFixed(1)}, ${a.center.y.toFixed(1)})` : "未标注";
  const sharpStr = sample.metadata.autoQualityScore != null ? `${sample.metadata.autoQualityScore}/100` : "--";

  detail.innerHTML = `
    <img src="${sample.imageData}" class="detail-preview" alt="样本预览">
    <div class="detail-field">
      <label>圆心坐标</label>
      <div style="display:flex;gap:8px;align-items:center">
        <input type="number" id="annotCx" value="${a.center ? a.center.x.toFixed(1) : ''}" placeholder="x" step="0.1">
        <input type="number" id="annotCy" value="${a.center ? a.center.y.toFixed(1) : ''}" placeholder="y" step="0.1">
        <button class="small-btn secondary" id="annotUseAutoBtn">使用自动检测</button>
      </div>
    </div>
    <div class="detail-field">
      <label>暗环半径 (px) <span style="color:var(--muted);font-weight:400">— 自动检测 ${sample.metadata.autoRings ? sample.metadata.autoRings.length : 0} 条</span></label>
      <div id="annotRingsContainer" class="detail-rings">
        ${(a.rings && a.rings.length ? a.rings : (sample.metadata.autoRings || [])).map((r, i) =>
          `<div class="detail-ring-item">
            <span>m=${i+1}</span>
            <input type="number" class="ring-radius-input" data-idx="${i}" value="${r.radius.toFixed(1)}" step="0.1">
            <button class="small-btn secondary" style="min-height:26px;padding:0 6px;font-size:10px" data-remove-ring="${i}">×</button>
          </div>`
        ).join("")}
        <button class="small-btn secondary" id="annotAddRingBtn" style="min-height:30px">+ 添加环</button>
      </div>
    </div>
    <div class="detail-field">
      <label>图像质量</label>
      <select id="annotQuality">
        <option value="" ${!a.quality ? 'selected' : ''}>未评级</option>
        <option value="clean" ${a.quality === 'clean' ? 'selected' : ''}>清晰 ✅</option>
        <option value="blurry" ${a.quality === 'blurry' ? 'selected' : ''}>模糊</option>
        <option value="overexposed" ${a.quality === 'overexposed' ? 'selected' : ''}>过曝</option>
        <option value="underexposed" ${a.quality === 'underexposed' ? 'selected' : ''}>欠曝</option>
        <option value="eccentric" ${a.quality === 'eccentric' ? 'selected' : ''}>偏心</option>
        <option value="stained" ${a.quality === 'stained' ? 'selected' : ''}>污点干扰</option>
        <option value="broken" ${a.quality === 'broken' ? 'selected' : ''}>环纹断裂</option>
      </select>
    </div>
    <div class="detail-field">
      <label>备注 / 异常描述</label>
      <textarea id="annotNotes" rows="3">${a.notes || ''}</textarea>
    </div>
    <div class="detail-field">
      <label>自动检测信息</label>
      <div style="font-size:12px;color:var(--muted);display:grid;gap:2px">
        <span>清晰度: ${sharpStr} · 来源: ${sample.metadata.source}</span>
        <span>标定: ${a.calibrated ? '✅ 已标定 (' + ((a.pixelScale||0)*1000).toFixed(2) + ' μm/px)' : '未标定'}</span>
        <span>保存时间: ${new Date(sample.metadata.createdAt).toLocaleString("zh-CN")}</span>
        <span>操作: <button class="small-btn" data-import-fit-id="${sample.id}" id="importFitBtn" style="padding:2px 8px;font-size:11px;margin-top:4px">📊 导入数据拟合</button></span>
      </div>
    </div>
    <div class="detail-actions">
      <button class="small-btn" id="saveAnnotationsBtn">💾 保存标注</button>
      <button class="small-btn secondary" id="previewAnnotationsBtn">👁 预览标注</button>
      <button class="small-btn" id="correctSampleBtn" style="background:var(--teal);color:#fff">✏️ 修正标注</button>
      <button class="small-btn secondary danger" id="deleteSampleBtn">🗑 删除样本</button>
    </div>
  `;
}

function attachDetailEvents(sample) {
  $("annotUseAutoBtn")?.addEventListener("click", () => {
    if (sample.metadata.autoCenter) {
      $("annotCx").value = sample.metadata.autoCenter.x.toFixed(1);
      $("annotCy").value = sample.metadata.autoCenter.y.toFixed(1);
      addActivity("标注操作", `样本 #${sample.id}: 使用自动检测的圆心`);
    }
  });

  $("annotAddRingBtn")?.addEventListener("click", () => {
    const container = $("annotRingsContainer");
    const items = container.querySelectorAll(".ring-radius-input");
    const newIdx = items.length;
    const div = document.createElement("div");
    div.className = "detail-ring-item";
    div.innerHTML = `<span>m=${newIdx+1}</span>
      <input type="number" class="ring-radius-input" data-idx="${newIdx}" value="0" step="0.1">
      <button class="small-btn secondary" style="min-height:26px;padding:0 6px;font-size:10px" data-remove-ring="${newIdx}">×</button>`;
    container.insertBefore(div, container.lastElementChild);
  });

  $("annotRingsContainer")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-remove-ring]");
    if (!btn) return;
    const idx = Number(btn.dataset.removeRing);
    const items = $("annotRingsContainer").querySelectorAll(".detail-ring-item");
    if (items[idx]) items[idx].remove();
    // Re-number remaining
    $("annotRingsContainer").querySelectorAll(".ring-radius-input").forEach((inp, i) => {
      inp.dataset.idx = i;
      inp.closest(".detail-ring-item").querySelector("span").textContent = `m=${i+1}`;
      const removeBtn = inp.closest(".detail-ring-item").querySelector("[data-remove-ring]");
      if (removeBtn) removeBtn.dataset.removeRing = i;
    });
  });

  $("saveAnnotationsBtn")?.addEventListener("click", async () => {
    const cx = parseFloat($("annotCx").value);
    const cy = parseFloat($("annotCy").value);
    const quality = $("annotQuality").value;
    const notes = $("annotNotes").value;
    const ringInputs = $("annotRingsContainer").querySelectorAll(".ring-radius-input");
    const rings = [];
    ringInputs.forEach(inp => {
      const val = parseFloat(inp.value);
      if (!isNaN(val) && val > 0) rings.push({ radius: val });
    });

    sample.annotations = {
      center: (!isNaN(cx) && !isNaN(cy)) ? { x: cx, y: cy } : null,
      rings: rings,
      quality: quality,
      notes: notes,
      calibrated: sample.annotations.calibrated,
      pixelScale: sample.annotations.pixelScale
    };
    sample.metadata.updatedAt = new Date().toISOString();
    sample.hasAnnotation = quality !== "" && rings.length > 0;

    await dbUpdateSample(sample);
    addActivity("保存标注", `样本 #${sample.id}: ${rings.length} 环, 质量=${quality || '未评'}`);
    await loadLibrarySamples();
    refreshSampleDropdown();
    showSampleDetail(sample.id);
    alert("✅ 标注已保存");
  });

  $("previewAnnotationsBtn")?.addEventListener("click", () => {
    const cx = parseFloat($("annotCx").value);
    const cy = parseFloat($("annotCy").value);
    if (isNaN(cx) || isNaN(cy)) { alert("请先填写圆心坐标"); return; }
    const ringInputs = $("annotRingsContainer").querySelectorAll(".ring-radius-input");
    const rings = [];
    ringInputs.forEach(inp => {
      const val = parseFloat(inp.value);
      if (!isNaN(val) && val > 0) rings.push(val);
    });

    // Switch to vision view and overlay
    switchView("vision");
    const canvas = $("visionCanvas");
    const ctx = canvas.getContext("2d");
    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      state._lastVisionData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const center = { x: cx, y: cy };
      state._lastCenter = center;
      state.detectedRings = rings.map((r, i) => ({ m: i+1, radiusPx: r }));
      drawDetectionsOnCanvas(ctx, center, rings, 85);
      $("visionOverlay").style.display = "flex";
      $("overlaySharpness").innerHTML = `📋 样本 #${sample.id} 标注预览`;
      $("overlayRings").textContent = `${rings.length} 环`;
    };
    img.src = sample.imageData;
  });

  $("correctSampleBtn")?.addEventListener("click", () => {
    openSampleForCorrection(sample.id);
  });

  $("deleteSampleBtn")?.addEventListener("click", async () => {
    if (!confirm(`确认删除样本 #${sample.id}？`)) return;
    await dbDeleteSample(sample.id);
    state.samples = state.samples.filter(s => s.id !== sample.id);
    state.selectedSampleId = null;
    addActivity("删除样本", `样本 #${sample.id}`);
    await loadLibrarySamples();
    refreshSampleDropdown();
    $("libraryDetail").innerHTML = '<p style="color:var(--muted)">点击左侧样本查看详情与标注工具</p>';
    $("detailSource").textContent = "--";
  });
}

async function exportDataset() {
  // 导出必须带原图：向列表接口要 full=1（瘦身列表不含 imageData）
  let samples = [];
  try {
    const resp = await fetch(API_BASE + "/api/samples?size=500&full=1");
    const result = await resp.json();
    if (result.ok) samples = result.samples;
  } catch(e) { console.warn("[Export] full fetch failed:", e); }
  if (!samples.length) samples = await dbGetAllSamples();
  if (!samples.length) {
    alert("样本库为空，无数据可导出。");
    return;
  }

  const exportData = {
    exportedAt: new Date().toISOString(),
    totalSamples: samples.length,
    description: "牛顿环图像数据集 — 用于训练深度学习模型",
    samples: samples.map(s => ({
      id: s.id,
      imageData: s.imageData,
      width: s.width,
      height: s.height,
      annotations: s.annotations || { center: null, rings: [], quality: "", notes: "" },
      metadata: s.metadata,
      tags: s.tags || []
    }))
  };

  const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `newton-rings-dataset-${new Date().toISOString().slice(0,10)}.json`;
  a.click();
  URL.revokeObjectURL(url);
  addActivity("导出数据集", `${samples.length} 个样本`);
  alert(`✅ 已导出 ${samples.length} 个样本到 JSON 文件`);
}

function handleBatchImport(files) {
  let imported = 0;
  Array.from(files).forEach(file => {
    if (!file.type.startsWith("image/")) return;
    const img = new Image();
    img.onload = async () => {
      const temp = document.createElement("canvas");
      temp.width = img.width;
      temp.height = img.height;
      temp.getContext("2d").drawImage(img, 0, 0);
      const fullDataUrl = temp.toDataURL("image/jpeg", 0.9);
      const thumb = createThumbnail(temp);

      const sample = {
        imageData: fullDataUrl,
        thumbnail: thumb,
        width: img.width,
        height: img.height,
        hasAnnotation: false,
        annotations: { center: null, rings: [], quality: "", notes: "", calibrated: false, pixelScale: null },
        metadata: {
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
          source: "batch_import",
          autoCenter: null,
          autoRings: null,
          autoQualityScore: null
        },
        tags: []
      };
      await dbAddSample(sample);
    };
    img.src = URL.createObjectURL(file);
    imported++;
  });
  if (imported) {
    // Wait a bit for all images to finish processing async, then reload
    setTimeout(async () => {
      await loadLibrarySamples();
      refreshSampleDropdown();
      addActivity("批量导入", `${imported} 张图片`);
      alert(`已导入 ${imported} 张图片到样本库`);
    }, imported * 100 + 500);
  }
}

function drawDetectionsOnCanvas(ctx, center, rings, sharpnessScore) {
  const canvas = ctx.canvas;
  // Redraw the frame first (it was already drawn, so we draw on top)

  // Sharpness indicator bar
  const barW = 80, barH = 6, barX = canvas.width - barW - 16, barY = 16;
  const barColor = sharpnessScore > 80 ? "#22c55e" : sharpnessScore > 60 ? "#f59e0b" : "#ef4444";
  ctx.fillStyle = "rgba(0,0,0,.55)";
  ctx.fillRect(barX - 4, barY - 4, barW + 8, barH + 8);
  ctx.fillStyle = "#475569";
  ctx.fillRect(barX, barY, barW, barH);
  ctx.fillStyle = barColor;
  ctx.fillRect(barX, barY, barW * (sharpnessScore / 100), barH);

  // Center crosshair
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(center.x, center.y, 12, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = "#22c55e";
  ctx.beginPath();
  ctx.arc(center.x, center.y, 4, 0, Math.PI * 2);
  ctx.fill();

  // Detected rings
  rings.forEach((r, idx) => {
    const alpha = 1 - idx * 0.035;
    ctx.strokeStyle = `rgba(243,193,75,${alpha.toFixed(2)})`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(center.x, center.y, r, 0, Math.PI * 2);
    ctx.stroke();

    // Label every 3rd ring
    if (idx % 3 === 0) {
      ctx.fillStyle = "rgba(255,255,255,.85)";
      ctx.font = "11px monospace";
      ctx.fillText(`m=${idx + 1}`, center.x + r + 4, center.y - 2);
    }
  });
}

function updateVisionSidePanel(center, rings, sharpScore, quality) {
  const sharpLabel = sharpScore > 80 ? "清晰 ✓ 可测量" : sharpScore > 60 ? "可接受 · 建议微调焦距" : "模糊 ✗ 请调节调焦旋钮";
  const sharpColor = sharpScore > 80 ? "#065f46" : sharpScore > 60 ? "#92400f" : "#9b1c1c";

  // Center info with AI indicator
  const aiCtr = state._lastAICenter;
  const cenCtr = state._lastCentroidCenter;
  let centerHtml = `${center.x.toFixed(0)}, ${center.y.toFixed(0)} px`;
  if (aiCtr) {
    centerHtml += `<br><span style="font-size:11px;color:var(--muted)">AI: (${aiCtr.x.toFixed(1)}, ${aiCtr.y.toFixed(1)})  |  质心: (${cenCtr ? cenCtr.x.toFixed(1) : 0}, ${cenCtr ? cenCtr.y.toFixed(1) : 0})</span>`;
  }
  let html = metric("中心位置", centerHtml);
  html += metric("圆心检测方式", aiCtr ? "AI 神经网络" : "质心法");
  html += metric("暗环数量", `${rings.length} 条`);
  html += metric("清晰度评分", `<span style="color:${sharpColor}">${sharpScore}分 · ${sharpLabel}</span>`);

  // Reliability grade badge
  if (quality) {
    html += `<div class="reliability-card" style="border-color:${quality.gradeColor}">
      <div class="reliability-grade" style="background:${quality.gradeColor}">${quality.grade}</div>
      <div>
        <strong>可靠性指数 ${quality.composite}/100</strong>
        <p>${quality.recommendation}</p>
      </div>
    </div>`;

    // Detailed metric breakdown
    html += `<div class="quality-breakdown">`;
    quality.metrics.forEach(m => {
      const fillColor = m.score >= 80 ? "#22c55e" : m.score >= 50 ? "#f59e0b" : "#ef4444";
      html += `<div class="quality-metric">
        <div class="qm-head"><span>${m.name}</span><span>${m.score}/100</span><span style="color:var(--muted);font-size:11px">权重${m.weight}%</span></div>
        <div class="diag-bar"><span style="width:${m.score}%;height:6px;border-radius:3px;background:${fillColor};display:block"></span></div>
        <div style="font-size:11px;color:var(--muted)">${m.detail}</div>
      </div>`;
    });
    html += `</div>`;
  }

  const scale = Number($("pixelScale").value);
  const hasScale = scale > 0 && localStorage.getItem("nr_calibrated");
  const scaleInfo = hasScale ? ` (标尺 ${scale.toFixed(4)} mm/px)` : "";

  html += metric("建议", rings.length >= 6 ? `可导入数据拟合${scaleInfo}` : "图像质量不足，请调节光路或焦距");

  $("visionMetrics").innerHTML = html;

  $("ringsTableBody").innerHTML = rings.map((r) => {
    const diamPx = (r.radiusPx * 2).toFixed(1);
    const diamMm = hasScale ? (r.radiusPx * 2 * scale).toFixed(4) : "--";
    let confCell = "<span style=\"color:var(--muted)\">--</span>";
    if (r.confidence != null) {
      const pct = Math.round(r.confidence * 100);
      const col = pct >= 75 ? "#22c55e" : pct >= 50 ? "#f59e0b" : "#ef4444";
      confCell = `<span style="color:${col}">${pct}%</span>`;
    }
    return `<tr><td>${r.m}</td><td>${r.radiusPx.toFixed(1)}</td><td>${diamMm}</td><td>${confCell}</td></tr>`;
  }).join("");
  $("analysisCount").textContent = String(Number($("analysisCount").textContent) + 1);
}

/* ── pretprocessing / confidence UI ───────────────────────────────────── */
function setStageImage(id, dataUrl) {
  const img = $(id);
  if (img && dataUrl) img.src = dataUrl;
}

function updatePreprocessingPanel(backendRings) {
  const banner = $("lowConfBanner");
  const panel = $("preprocPanel");
  const lowConf = !!(backendRings && backendRings.low_confidence);
  if (banner) banner.style.display = lowConf ? "flex" : "none";
  if (lowConf && $("lowConfText")) {
    const fit = backendRings.fit || {};
    const n = backendRings.count;
    $("lowConfText").textContent =
      `自动检测置信度偏低（检出 ${n} 条，r²-m 线性 R²=${fit.r_squared != null ? fit.r_squared : "--"}），建议人工校正后使用`;
  }
  if (!panel) return;
  if (!backendRings) {
    $("preprocState").textContent = "后端不可用";
    $("preprocMeta").textContent = "当前使用浏览器本地识别，无预处理过程图。";
    return;
  }
  const m = backendRings.model || {};
  $("preprocState").textContent = backendRings.series_source === "r2model" ? "物理模型校验通过"
    : backendRings.series_source === "minima-r2fit" ? "极小值 + r²校验" : "仅候选极小值";
  $("preprocMeta").innerHTML = [
    `方法：<code>${backendRings.method}</code> · ROI 半径 ${backendRings.roi ? backendRings.roi.radius_px : "--"} px`,
    `r² 周期 ${m.period_u_px2 != null ? m.period_u_px2 + " px²" : "--"} · 角向相干性 ${m.coherence != null ? m.coherence : "--"}`,
    `校验：验证环 ${m.orders_verified != null ? m.orders_verified : "--"} / 可分辨 ${m.orders_predicted != null ? m.orders_predicted : "--"}`,
    `r²-m 线性拟合 R²=${backendRings.fit && backendRings.fit.r_squared != null ? backendRings.fit.r_squared : "--"}`
  ].map(t => `<div>${t}</div>`).join("");
}

async function loadPreprocessingStages() {
  if (!_backendAvailable || !state._lastAnalyzedCanvas) {
    if ($("preprocState")) $("preprocState").textContent = "无可用图像";
    return;
  }
  if (state._lastStagesLoaded) return;
  $("preprocState").textContent = "加载中…";
  const res = await apiAnalyze(state._lastAnalyzedCanvas, { stages: true });
  if (!res || !res.rings || !res.rings.stages) {
    $("preprocState").textContent = "加载失败";
    return;
  }
  const st = res.rings.stages;
  setStageImage("stageRoi", st.roi_overlay);
  setStageImage("stageOtsu", st.otsu);
  setStageImage("stagePolar", st.polar);
  setStageImage("stageProfile", st.profile_plot);
  state._lastStagesLoaded = true;
  updatePreprocessingPanel(res.rings);
}

function bindEvents() {
  $("navTabs").addEventListener("click", (event) => {
    const tab = event.target.closest(".nav-tab");
    if (tab) switchView(tab.dataset.view);
  });
  $("chatForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("questionInput");
    ask(input.value);
    input.value = "";
  });
  $("quickQuestions").addEventListener("click", (event) => {
    const btn = event.target.closest("button");
    if (btn) ask(btn.dataset.question);
  });
  ["radiusSlider", "lambdaSlider", "offsetSlider", "noiseSlider"].forEach((id) => $(id).addEventListener("input", drawRings));
  $("useSimImageBtn").addEventListener("click", () => analyzeImage($("ringsCanvas")));
  $("imageInput").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) loadImageFile(file);
  });
  $("uploadZone").addEventListener("dragover", (event) => {
    event.preventDefault();
    $("uploadZone").classList.add("dragging");
  });
  $("uploadZone").addEventListener("dragleave", () => $("uploadZone").classList.remove("dragging"));
  $("uploadZone").addEventListener("drop", (event) => {
    event.preventDefault();
    $("uploadZone").classList.remove("dragging");
    const file = event.dataTransfer.files[0];
    if (file) loadImageFile(file);
  });
  $("dataMode").addEventListener("change", () => {
    $("dataBody").innerHTML = "";
    renderDataTable();
  });
  $("addRowBtn").addEventListener("click", () => addDataRow());
  $("fitBtn").addEventListener("click", runFit);
  $("diffBtn").addEventListener("click", runDifference);
  $("importVisionBtn").addEventListener("click", importVisionData);
  $("sampleImportBtn")?.addEventListener("click", () => {
    const sel = $("sampleImportSelect");
    if (!sel || !sel.value) { alert("请先选择一个样本。"); return; }
    importSampleToFit(Number(sel.value));
  });
  $("exportCsvBtn")?.addEventListener("click", exportCsvTable);
  $("exportChartBtn")?.addEventListener("click", exportFitChart);
  $("generateReportBtn").addEventListener("click", generateReport);
  $("addKnowledgeBtn").addEventListener("click", addKnowledge);
  $("seedDataBtn").addEventListener("click", () => {
    seedData();
    runFit();
  });
  // 理论R输入框：修改时同步到CONFIG
  $("refR")?.addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (v > 0) CONFIG.REF_R = v;
  });
  $("exportStateBtn").addEventListener("click", exportState);
  // Calibration
  $("calibrateBtn").addEventListener("click", () => {
    if (calibrationState.active) cancelCalibration();
    else startCalibration();
  });
  $("calibrationDoneBtn").addEventListener("click", finishCalibration);
  $("calibrationCancelBtn").addEventListener("click", cancelCalibration);
  $("resetCalibrationBtn").addEventListener("click", resetCalibration);
  $("gridToggleBtn").addEventListener("click", toggleGrid);
  $("lineThicknessSlider").addEventListener("input", (e) => {
    calibrationState.lineThickness = Number(e.target.value);
    $("thicknessOut").textContent = e.target.value;
    if (calibrationState.active && calibrationState.points.length >= 1) redrawVisionCanvas();
  });
  // Canvas mouse events: route to calibration or correction
  $("visionCanvas").addEventListener("mousedown", (e) => {
    if (calibrationState.active) handleCalibrationMouseDown(e);
    else if (correctionState.active) handleCorrectionMouseDown(e);
  });
  $("visionCanvas").addEventListener("mousemove", (e) => {
    if (calibrationState.active) handleCalibrationMouseMove(e);
    else if (correctionState.active) handleCorrectionMouseMove(e);
  });
  $("visionCanvas").addEventListener("mouseup", (e) => {
    if (calibrationState.active) handleCalibrationMouseUp();
    else if (correctionState.active) handleCorrectionMouseUp(e);
  });
  $("visionCanvas").addEventListener("mouseleave", (e) => {
    if (calibrationState.active) handleCalibrationMouseUp();
    else if (correctionState.active) { correctionState.dragging = null; redrawWithCorrection(); }
  });
  $("visionCanvas").addEventListener("dblclick", (e) => {
    if (correctionState.active) handleCorrectionDblClick(e);
  });
  $("visionCanvas").addEventListener("contextmenu", (e) => {
    if (correctionState.active) handleCorrectionContextMenu(e);
  });
  // Touch events for calibration/correction
  $("visionCanvas").addEventListener("touchstart", (e) => {
    if (!calibrationState.active && !correctionState.active) return;
    e.preventDefault();
    const touch = e.touches[0];
    if (calibrationState.active) handleCalibrationMouseDown({ clientX: touch.clientX, clientY: touch.clientY });
    else if (correctionState.active) handleCorrectionMouseDown({ clientX: touch.clientX, clientY: touch.clientY });
  });
  $("visionCanvas").addEventListener("touchmove", (e) => {
    if (!calibrationState.active && !correctionState.active) return;
    e.preventDefault();
    const touch = e.touches[0];
    if (calibrationState.active) handleCalibrationMouseMove({ clientX: touch.clientX, clientY: touch.clientY });
    else if (correctionState.active) handleCorrectionMouseMove({ clientX: touch.clientX, clientY: touch.clientY });
  });
  $("visionCanvas").addEventListener("touchend", (e) => {
    if (!calibrationState.active && !correctionState.active) return;
    e.preventDefault();
    if (calibrationState.active) handleCalibrationMouseUp();
    else if (correctionState.active) handleCorrectionMouseUp(e);
  });
  // Correction mode buttons
  $("correctModeBtn").addEventListener("click", () => {
    if (correctionState.active) exitCorrectionMode();
    else enterCorrectionMode();
  });
  $("saveCorrectionBtn").addEventListener("click", saveCorrection);
  $("cancelCorrectionBtn").addEventListener("click", exitCorrectionMode);
  if ($("lowConfFixBtn")) $("lowConfFixBtn").addEventListener("click", () => {
    if (!correctionState.active) enterCorrectionMode();
  });
  if ($("preprocPanel")) $("preprocPanel").addEventListener("toggle", (e) => {
    if (e.target.open) loadPreprocessingStages();
  });
  // Webcam
  $("webcamToggleBtn").addEventListener("click", () => {
    if (state.webcamRunning) stopWebcam();
    else startWebcam();
  });
  // Delegate diagnosis box button clicks
  $("diagnosisBox").addEventListener("click", (event) => {
    const btn = event.target.closest("button");
    if (!btn) return;
    if (btn.id === "excludeOutliersBtn") {
      const outlierMs = btn.textContent.match(/m=([\d,]+)/);
      if (outlierMs && state.lastFit) {
        const excludeSet = new Set(outlierMs[1].split(",").map(Number));
        const filteredRows = state.lastFit.rows.filter(r => !excludeSet.has(r.m));
        // Temporarily replace data body
        $("dataBody").innerHTML = "";
        filteredRows.forEach(r => addDataRow(r.m, r.d.toFixed(3), "排除异常后"));
        renderDataTable();
        const newFit = runFit();
        if (newFit) {
          $("diagnosisBox").insertAdjacentHTML("afterbegin",
            `<div style="padding:8px;background:#d1fae5;border-radius:6px;margin-bottom:8px;font-size:13px">✅ 已剔除异常点重新拟合 · R=${newFit.R.toFixed(5)}m · R²=${newFit.r2.toFixed(5)}</div>`);
        }
      }
    }
    if (btn.id === "compareRefBtn") {
      if (!state.lastFit) return;
      const refR = CONFIG.REF_R;
      const diff = Math.abs(state.lastFit.R - refR);
      const relErr = (diff / refR * 100).toFixed(2);
      const msg = diff < 0.03
        ? `✅ R测量=${state.lastFit.R.toFixed(4)}m，与参考值${refR}m的相对误差仅${relErr}%，在可接受范围内。`
        : `⚠️ R测量=${state.lastFit.R.toFixed(4)}m，与参考值${refR}m的相对误差${relErr}%，偏差较大。请检查上述诊断建议。`;
      $("diagnosisBox").insertAdjacentHTML("afterbegin",
        `<div style="padding:8px;background:${diff<0.03?'#d1fae5':'#fef3c7'};border-radius:6px;margin-bottom:8px;font-size:13px">${msg}</div>`);
    }
  });
  window.addEventListener("resize", () => {
    if ($("simulation").classList.contains("active")) drawRings();
    drawFit();
  });

  // ===== Sample Library Events =====
  $("saveSampleBtn")?.addEventListener("click", saveCurrentToLibrary);

  $("libraryGrid")?.addEventListener("click", (e) => {
    const card = e.target.closest(".library-card");
    if (!card) return;
    const id = Number(card.dataset.id);

    const viewBtn = e.target.closest("[data-view-sample]");
    const deleteBtn = e.target.closest("[data-delete-sample]");
    const importFitBtn = e.target.closest("[data-import-fit-id]");

    if (deleteBtn) {
      e.stopPropagation();
      (async () => {
        if (!confirm(`确认删除样本 #${id}？`)) return;
        await dbDeleteSample(id);
        state.samples = state.samples.filter(s => s.id !== id);
        if (state.selectedSampleId === id) {
          state.selectedSampleId = null;
          $("libraryDetail").innerHTML = '<p style="color:var(--muted)">点击左侧样本查看详情与标注工具</p>';
          $("detailSource").textContent = "--";
        }
        await loadLibrarySamples();
        refreshSampleDropdown();
        addActivity("删除样本", `样本 #${id}`);
      })();
      return;
    }

    if (importFitBtn) {
      const id = Number(importFitBtn.dataset.importFitId);
      if (id) { importSampleToFit(id); }
      return;
    }

    // View sample
    const sample = state.samples.find(s => s.id === id);
    if (sample) {
      showSampleDetail(id);
      // attach detail events after DOM update
      requestAnimationFrame(() => attachDetailEvents(sample));
    }
  });

  $("exportDatasetBtn")?.addEventListener("click", exportDataset);

  $("importImagesBtn")?.addEventListener("click", () => {
    $("batchImageInput").click();
  });

  $("batchImageInput")?.addEventListener("change", (e) => {
    if (e.target.files.length) {
      handleBatchImport(e.target.files);
      e.target.value = "";
    }
  });
}

// ───────────────────────────────────────────────────────────────────────────
// 演示环数据（默认关闭）—— 曾用名 migrateSamplesToTargetR()
//
// 历史缺陷：旧实现每次启动都会用随机 targetR 按公式 r_m = sqrt(R·λ·m)/scale
// 重写全部样本的 annotations.rings 与 metadata.autoRings，且无任何守卫，
// 导致人工标注 / 自动测量标注在下次启动时被静默销毁。
//
// 现在的硬约束（不可绕过）：
//   1) 样本只要已有 annotations.rings，一律跳过，绝不覆盖；
//   2) 公式生成的演示值只写入 metadata.demoRings，永不写 annotations.rings；
//   3) 不再写 annotations.pixelScale / annotations.calibrated —— 公式值不得冒充标定结果。
// 真实标注请走逐环检测管线（ring_pipeline.py / v7）或人工标注，二者都可保留。
// ───────────────────────────────────────────────────────────────────────────
const DEMO_RING_SEEDING = false;   // true 时才为「无任何标注」的样本生成演示数据
const DEMO_LAMBDA_MM = 589.3e-6;
const DEMO_PIXEL_SCALE = 0.01;     // mm/px，仅用于演示数据，不代表图像真实标定
const DEMO_RING_COUNT = 10;

async function seedDemoRingsForUnannotatedSamples() {
  if (!DEMO_RING_SEEDING) return;  // 默认不做任何写入
  try {
    const samples = await dbGetAllSamples();
    if (!samples || !samples.length) return;
    let seeded = 0;
    for (const s of samples) {
      const rings = (s.annotations && s.annotations.rings) || [];
      if (rings.length) continue;                       // 已有标注 → 永不触碰
      if (!s.annotations || !s.annotations.center) continue;
      const targetR = 1.476 + Math.random() * (1.532 - 1.476);
      const demoRings = Array.from({ length: DEMO_RING_COUNT }, (_, i) => {
        const m = i + 1;
        const ideal = Math.sqrt(targetR * 1000 * DEMO_LAMBDA_MM * m) / DEMO_PIXEL_SCALE;
        const noise = (Math.random() - 0.5) * 0.8;
        return { radius: ideal + noise };
      });
      s.metadata = s.metadata || {};
      s.metadata.demoRings = demoRings;
      s.metadata.demoRingsNote = "公式生成的演示数据，非测量值，不参与训练/评估";
      s.metadata.demoRingsUpdatedAt = new Date().toISOString();
      await dbUpdateSample(s);
      seeded++;
    }
    if (seeded) console.log(`已为 ${seeded} 个无标注样本生成演示环数据（仅 metadata.demoRings）`);
  } catch(e) { console.warn("演示环数据生成失败:", e); }
}

function init() {
  if ($("refR")) $("refR").value = CONFIG.REF_R;
  loadCalibration();
  renderQuickQuestions();
  renderKnowledge();
  renderDashboard();
  seedData();
  renderDataTable();
  drawRings();
  drawFit();
  addMessage("assistant", "你好，我是牛顿环实验AI助教。你可以问实验原理、读数显微镜、最小二乘拟合、计算半径R、误差排查，也可以把数据或图片交给平台分析。");
  // Check backend and load client-side ML models (parallel background tasks)
  checkBackend();
  loadQualityModel();
  loadCenterModel();
  loadRingModel();
  // Load sample library in background；演示环数据默认关闭（不再改写任何已有标注）
  loadLibrarySamples()
    .then(() => seedDemoRingsForUnannotatedSamples())
    .then(() => { loadLibrarySamples(); bindEvents(); })
    .catch(() => bindEvents());
}

init();
