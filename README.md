# 基于机器视觉与径向剖面分析的牛顿环干涉智能测量系统

> 赛制对应：命题类题目六「AI辅助牛顿环实验的测量」（原题名，仅作赛制映射与追溯用；
> 系统名称已按方法实质升级）。
>
> 🏆 **2026 年第十二届物理实验竞赛 · 全国二等奖（国二）作品**

基于 FastAPI 与经典机器视觉的牛顿环图像分析平台，支持圆心定位、径向剖面环纹识别、r²–m 物理一致性校验、质量分类与曲率半径计算。

## 功能特性

- **中心检测**：自动定位牛顿环圆心（质心初值 + 极坐标角向一致性精修）
- **环纹识别**：经典机器视觉管线（ROI → 平场校正 → CLAHE → OTSU → 极坐标剖面 → 自适应峰值 → r²–m 物理校验）
- **物理一致性校验**：牛顿环先验 r_m²∝m 最小二乘校验 + r² 域周期模型与匹配滤波复核
- **质量分类**：对图像/数据进行质量评估（轻量化 MLP）
- **曲率半径分析**：结合条纹信息计算曲率半径
- **可解释过程可视化**：前端「预处理过程」面板展示 ROI / OTSU / 极坐标 / 剖面四阶段过程图与逐环置信度
- **Web 管理界面**：内置前端页面，上传图片即可分析
- **一键打包**：支持打包为独立可执行程序，无需 Python 环境即可运行

## 环纹识别管线（v7）

`ring_pipeline.py` 提供与 MLP 无关的可解释环纹检测，由 `/api/analyze`、`/api/rings` 调用：

1. **灰度解码** 与圆心（质心 → 角向一致性精修）
2. **圆域 ROI 掩膜**：按首遍径向剖面估计环带外沿，收紧至“环带外沿 + 20px”，屏蔽视场外背景
3. **平场校正**：`medianBlur(31)` 估计照明背景，按“原图 − 背景 + 背景均值”校正
4. **CLAHE**：`clipLimit=2.0`、`tileGridSize=8×8`
5. **OTSU 二值化**：ROI 内 `THRESH_BINARY+THRESH_OTSU`；前景占比 >90% 或 <5%（阈值退化）时回退自适应高斯阈值（`blockSize=51, C=−10`）
6. **确定性极坐标展开**：径向 × 360 角向双线性采样（numpy 实现，避免 `cv2.warpPolar` 的跨调用不可复现）；角向均值按有效像素掩膜加权
7. **自适应峰值检测**：局部极小 + 显著度准则（≥max(6 灰阶, 3σ, 0.30×局部条纹幅值)），最小环间距 10px，三点抛物线亚像素定位
8. **r²–m 物理一致性校验**：对候选极小值做 `r_m² = a·m + b` 最小二乘，贪心剔除离群点（≤30%），最终 `R² < 0.995` 标记低置信
9. **r² 域周期模型 + 匹配滤波**：以跨角向扇区中位谱估计周期 Δ=λR/scale²，逐环验证灰度深度（≥4 灰阶且 ≥1.5σ）
10. **输出**：`rings[{radius_px, confidence}]`、低置信标记、四阶段过程图（base64 PNG）；响应只在 v6 字段基础上新增

**精度验证**（`training/eval_ring_pipeline.py` → `training/eval_report_v7.md`）：
在 60 张带精确真值的真实尺度合成图（R∈[0.5,2.5] m、λ=589.3 nm）上，环位检测 micro F1 = **0.895**
（clean 子集 0.873），匹配环半径 MAE = **0.16 px**，拟合 r² 周期相对误差中位数 0.12%；
同一数据集上 v6 MLP 环纹模型 F1 = 0.137。v6 环纹 MLP 保留为 `legacy`（`legacy_rings: true` 可取回）。

## 样本库

- **112 条**样本（`样本库/*.json`，服务端 `/api/samples` 读取）：24 张真实拍摄图 + 38 张保标签增广图
  （旋转/翻折/亮度/对比度/γ/轻度噪声与模糊，圆心随几何同步映射、环半径不变）+ 50 张真实尺度合成图（精确标签）
- 校验与统计：`python training/validate_samples.py` → `training/sample_library_stats.md`
- 重训数据集：`dataset_for_retrain.json`（由 `training/rebuild_dataset.py` 重建，107 条带标注样本）
- 说明：`upload` 样本的 `annotations.rings` 会被 `app.js` 的 `migrateSamplesToTargetR()` 在每次启动时按公式重写，
  不可作为测量真值；详情见 `training/FINDINGS_v7_labels.md`

## 技术栈

- Python ≥ 3.13（实测 3.13.13；依赖版本见 `requirements.txt` 与 `uv.lock`）
- FastAPI + Uvicorn
- OpenCV / Pillow / NumPy
- 前端：HTML + CSS + JavaScript（PWA 支持）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务

```bash
python server.py
```

默认端口：`18080`

### 3. 打开浏览器

访问：http://localhost:18080

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端页面 |
| GET | `/api/health` | 服务健康检查 |
| POST | `/api/analyze` | 完整分析（中心 + 条纹 + 质量） |
| POST | `/api/center` | 圆心检测 |
| POST | `/api/rings` | 环纹检测（v7 经典 CV 管线；`legacy_rings: true` 可同时返回 v6 MLP 结果） |
| POST | `/api/quality` | 质量分类 |
| GET | `/api/samples?page=&size=&full=` | 样本库列表（分页；默认瘦身不含原图，`full=1` 返回完整样本） |
| GET | `/api/samples/count` | 样本数量 |
| GET | `/api/samples/{id}` | 单个样本（含 base64 原图） |
| GET | `/api/samples/{id}/image` | 样本原图（二进制，可直接给 `<img>`） |
| POST | `/api/samples` | 新建样本 |
| PUT | `/api/samples/{id}` | 更新样本 |
| DELETE | `/api/samples/{id}` | 删除样本 |

## 打包为可执行程序

运行打包脚本：

```bash
build.bat
```

打包结果位于 `dist\NewtonRing\`，双击 `启动.bat` 即可运行。

## 项目结构

```
.
├── docs/                   # 文档与装置图（实验装置介绍、尺寸实测图）
├── preview/                # 牛顿环交互式可视化预习页面
│   └── index.html          # 预习页（单页应用，含知识图谱）
├── app.js                  # 前端逻辑
├── index.html              # 前端页面（AI 平台主页）
├── styles.css              # 样式
├── sw.js                   # Service Worker（PWA）
├── server.py               # FastAPI 后端入口
├── server_models.py        # 模型加载与推理逻辑
├── ring_pipeline.py        # v7 经典 CV 环纹管线
├── models/                 # ML 模型文件
│   ├── center_model.json
│   ├── quality_model.json
│   └── ring_model.json
├── training/               # 训练脚本
├── 样本库/                  # 样本数据
├── build.bat               # 打包脚本
├── newton_ring.spec        # PyInstaller 配置
├── requirements.txt
└── README.md
```

## 预习页面（独立预览）

`preview/index.html` 是一个独立的牛顿环交互式可视化与知识图谱预习工具，适合课前预习使用：

- **交互式光路模拟** — 基于 Canvas + D3.js 实时绘制牛顿环干涉条纹
- **参数可调** — 动态调整曲率半径、波长等参数
- **知识图谱** — 可视化展示牛顿环相关物理概念的关系网络
- **公式展示** — 使用 KaTeX 渲染物理公式
- **深色护眼主题** — 直接打开浏览器即可使用，无需额外依赖

## 许可证

**PolyForm Noncommercial License 1.0.0**（非商业授权）。

- 允许：个人学习、教学、学术研究、非商业复现；
- 禁止：任何商业用途（商品化、付费服务、企业内部生产使用）；
- 必须署名，且**不得将本项目整体或实质部分作为本人成果提交竞赛/课设/论文**。

完整条款见 [LICENSE](LICENSE)，补充说明与历史授权（早期版本曾为 MIT）见 [NOTICE.md](NOTICE.md)。
商业授权请开 Issue 并注明「授权」。
