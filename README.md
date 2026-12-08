# Newton Ring AI 识别程序

基于 FastAPI 与轻量机器学习的牛顿环图像分析平台，支持圆心定位、条纹识别、质量分类与曲率半径计算。

## 功能特性

- **中心检测**：自动定位牛顿环圆心
- **条纹识别**：检测并计数明暗条纹
- **质量分类**：对图像/数据进行质量评估
- **曲率半径分析**：结合条纹信息计算曲率半径
- **Web 管理界面**：内置前端页面，上传图片即可分析
- **一键打包**：支持打包为独立可执行程序，无需 Python 环境即可运行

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
| POST | `/api/rings` | 条纹检测 |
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
├── preview/                # 牛顿环交互式可视化预习页面
│   └── index.html          # 预习页（单页应用，含知识图谱）
├── app.js                  # 前端逻辑
├── index.html              # 前端页面（AI 平台主页）
├── styles.css              # 样式
├── sw.js                   # Service Worker（PWA）
├── server.py               # FastAPI 后端入口
├── server_models.py        # 模型加载与推理逻辑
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

本项目为私有仓库，仅供学习与研究使用。
