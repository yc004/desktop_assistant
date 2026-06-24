# 🖥️ 智能极客桌面视觉管家 (Geek Desktop Vision Butler)

> **端到端视觉检测与资产盘点系统** — 拍一张桌面照片，AI 自动识别所有数码设备与摄影器材，生成结构化盘点报告。

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00e5ff.svg)](https://github.com/ultralytics/ultralytics)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![Three.js](https://img.shields.io/badge/Three.js-r128-black.svg)](https://threejs.org)

---

## 📑 目录

- [项目背景](#项目背景)
- [核心功能](#核心功能)
- [系统架构](#系统架构)
- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
- [API 接口文档](#api-接口文档)
- [训练自己的模型](#训练自己的模型)
- [配置说明](#配置说明)
- [技术栈](#技术栈)
- [数据集说明](#数据集说明)
- [进阶扩展](#进阶扩展)

---

## 项目背景

对于拥有大量数码外设和摄影器材的用户而言，杂乱的桌面常常导致微小配件（U 盘、SD 卡、转接头、镜头盖等）遗失或难以寻找。本项目开发了一套**端到端的视觉检测与盘点系统**，用户只需上传一张桌面照片，系统即可：

- 🎯 **自动识别**：检测 20 类数码设备与摄影器材
- 📍 **精确定位**：用高对比边界框标注每个物品位置
- 📊 **智能盘点**：生成结构化资产报告（品类、数量、归位状态）
- ⚠️ **收纳警告**：标记未归位设备，提示收纳

---

## 核心功能

| 模块 | 功能 | 说明 |
|------|------|------|
| 🖼️ **图像输入** | 本地上传 / 拖拽 / 摄像头抓拍 | 支持 JPG/PNG/BMP/WEBP，最大 20MB |
| 🧠 **目标检测** | YOLOv8 深度学习推理 | 20 类设备，置信度阈值可配 |
| 📊 **资产盘点** | 自动统计品类、数量、归位率 | 实时生成 JSON 报告 |
| 📍 **收纳判定** | 自定义收纳区坐标碰撞检测 | 自动标记"已归位"/"未归位" |
| 🎨 **可视化** | 霓虹科技风边界框渲染 | 双层描边 + 十字准星 + 半透明填充 |
| 🌐 **Web 界面** | 暗黑科技风 Dashboard | 3D 粒子背景 + 毛玻璃面板 + 光晕追踪 |

### 检测类别（20 类）

| ID | 类别 | 类型 | ID | 类别 | 类型 |
|----|------|------|----|------|------|
| 0 | U盘 | 数码外设 | 10 | 移动硬盘 | 数码配件 |
| 1 | SD卡 | 数码外设 | 11 | 充电头 | 数码配件 |
| 2 | TF卡 | 数码外设 | 12 | **相机机身** | 摄影器材 |
| 3 | Type-C转接头 | 数码外设 | 13 | **相机镜头** | 摄影器材 |
| 4 | USB转接头 | 数码外设 | 14 | **三脚架** | 摄影器材 |
| 5 | Type-C数据线 | 数码外设 | 15 | **闪光灯** | 摄影器材 |
| 6 | Lightning数据线 | 数码外设 | 16 | **滤镜** | 摄影器材 |
| 7 | 读卡器 | 数码外设 | 17 | **相机电池** | 摄影器材 |
| 8 | 无线耳机 | 数码配件 | 18 | **镜头盖** | 摄影器材 |
| 9 | 智能手表 | 数码配件 | 19 | **相机包** | 摄影器材 |

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                      前端展示层 (Frontend)                     │
│  index.html  +  style.css  +  app.js                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────────────────┐      │
│  │ 图像上传 │  │ 3D 粒子 │  │ 毛玻璃资产面板       │      │
│  │ 拖拽/拍照│  │ 动态背景 │  │ 统计卡片 + 警告列表  │      │
│  └──────────┘  └──────────┘  └──────────────────────┘      │
├─────────────────────────────────────────────────────────────┤
│                      HTTP REST API                           │
│                FastAPI + Uvicorn + Pydantic                  │
│  POST /api/v1/detect         ← JSON Base64                  │
│  POST /api/v1/detect/upload  ← multipart/form-data           │
│  GET  /api/v1/health         ← 健康检查                     │
│  GET  /api/v1/model/info     ← 模型信息                     │
├─────────────────────────────────────────────────────────────┤
│                   核心算法层 (Core Engine)                    │
│  src/detect.py     → YOLOv8 推理引擎                        │
│  src/postprocess.py → NMS + 统计 + 收纳合规判定             │
│  src/utils.py      → 图像预处理 + 可视化                    │
│  src/train.py      → 模型训练脚本                           │
├─────────────────────────────────────────────────────────────┤
│                   深度学习框架                                │
│  PyTorch 2.0+  +  Ultralytics YOLOv8                        │
│  支持设备: CUDA / MPS (Apple Silicon) / CPU                 │
└─────────────────────────────────────────────────────────────┘
```

### 数据流

```
用户上传图片 → Base64/FormData → FastAPI 接收
    → cv2 解码 → Detector.detect()
    → YOLOv8 前向推理 → 原始张量 (class, bbox, conf)
    → NMS 过滤 → 频次统计 → 收纳判定
    → 可视化渲染 (Base64) + JSON 报告 → 返回前端
    → 前端解析 JSON → 渲染统计卡片 + 设备清单 + 警告
```

---

## 项目结构

```
digital_equipment_detect/
│
├── config/
│   └── settings.yaml              # 全局配置（模型/类别/训练/服务器）
│
├── data/
│   ├── dataset.yaml               # YOLOv8 数据集配置（20 类）
│   ├── raw/                       # 原始下载数据
│   │   ├── open_images/           # Open Images V7 摄影器材子集
│   │   ├── ewaste/                # Kaggle E-Waste 数据集
│   │   └── roboflow/              # Roboflow Universe 数据集
│   └── dataset/                   # 训练用数据集（YOLO 格式）
│       ├── images/{train,val}/
│       └── labels/{train,val}/
│
├── models/
│   └── best.pt                    # 训练完成的最佳权重
│
├── src/                           # 核心算法层
│   ├── __init__.py
│   ├── train.py                   # YOLOv8 模型训练脚本
│   ├── detect.py                  # 推理引擎（Detector 类）
│   ├── postprocess.py             # NMS / 统计 / 收纳合规判定
│   └── utils.py                   # 图像预处理 / 可视化 / 工具函数
│
├── backend/                       # FastAPI 后端
│   ├── __init__.py
│   ├── main.py                    # 应用入口 + 生命周期管理
│   ├── routes.py                  # API 路由（/detect, /health...）
│   └── schemas.py                 # Pydantic 数据模型
│
├── frontend/                      # 暗黑科技风 Web 界面
│   ├── index.html                 # 主页面
│   ├── css/
│   │   └── style.css              # Glassmorphism + 霓虹光晕
│   └── js/
│       ├── app.js                 # 主控逻辑（上传/检测/渲染）
│       ├── api.js                 # 后端 API 通信层
│       └── particles.js           # Three.js 3D 粒子背景
│
├── scripts/
│   ├── __init__.py
│   └── download_datasets.py       # 多源数据集下载工具
│
├── tests/
│   ├── __init__.py
│   └── test_detect.py             # 单元测试 + 集成测试
│
├── run.sh                         # 一键启动脚本
├── requirements.txt               # Python 依赖清单
└── README.md                      # 项目文档
```

### 代码统计

| 层级 | 文件数 | 代码行数 |
|------|--------|----------|
| 核心算法层 (`src/`) | 4 | 620 |
| 后端 API (`backend/`) | 3 | 436 |
| 前端界面 (`frontend/`) | 5 | 1,670 |
| 测试 (`tests/`) | 1 | 185 |
| 脚本 (`scripts/`) | 1 | 380 |
| **合计** | **14** | **~3,300** |

---

## 快速开始

### 环境要求

| 组件 | 版本要求 |
|------|----------|
| Python | 3.9+ |
| PyTorch | 2.0+ |
| 磁盘空间 | 5 GB+（含数据集） |
| 操作系统 | macOS / Ubuntu / Windows |

### 1. 克隆并进入项目

```bash
cd digital_equipment_detect
```

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python3 -m venv venv
source venv/bin/activate

# 安装核心依赖
pip install -r requirements.txt

# 安装数据集下载工具（可选）
pip install fiftyone kagglehub
```

### 3. 下载数据集

```bash
# 下载全部公开数据集（Open Images + Kaggle E-Waste）
python scripts/download_datasets.py --all

# 或仅下载 E-Waste（快速开始，~600MB）
python scripts/download_datasets.py --source ewaste

# 或小样本快速测试（每源 200 张）
python scripts/download_datasets.py --all --max-oid 200
```

### 4. 训练模型（可选）

```bash
# 使用下载的数据集训练 YOLOv8
python src/train.py

# 自定义参数
python src/train.py --epochs 150 --batch 32 --lr 0.0005

# 从 COCO 预训练权重微调（推荐）
python src/train.py --pretrained yolov8n.pt
```

### 5. 启动服务

```bash
# 一键启动
./run.sh

# 或手动启动
python backend/main.py
```

### 6. 访问界面

| 地址 | 说明 |
|------|------|
| `http://localhost:8765` | 🖥️ 前端可视化界面 |
| `http://localhost:8765/docs` | 📖 Swagger API 文档 |
| `http://localhost:8765/redoc` | 📋 ReDoc 文档 |

---

## 使用指南

### Web 界面操作流程

```
1. 打开 http://localhost:8765
2. 点击"选择图片"上传桌面照片（或直接拖拽）
3. 点击"执行检测"
4. 查看结果：
   ├── 左侧：带检测框的标注图像（鼠标悬停显示光晕+十字准星）
   └── 右侧：资产盘点报告
       ├── 统计卡片：设备总数 / 品类数 / 归位率 / 未归位数
       ├── 设备清单：每类名称、数量、归位率
       └── 收纳警告：未归位设备列表（红色高亮）
```

### Python API 调用

```python
from src.detect import Detector
from src.postprocess import generate_report
from src.utils import draw_detections
import cv2

# 初始化检测器
detector = Detector("models/best.pt")

# 执行检测
image = cv2.imread("desk_photo.jpg")
detections = detector.detect(image)

# 生成盘点报告
report = generate_report(detections)
print(f"检测到 {report['total_devices']} 个设备")
print(f"品类: {report['by_class']}")
print(f"归位率: {report['compliance_rate']:.1%}")

# 可视化
rendered = draw_detections(image, detections, detector.class_names)
cv2.imwrite("output.jpg", rendered)
```

### cURL 调用

```bash
# 上传文件检测
curl -X POST http://localhost:8765/api/v1/detect/upload \
  -F "file=@desk.jpg" \
  -o result.json

# Base64 方式
curl -X POST http://localhost:8765/api/v1/detect \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$(base64 desk.jpg)\", \"draw_boxes\": true}"
```

---

## API 接口文档

### 接口一览

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/v1/health` | 健康检查 |
| `GET` | `/api/v1/model/info` | 模型信息 |
| `POST` | `/api/v1/detect` | JSON Base64 图像检测 |
| `POST` | `/api/v1/detect/upload` | multipart/form-data 上传检测 |

### POST /api/v1/detect/upload

**请求**：`multipart/form-data`

| 参数 | 类型 | 说明 |
|------|------|------|
| `file` | File | 图像文件（JPG/PNG/BMP/WEBP，≤20MB） |
| `draw_boxes` | bool | 是否返回带检测框的图像（默认 true） |

**响应**：

```json
{
  "success": true,
  "message": "检测到 5 个设备",
  "report": {
    "total_devices": 5,
    "unique_classes": 3,
    "by_class": {
      "U盘": 2,
      "Type-C数据线": 1,
      "相机机身": 1,
      "相机镜头": 1
    },
    "compliance_rate": 0.6,
    "placed_count": 3,
    "unplaced_count": 2,
    "details": [
      {
        "class_id": 0,
        "class_name": "U盘",
        "confidence": 0.92,
        "bbox": [300, 200, 400, 280],
        "bbox_norm": [0.27, 0.38, 0.08, 0.11],
        "status": "未归位",
        "in_zone": false
      }
    ],
    "unplaced": [...],
    "placed": [...]
  },
  "image_base64": "/9j/4AAQSkZJRg...",
  "process_time_ms": 45.2
}
```

---

## 训练自己的模型

### 训练流程

```mermaid
graph LR
    A[采集数据] --> B[Roboflow/SAM 标注]
    B --> C[导出 YOLO 格式]
    C --> D[放入 data/dataset/]
    D --> E[配置 data/dataset.yaml]
    E --> F[python src/train.py]
    F --> G[models/best.pt]
```

### 1. 采集数据

在不同光照条件下拍摄桌面实景照片：
- ☀️ 日间自然光
- 🌙 夜间屏幕挂灯
- 💡 台灯/室内照明

建议每类至少 50 张，总计 200+ 张。

### 2. 标注数据

**推荐流程**（Roboflow + SAM 智能辅助）：

1. 上传照片到 [Roboflow](https://app.roboflow.com)
2. 使用 SAM (Segment Anything Model) 辅助标注
3. 应用数据增强（Mosaic、MixUp、HSV 抖动）
4. 导出格式选择 **YOLOv8**，下载 ZIP

### 3. 组织数据

```bash
# 将导出的数据放入项目
unzip roboflow_export.zip -d data/raw/mydata/
cp data/raw/mydata/train/images/* data/dataset/images/train/
cp data/raw/mydata/train/labels/* data/dataset/labels/train/
cp data/raw/mydata/valid/images/* data/dataset/images/val/
cp data/raw/mydata/valid/labels/* data/dataset/labels/val/
```

### 4. 开始训练

```bash
# 基础训练
python src/train.py

# 从预训练权重微调（推荐）
python src/train.py --pretrained yolov8n.pt --epochs 100

# 从断点恢复
python src/train.py --resume

# 完整参数示例
python src/train.py \
    --model yolov8s \
    --epochs 150 \
    --batch 32 \
    --lr 0.0005 \
    --device cuda:0
```

训练输出保存在 `runs/detect/train/`，最佳权重自动复制到 `models/best.pt`。

---

## 配置说明

### 模型配置 (`config/settings.yaml`)

```yaml
model:
  name: "yolov8n"          # n/s/m/l/x，越大越准但越慢
  input_size: [640, 640]   # 推理分辨率
  conf_threshold: 0.35     # 置信度阈值（越低检出越多，但误检增加）
  iou_threshold: 0.45      # NMS IoU 阈值
  device: "auto"           # auto / cpu / cuda:0 / mps
```

### 收纳区配置

```yaml
storage_zone:
  x_center: 0.65           # 收纳区中心 X（归一化 0~1）
  y_center: 0.50           # 收纳区中心 Y
  width: 0.30              # 收纳区宽度
  height: 0.40             # 收纳区高度
```

**如何调整**：在图像上设想一个矩形"收纳区"（如桌面右侧的收纳盒），估算其中心点和宽高占图像的比例，填入配置即可。

### 训练数据增强

```yaml
training:
  augment:
    hsv_h: 0.015           # 色调抖动
    hsv_s: 0.7             # 饱和度抖动
    hsv_v: 0.4             # 明度抖动（模拟不同光照）
    degrees: 10.0          # 随机旋转
    mosaic: 1.0            # Mosaic 马赛克增强
    mixup: 0.1             # MixUp 混合增强
```

---

## 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| **深度学习** | PyTorch 2.0+ | 底层张量计算框架 |
| **目标检测** | YOLOv8 (Ultralytics) | 模型架构 + 训练 pipeline |
| **后端框架** | FastAPI + Uvicorn | REST API 服务 |
| **数据校验** | Pydantic v2 | 请求/响应类型安全 |
| **图像处理** | OpenCV 4.8+ | 解码/预处理/可视化 |
| **前端基础** | HTML5 + CSS3 + ES6 | 响应式 Web 界面 |
| **3D 渲染** | Three.js r128 | 粒子背景动画 |
| **设计语言** | Glassmorphism + Neon | 暗黑科技风毛玻璃 UI |
| **数据集管理** | FiftyOne | Open Images 下载与导出 |
| **配置管理** | YAML | 模型/训练/服务器配置 |

### 浏览器兼容性

| Chrome | Firefox | Safari | Edge |
|--------|---------|--------|------|
| ✅ 90+ | ✅ 90+ | ✅ 15+ | ✅ 90+ |

---

## 数据集说明

### 当前数据集组成

| 数据源 | 图片数 | 覆盖类别 | 许可 |
|--------|--------|----------|------|
| **Kaggle E-Waste** | 4,627 | Type-C数据线(576框)、充电头(124框)、相机电池(203框)、闪光灯(100框) | CC BY 4.0 |
| **Open Images V7** | 下载中 | 相机机身、相机镜头、三脚架、手机、笔记本 | CC BY 4.0 |
| **Roboflow Universe** | 待下载 | 充电线、耳机、充电宝、线缆 | CC BY 4.0 |
| **自建数据集** | 待采集 | SD卡、TF卡、U盘、转接头、读卡器、滤镜、镜头盖、相机包 | 自定义 |

### 数据集覆盖度

```
类别覆盖热力图（12/20 类有公开数据）:

  数码外设 (0-7):   ████░░░░  4/8   E-Waste 部分覆盖
  数码配件 (8-11):  ████░░░░  3/4   充电头等有数据
  摄影器材 (12-19): ████░░░░  5/8   Open Images 覆盖相机/镜头/三脚架
```

> 💡 **建议**：公开数据集覆盖了约 60% 的类别。剩余类别（U盘、SD卡、TF卡、转接头、读卡器、滤镜、镜头盖、相机包）建议按设计文档方案自建 100-200 张标注数据。

---

## 进阶扩展

| 方向 | 描述 | 实施难度 |
|------|------|----------|
| 🔴 **实时视频流** | 接入 USB 摄像头，WebRTC 实时帧检测 | ⭐⭐⭐ |
| 🟠 **多角度融合** | 多张不同角度照片拼接全景检测 | ⭐⭐⭐⭐ |
| 🟠 **设备追踪** | 历史记录对比，标记设备增减变化 | ⭐⭐⭐ |
| 🟡 **移动端部署** | 导出 ONNX/CoreML 模型，部署到 iOS/Android | ⭐⭐⭐ |
| 🟡 **多模态** | 结合 CLIP 等 VLM 辅助识别新品类 | ⭐⭐⭐⭐ |
| 🟢 **智能推荐** | 根据未归位设备自动建议收纳方案 | ⭐⭐ |
| 🟢 **告警推送** | 设备长时间未归位时发送通知 | ⭐⭐ |
| 🟢 **Docker 部署** | 容器化一键部署，便于展示和分发 | ⭐ |

---

## 许可证

本项目代码仅供学习和研究使用。使用的公开数据集遵循各自的许可协议（CC BY 4.0）。

---

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — 目标检测框架
- [FiftyOne](https://voxel51.com/fiftyone/) — 数据集管理工具
- [Three.js](https://threejs.org/) — 3D 渲染引擎
- [Roboflow](https://roboflow.com/) — 数据标注平台
- [Kaggle E-Waste Dataset](https://www.kaggle.com/datasets/axeldavid/e-waste-dataset-e-waste-hub) — 电子废弃物数据集

---

<p align="center">
  <b>Geek Desktop Vision Butler</b> · 智能极客桌面视觉管家<br>
  Built with ❤️ using PyTorch + YOLOv8 + FastAPI + Three.js
</p>
