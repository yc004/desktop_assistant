"""
============================================
backend/main.py - FastAPI 应用入口
============================================

启动方式:
    python backend/main.py
    或
    uvicorn backend.main:app --host 0.0.0.0 --port 8765 --reload

API 文档 (启动后访问):
    - Swagger UI:  http://localhost:8765/docs
    - ReDoc:       http://localhost:8765/redoc
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.utils import load_config
from src.detect import Detector
from backend.routes import router, router_ws, set_detector


# ============================================
# 应用生命周期
# ============================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用启动时加载模型，关闭时释放资源。
    """
    print("=" * 60)
    print("🚀 智能极客桌面视觉管家 - API 服务启动中...")
    print("=" * 60)

    # 加载模型
    config_path = PROJECT_ROOT / "config" / "settings.yaml"
    config = load_config(str(config_path))

    print(f"📦 加载模型: {config['model']['name']}")
    print(f"🎯 置信度阈值: {config['model']['conf_threshold']}")
    print(f"📐 IoU 阈值: {config['model']['iou_threshold']}")

    det = Detector(
        weights_path=str(PROJECT_ROOT / config["model"]["weights_path"]),
        config_path=str(config_path),
    )
    set_detector(det)

    print(f"⚡ 计算设备: {det.device}")
    print(f"✅ 模型加载完成")
    print(f"📖 API 文档: http://localhost:{config['server']['port']}/docs")
    print("=" * 60)

    yield

    print("👋 服务关闭")


# ============================================
# 创建应用
# ============================================

app = FastAPI(
    title="智能极客桌面视觉管家 API",
    description="""
    ## 功能概览

    - **图像检测**: 上传桌面照片，识别所有数码设备
    - **资产盘点**: 自动生成结构化报告（品类、数量、位置）
    - **收纳合规**: 检查设备是否在预设收纳区内

    ## 使用流程

    1. 调用 `POST /api/v1/detect/upload` 上传图像
    2. 获取带检测框的可视化图像 + JSON 盘点报告
    3. 前端可视化展示
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 跨域（允许前端开发调试）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)
app.include_router(router_ws)


# ============================================
# 静态文件服务（前端）
# ============================================

frontend_path = PROJECT_ROOT / "frontend"
if frontend_path.exists():
    app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")
    print(f"🌐 前端静态文件: {frontend_path}")


# ============================================
# 直接运行入口
# ============================================

if __name__ == "__main__":
    config = load_config(str(PROJECT_ROOT / "config" / "settings.yaml"))
    host = config["server"]["host"]
    port = config["server"]["port"]

    uvicorn.run(
        "backend.main:app",
        host=host,
        port=port,
        reload=True,
        log_level="info",
    )
