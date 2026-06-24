#!/bin/bash
# ============================================
# run.sh - 智能极客桌面视觉管家 一键启动脚本
# ============================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================"
echo "🚀 智能极客桌面视觉管家 - 启动中..."
echo "============================================"
echo ""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# ---- 检查 Python 环境 ----
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ 未找到 python3，请先安装 Python 3.9+${NC}"
    exit 1
fi

# ---- 检查依赖 ----
echo -e "${CYAN}📦 检查依赖...${NC}"
python3 -c "import torch" 2>/dev/null || {
    echo -e "${RED}⚠️  PyTorch 未安装，请先运行: pip install -r requirements.txt${NC}"
    echo "   如果已有 GPU，安装 CUDA 版本: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118"
}

python3 -c "import ultralytics" 2>/dev/null || {
    echo -e "${RED}⚠️  ultralytics 未安装，正在安装...${NC}"
    pip install ultralytics
}

python3 -c "import fastapi" 2>/dev/null || {
    echo -e "${RED}⚠️  FastAPI 未安装，正在安装...${NC}"
    pip install fastapi uvicorn python-multipart
}

echo -e "${GREEN}✅ 依赖检查完成${NC}"
echo ""

# ---- 检查模型权重 ----
if [ ! -f "models/best.pt" ]; then
    echo -e "${CYAN}📦 未检测到训练权重 models/best.pt${NC}"
    echo "  服务将使用 YOLOv8n 官方预训练模型进行演示。"
    echo "  如需使用自定义模型，请先运行: python3 src/train.py"
    echo ""
fi

# ---- 启动服务 ----
echo -e "${GREEN}🌐 启动 API 服务...${NC}"
echo ""
echo "  📖 API 文档:  http://localhost:8765/docs"
echo "  🖥️  前端界面:  http://localhost:8765/"
echo ""
echo "  按 Ctrl+C 停止服务"
echo "============================================"
echo ""

python3 backend/main.py
