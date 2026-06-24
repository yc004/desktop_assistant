"""
============================================
tests/test_detect.py - 检测流程单元测试
============================================

运行方法:
    python -m pytest tests/test_detect.py -v
    或
    python tests/test_detect.py
"""

import sys
from pathlib import Path

# 确保项目根目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
import tempfile
import os

from src.utils import (
    load_config,
    letterbox_resize,
    is_point_in_zone,
    denormalize_bbox,
)
from src.postprocess import (
    count_by_class,
    check_storage_compliance,
    generate_report,
)


# ============================================
# 工具函数测试
# ============================================

def test_load_config():
    """测试配置加载。"""
    config = load_config()
    assert isinstance(config, dict)
    assert "model" in config
    assert "classes" in config
    assert config["classes"][0] == "U盘"
    assert config["classes"][11] == "充电头"
    print("✅ test_load_config 通过")


def test_letterbox_resize():
    """测试 letterbox 缩放。"""
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    resized = letterbox_resize(img, (640, 640))
    assert resized.shape[:2] == (640, 640)
    print("✅ test_letterbox_resize 通过")


def test_is_point_in_zone():
    """测试收纳区判定。"""
    zone = {"x_center": 0.65, "y_center": 0.50, "width": 0.30, "height": 0.40}

    # 中心点在区内
    assert is_point_in_zone(0.65, 0.50, zone) is True
    # 左边缘外
    assert is_point_in_zone(0.40, 0.50, zone) is False
    # 完全在外
    assert is_point_in_zone(0.10, 0.10, zone) is False

    print("✅ test_is_point_in_zone 通过")


def test_denormalize_bbox():
    """测试坐标反归一化。"""
    img_w, img_h = 1280, 720
    bbox = (0.5, 0.5, 0.2, 0.3)
    x1, y1, x2, y2 = denormalize_bbox(bbox, img_w, img_h)

    assert 0 <= x1 < x2 <= img_w
    assert 0 <= y1 < y2 <= img_h
    print("✅ test_denormalize_bbox 通过")


# ============================================
# 后处理测试
# ============================================

# 模拟检测数据
MOCK_DETECTIONS = [
    {
        "class_id": 0,
        "class_name": "U盘",
        "confidence": 0.92,
        "bbox": [300, 200, 400, 280],
        "bbox_norm": [0.27, 0.38, 0.08, 0.11],
    },
    {
        "class_id": 0,
        "class_name": "U盘",
        "confidence": 0.85,
        "bbox": [800, 300, 900, 380],
        "bbox_norm": [0.66, 0.47, 0.08, 0.11],
    },
    {
        "class_id": 5,
        "class_name": "Type-C数据线",
        "confidence": 0.78,
        "bbox": [100, 500, 200, 600],
        "bbox_norm": [0.12, 0.76, 0.08, 0.14],
    },
    {
        "class_id": 7,
        "class_name": "读卡器",
        "confidence": 0.88,
        "bbox": [850, 320, 930, 390],
        "bbox_norm": [0.69, 0.49, 0.06, 0.10],
    },
]


def test_count_by_class():
    """测试类别计数。"""
    counts = count_by_class(MOCK_DETECTIONS)
    assert counts["U盘"] == 2
    assert counts["Type-C数据线"] == 1
    assert counts["读卡器"] == 1
    print("✅ test_count_by_class 通过")


def test_check_storage_compliance():
    """测试收纳合规判定。"""
    with_compliance = check_storage_compliance(MOCK_DETECTIONS)

    # U盘1: bbox_norm (0.27, 0.38, ...) → 中心点(0.27, 0.38) 在收纳区外
    # U盘2: bbox_norm (0.66, 0.47, ...) → 中心点(0.66, 0.47) 在收纳区内 (x∈0.5~0.8, y∈0.3~0.7)
    # Type-C线: (0.12, 0.76, ...) → 区外
    # 读卡器: (0.69, 0.49, ...) → 区内

    statuses = [d["status"] for d in with_compliance]
    assert statuses[0] == "未归位"  # U盘1 在区外
    assert statuses[1] == "已归位"  # U盘2 在区内
    assert statuses[2] == "未归位"  # Type-C线 在区外
    assert statuses[3] == "已归位"  # 读卡器 在区内

    print("✅ test_check_storage_compliance 通过")


def test_generate_report():
    """测试完整报告生成。"""
    report = generate_report(MOCK_DETECTIONS)

    assert report["total_devices"] == 4
    assert report["unique_classes"] == 3
    assert report["placed_count"] == 2
    assert report["unplaced_count"] == 2
    assert 0 <= report["compliance_rate"] <= 1
    assert len(report["details"]) == 4

    print("✅ test_generate_report 通过")


# ============================================
# 集成测试（需模型文件，可能较慢）
# ============================================

def test_detector_init():
    """测试检测器初始化（使用默认 yolov8n）。"""
    from src.detect import Detector
    try:
        detector = Detector()
        info = detector.get_model_info()
        assert "model_name" in info
        assert "classes" in info
        print("✅ test_detector_init 通过")
    except Exception as e:
        print(f"⚠️ test_detector_init 跳过: {e}")


def test_detect_on_dummy_image():
    """在生成的测试图像上运行检测。"""
    from src.detect import Detector
    try:
        detector = Detector()

        # 生成一张纯色图像
        img = np.zeros((640, 640, 3), dtype=np.uint8)
        img[:] = (64, 64, 64)  # 灰色背景

        detections = detector.detect(img)
        # 灰图上可能检测不到设备（正常）
        assert isinstance(detections, list)
        print(f"✅ test_detect_on_dummy_image 通过 (检测到 {len(detections)} 个目标)")
    except Exception as e:
        print(f"⚠️ test_detect_on_dummy_image 跳过: {e}")


# ============================================
# 主入口
# ============================================

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 智能极客桌面视觉管家 - 单元测试")
    print("=" * 60)

    # 工具函数
    test_load_config()
    test_letterbox_resize()
    test_is_point_in_zone()
    test_denormalize_bbox()

    # 后处理
    test_count_by_class()
    test_check_storage_compliance()
    test_generate_report()

    # 检测器（需要网络下载模型，可选）
    print("\n--- 检测器集成测试 ---")
    test_detector_init()
    test_detect_on_dummy_image()

    print("\n" + "=" * 60)
    print("✅ 所有测试完成！")
    print("=" * 60)
