"""
============================================
src/utils.py - 工具函数
============================================
提供配置加载、图像预处理、设备选择等公共工具。
"""

import yaml
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import torch


# ============================================
# 配置加载
# ============================================

def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """加载 YAML 配置文件并返回字典。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


# ============================================
# 设备选择
# ============================================

def get_device(device_str: str = "auto") -> torch.device:
    """
    智能选择计算设备。
    优先级: CUDA > MPS (macOS) > CPU
    """
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str == "mps":
        return torch.device("mps")
    if device_str.startswith("cuda"):
        return torch.device(device_str)

    # auto 模式：自动检测
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


# ============================================
# 图像预处理
# ============================================

def preprocess_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
) -> np.ndarray:
    """
    图像标准化预处理：
    1. 转换为 RGB
    2. Letterbox 缩放（保持宽高比，填充灰边）
    3. 归一化到 [0, 1]
    """
    # BGR → RGB
    if len(image.shape) == 2:  # 灰度图
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:  # RGBA
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Letterbox 缩放
    img = letterbox_resize(image, target_size)
    return img


def letterbox_resize(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
) -> np.ndarray:
    """
    Letterbox 缩放：保持宽高比，用灰色填充。
    返回缩放后的图像（HWC, uint8）。
    """
    shape = img.shape[:2]  # current [height, width]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img


def draw_detections(
    image: np.ndarray,
    detections: list,
    class_names: Dict[int, str],
) -> np.ndarray:
    """
    在图像上绘制检测框和标签。

    Args:
        image: 原始 BGR 图像
        detections: 检测结果列表，每项包含 bbox, class_id, confidence
        class_names: 类别 ID → 名称映射

    Returns:
        绘制后的 BGR 图像
    """
    # 高对比度科技风配色（霓虹色系）
    COLORS = [
        (0, 255, 148),    # 荧光绿
        (255, 100, 0),    # 活力橙
        (0, 200, 255),    # 电光蓝
        (255, 0, 128),    # 霓虹粉
        (255, 255, 0),    # 亮黄
        (128, 0, 255),    # 紫罗兰
        (0, 255, 255),    # 青色
        (255, 50, 50),    # 红
        (50, 255, 150),   # 薄荷绿
        (255, 180, 0),    # 琥珀
        (180, 0, 255),    # 品红
        (0, 150, 255),    # 深天蓝
    ]

    result = image.copy()
    overlay = result.copy()

    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        cls_id = det["class_id"]
        conf = det["confidence"]
        name = class_names.get(cls_id, f"ID:{cls_id}")
        color = COLORS[cls_id % len(COLORS)]

        # 半透明填充框
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.15, result, 0.85, 0, result)

        # 发光边框（双层描边模拟光晕）
        cv2.rectangle(result, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1), color, 2)
        cv2.rectangle(result, (x1, y1), (x2, y2), (255, 255, 255), 1)

        # 标签背景
        label = f"{name} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 10, y1), color, -1)

        # 标签文字
        cv2.putText(result, label, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # 绘制十字准星中心点
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        cv2.drawMarker(result, (cx, cy), color, cv2.MARKER_CROSS, 12, 1)

    return result


def denormalize_bbox(
    bbox: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """
    将归一化 [cx, cy, w, h] 转为像素坐标 [x1, y1, x2, y2]。
    """
    cx, cy, w, h = bbox
    x1 = int((cx - w / 2) * img_w)
    y1 = int((cy - h / 2) * img_h)
    x2 = int((cx + w / 2) * img_w)
    y2 = int((cy + h / 2) * img_h)
    return x1, y1, x2, y2


def is_point_in_zone(
    px: float, py: float,
    zone: Dict[str, float],
    img_w: int = 1,
    img_h: int = 1,
) -> bool:
    """
    判断一个归一化坐标点是否落在收纳区范围内。
    所有坐标均为归一化值 (0~1)。
    """
    zx1 = zone["x_center"] - zone["width"] / 2
    zy1 = zone["y_center"] - zone["height"] / 2
    zx2 = zone["x_center"] + zone["width"] / 2
    zy2 = zone["y_center"] + zone["height"] / 2
    return zx1 <= px <= zx2 and zy1 <= py <= zy2
