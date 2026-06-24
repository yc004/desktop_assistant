"""
============================================
src/detect.py - YOLOv8 推理引擎
============================================

核心推理模块：加载模型，执行前向推理，返回原始检测张量。

使用示例:
    from src.detect import Detector
    detector = Detector("models/best.pt")
    results = detector.detect("test.jpg")
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from src.utils import load_config, get_device


class Detector:
    """
    YOLOv8 目标检测器封装。
    负责模型加载与前向推理，输出结构化检测结果。
    """

    def __init__(
        self,
        weights_path: str = "models/best.pt",
        config_path: str = "config/settings.yaml",
    ):
        self.config = load_config(config_path)
        self.class_names = self.config["classes"]
        self.conf_threshold = self.config["model"]["conf_threshold"]
        self.iou_threshold = self.config["model"]["iou_threshold"]
        self.device = get_device(self.config["model"]["device"])

        # 加载模型
        self._load_model(weights_path)

    def _load_model(self, weights_path: str):
        """加载 YOLOv8 模型权重。"""
        weight_file = Path(weights_path)
        self.is_custom_model = weight_file.exists()

        if not self.is_custom_model:
            # 通用预训练模型（COCO 80 类）
            print(f"⚠️  未找到权重 {weights_path}，使用默认 yolov8n.pt 进行演示。")
            print("💡 请先运行 src/train.py 训练自定义模型。")
            self.model = YOLO("yolov8n.pt")
            # 使用 COCO 80 类名称
            self.class_names = self.model.names
            self.num_classes = len(self.class_names)
            print(f"📋 使用 COCO 预训练类别: {self.num_classes} 类")
        else:
            self.model = YOLO(str(weight_file))
            self.num_classes = len(self.class_names)
            print(f"📋 使用自定义模型类别: {self.num_classes} 类")

        # 将模型移到目标设备
        self.model.to(self.device.type if self.device.type != "mps" else "cpu")

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        对输入图像执行目标检测。

        Args:
            image: BGR 格式的 numpy 数组 (H, W, 3)

        Returns:
            检测结果列表，每项包含:
                - class_id: int      类别编号
                - class_name: str    类别名称
                - confidence: float  置信度 (0~1)
                - bbox: list         像素坐标 [x1, y1, x2, y2]
                - bbox_norm: list    归一化坐标 [cx, cy, w, h]
        """
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )

        detections = []
        if len(results) == 0 or results[0].boxes is None:
            return detections

        result = results[0]
        boxes = result.boxes

        img_h, img_w = image.shape[:2]

        for i in range(len(boxes)):
            # 原始张量
            cls_id = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())

            # 像素坐标
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()

            # 归一化坐标 (cy, cx, w, h)
            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h

            detections.append({
                "class_id": cls_id,
                "class_name": self.class_names.get(cls_id, f"unknown_{cls_id}"),
                "confidence": round(conf, 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_norm": [round(cx, 4), round(cy, 4), round(w, 4), round(h, 4)],
            })

        return detections

    def detect_file(self, image_path: str) -> Tuple[List[Dict], np.ndarray]:
        """从文件路径读取图像并检测。"""
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {image_path}")
        detections = self.detect(image)
        return detections, image

    def get_model_info(self) -> Dict[str, Any]:
        """返回模型基本信息。"""
        return {
            "model_name": self.config["model"]["name"],
            "input_size": self.config["model"]["input_size"],
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "device": str(self.device),
            "num_classes": len(self.class_names),
            "classes": self.class_names,
        }
