"""
============================================
src/postprocess.py - 检测结果后处理与统计分析
============================================

功能:
  1. 频次统计：计算各品类设备总数
  2. 收纳合规性判定：检查设备是否位于预设收纳区内
  3. 生成结构化资产盘点报告
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import load_config, is_point_in_zone


def count_by_class(detections: List[Dict]) -> Dict[str, int]:
    """
    按类别统计设备数量。

    Args:
        detections: detect() 返回的检测列表

    Returns:
        {"U盘": 2, "Type-C数据线": 1, ...}
    """
    counter = Counter(d["class_name"] for d in detections)
    return dict(counter)


def check_storage_compliance(
    detections: List[Dict],
    config_path: str = "config/settings.yaml",
) -> List[Dict]:
    """
    收纳合规性判定（进阶亮点）。

    逻辑：
    - 读取配置中预设的虚拟"收纳区"坐标（归一化）
    - 计算每个检测框中心点是否落在收纳区内
    - 中心点在区内 → status = "已归位"
    - 中心点在区外 → status = "未归位"

    Args:
        detections: 检测列表（需包含 bbox_norm）
        config_path: 配置文件路径

    Returns:
        带状态标记的检测列表，新增字段:
          - status: "已归位" | "未归位"
          - in_zone: bool
    """
    config = load_config(config_path)
    zone = config.get("storage_zone", {})

    if not zone:
        # 未配置收纳区，全部标记为"未知"
        for d in detections:
            d["status"] = "未知"
            d["in_zone"] = False
        return detections

    for d in detections:
        cx, cy, _, _ = d.get("bbox_norm", [0, 0, 0, 0])
        in_zone = is_point_in_zone(cx, cy, zone)

        d["in_zone"] = bool(in_zone)
        d["status"] = "已归位" if in_zone else "未归位"

    return detections


def generate_report(
    detections: List[Dict],
    config_path: str = "config/settings.yaml",
) -> Dict[str, Any]:
    """
    生成结构化的资产盘点报告。

    Returns:
        {
            "total_devices": int,          # 检测到的设备总数
            "unique_classes": int,         # 出现的品类数
            "by_class": {str: int},        # 分类计数
            "compliance_rate": float,      # 归位率 (0~1)
            "unplaced": List[Dict],        # 未归位设备列表
            "placed": List[Dict],          # 已归位设备列表
            "details": List[Dict],         # 全部设备详情
        }
    """
    config = load_config(config_path)
    total = len(detections)
    by_class = count_by_class(detections)

    # 收纳合规检测
    detections = check_storage_compliance(detections, config_path)

    placed = [d for d in detections if d.get("status") == "已归位"]
    unplaced = [d for d in detections if d.get("status") == "未归位"]
    unknown = [d for d in detections if d.get("status") not in ("已归位", "未归位")]

    # 归位率（排除未知状态）
    known_total = len(placed) + len(unplaced)
    compliance_rate = len(placed) / known_total if known_total > 0 else 0.0

    report = {
        "timestamp": str(Path(__file__).stat().st_mtime),  # 简易时间戳
        "total_devices": total,
        "unique_classes": len(by_class),
        "by_class": by_class,
        "compliance_rate": round(compliance_rate, 4),
        "placed_count": len(placed),
        "unplaced_count": len(unplaced),
        "unknown_count": len(unknown),
        "unplaced": unplaced,
        "placed": placed,
        "details": detections,
    }

    return report


def print_report(report: Dict[str, Any]):
    """打印格式化的盘点报告（终端友好）。"""
    print("\n" + "=" * 50)
    print("  📊 智能极客桌面视觉管家 - 资产盘点报告")
    print("=" * 50)
    print(f"  设备总数:     {report['total_devices']}")
    print(f"  品类数:       {report['unique_classes']}")
    print(f"  归位率:       {report['compliance_rate']:.1%}")
    print(f"  已归位:       {report['placed_count']}")
    print(f"  未归位:       {report['unplaced_count']}")
    print("-" * 50)
    print("  设备清单:")
    for name, count in report["by_class"].items():
        print(f"    • {name}: {count}个")
    print("-" * 50)
    if report["unplaced"]:
        print("  ⚠️  未归位设备:")
        for d in report["unplaced"]:
            print(f"    • {d['class_name']} (置信度: {d['confidence']:.0%})")
    print("=" * 50)
