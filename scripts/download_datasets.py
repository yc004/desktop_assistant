"""
============================================
scripts/download_datasets.py
多源数据集下载 & YOLO 格式转换工具
============================================

数据来源:
  1. Open Images V7   → 相机/镜头/三脚架/手机   (FiftyOne)
  2. Kaggle E-Waste   → 线缆/连接器/充电头      (kagglehub)
  3. Roboflow Universe → 移动配件/线缆           (手动 + API)

输出目录:
  data/raw/{open_images,ewaste,roboflow}/
  data/dataset/images/{train,val}/
  data/dataset/labels/{train,val}/

使用方法:
  python scripts/download_datasets.py --all              # 下载全部
  python scripts/download_datasets.py --source open_images  # 仅 Open Images
  python scripts/download_datasets.py --sample 200          # 每源 200 张测试
"""

import argparse
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_DIR = PROJECT_ROOT / "data" / "dataset"

# ============================================
# 类别映射: 数据源类别 → 项目 20 类
# ============================================

# Open Images V7 LabelName → (项目ID, 项目名)
OID_MAPPING = {
    "/m/0dv5r":   (12, "相机机身"),     # Camera
    "/m/0dv5r":   (12, "相机机身"),     # Camera (alias)
    "/m/0283dt1": (14, "三脚架"),       # Tripod
    "/m/050k8":   (12, "相机机身"),     # Digital camera
    "/m/01c648":  (13, "相机镜头"),     # Camera lens
    "/m/01g317":  (12, "相机机身"),     # Camera accessory → 归入相机
    "/m/0h8nz5j": (3,  "Type-C转接头"), # Electronics accessory → 转接头
    "/m/0c_jd":   (12, "相机机身"),     # Camera accessory
    "/m/0h8nz5j": (4,  "USB转接头"),   # Electronics accessory
}

# OID 英文名 → (项目ID, 项目名)
OID_CLASS_NAMES = [
    ("Camera",         12, "相机机身"),
    ("Tripod",         14, "三脚架"),
    ("Camera lens",    13, "相机镜头"),
    ("Camera accessory", 12, "相机机身"),   # 归入相机
    ("Mobile phone",   8,  "无线耳机"),     # 手机 → 辅助
    ("Laptop",         10, "移动硬盘"),     # 笔记本 → 辅助
    ("Headphones",     8,  "无线耳机"),
    ("Watch",          9,  "智能手表"),
]

# Kaggle E-Waste 近似映射（按关键词匹配）
EWASTE_KEYWORDS = {
    "cable":          (5,  "Type-C数据线"),
    "charger":        (11, "充电头"),
    "usb":            (4,  "USB转接头"),
    "connector":      (4,  "USB转接头"),
    "adapter":        (3,  "Type-C转接头"),
    "memory":         (1,  "SD卡"),
    "sd":             (1,  "SD卡"),
    "headphone":      (8,  "无线耳机"),
    "earphone":       (8,  "无线耳机"),
    "hard drive":     (10, "移动硬盘"),
    "hdd":            (10, "移动硬盘"),
    "battery":        (17, "相机电池"),
    "watch":          (9,  "智能手表"),
    "flash":          (15, "闪光灯"),
    "card reader":    (7,  "读卡器"),
}


# ============================================
# 工具函数
# ============================================

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _install_pkg(pkg_name: str, import_name: str = None):
    """按需安装 Python 包。"""
    import_name = import_name or pkg_name
    try:
        __import__(import_name)
        return True
    except ImportError:
        print(f"  📦 安装 {pkg_name} ...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_name, "-q"])
        return True


# ============================================
# 源 1: Open Images V7（FiftyOne 方式）
# ============================================

def download_open_images(max_per_class: int = 1000):
    """
    使用 FiftyOne 从 Open Images V7 下载摄影器材子集。

    优势: FiftyOne 是 Voxel51 维护的官方工具，自动处理
          Google Cloud 鉴权，支持按类别筛选、格式导出。
    """
    print("\n" + "=" * 60)
    print("📸 源 1/3: Open Images V7 → 摄影器材")
    print("=" * 60)

    _install_pkg("fiftyone", "fiftyone")
    import fiftyone as fo
    import fiftyone.zoo as foz

    oid_dir = RAW_DIR / "open_images"
    ensure_dir(oid_dir)

    # 提取目标类名列表
    target_classes = [name for name, _, _ in OID_CLASS_NAMES]

    print(f"  目标类: {target_classes}")
    print(f"  每类上限: {max_per_class}")
    print(f"  下载目录: {oid_dir}")

    # ---- 下载训练集 ----
    print("\n  📥 下载 Open Images V7 训练集...")
    try:
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split="train",
            classes=target_classes,
            max_samples=max_per_class,
            dataset_dir=str(oid_dir / "fiftyone"),
            label_types=["detections"],
        )
        print(f"  ✅ 训练集: {len(dataset)} 张")
    except Exception as e:
        print(f"  ❌ 训练集下载失败: {e}")
        print("  💡 可能原因: 网络问题或 Google Cloud 限流")
        print("  💡 重试: 重新运行本脚本 (FiftyOne 支持断点续传)")
        return

    # ---- 下载验证集 ----
    print("\n  📥 下载 Open Images V7 验证集...")
    val_samples = max(100, max_per_class // 5)
    try:
        val_dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split="validation",
            classes=target_classes,
            max_samples=val_samples,
            dataset_dir=str(oid_dir / "fiftyone"),
            label_types=["detections"],
        )
        print(f"  ✅ 验证集: {len(val_dataset)} 张")
    except Exception as e:
        print(f"  ⚠️  验证集下载失败 (非致命): {e}")
        val_dataset = None

    # ---- 合并并导出为 YOLO 格式 ----
    print("\n  🔄 转换 Open Images → YOLO 格式...")

    # 合并数据集
    if val_dataset:
        dataset.merge_samples(val_dataset)

    # 导出到临时目录
    yolo_export_dir = oid_dir / "yolo_export"
    ensure_dir(yolo_export_dir)

    try:
        dataset.export(
            export_dir=str(yolo_export_dir),
            dataset_type=fo.types.YOLOv5Dataset,
            classes=target_classes,
            label_field="detections",
        )
    except Exception as e:
        print(f"  ❌ 导出失败: {e}")
        return

    # ---- 重映射类别 ID ----
    # FiftyOne 导出的 YOLO 标注使用临时索引 (0,1,2...)
    # 需映射到我们的 20 类 ID
    oid_temp_to_project = {}
    for oid_name, proj_id, proj_name in OID_CLASS_NAMES:
        if oid_name in target_classes:
            temp_idx = target_classes.index(oid_name)
            oid_temp_to_project[temp_idx] = proj_id

    print(f"  类别映射: {oid_temp_to_project}")

    _remap_yolo_labels(yolo_export_dir, oid_temp_to_project)

    # ---- 拆分到最终数据集目录 ----
    for split in ["train", "val"]:
        src_img = yolo_export_dir / "images" / split
        src_lbl = yolo_export_dir / "labels" / split
        if src_img.exists():
            _copy_to_dataset(src_img, src_lbl, "oid", split)

    print(f"  ✅ Open Images 处理完成")


# ============================================
# 源 2: Kaggle E-Waste
# ============================================

def download_ewaste():
    """从 Kaggle 下载 E-Waste 数据集 → 提取线缆/充电/连接器相关类。"""
    print("\n" + "=" * 60)
    print("🔌 源 2/3: Kaggle E-Waste → 线缆/充电/连接器")
    print("=" * 60)

    _install_pkg("kagglehub", "kagglehub")
    import kagglehub

    ewaste_dir = RAW_DIR / "ewaste"
    ensure_dir(ewaste_dir)

    print("  📥 从 Kaggle 下载 E-Waste Dataset...")
    try:
        dl_path = kagglehub.dataset_download("axeldavid/e-waste-dataset-e-waste-hub")
        src_path = Path(dl_path)
        print(f"  ✅ 下载到: {src_path}")
    except Exception as e:
        print(f"  ❌ 下载失败: {e}")
        print("  💡 手动下载: https://www.kaggle.com/datasets/axeldavid/e-waste-dataset-e-waste-hub")
        print("  💡 下载后解压到:", ewaste_dir)
        return

    # E-Waste 目录结构: dataset/{60-20-20,70-20-10,80-10-10}/{train,valid,test}/{images,labels}/
    # 选择 split_ratio = "60-20-20" (最常用)
    split_ratio = "60-20-20"
    dataset_root = src_path / "dataset" / split_ratio
    if not dataset_root.exists():
        # 尝试找第一个存在的 split
        for s in ["60-20-20", "70-20-10", "80-10-10"]:
            candidate = src_path / "dataset" / s
            if candidate.exists():
                dataset_root = candidate
                split_ratio = s
                break

    if not dataset_root.exists():
        print("  ❌ 未找到数据集子目录")
        return

    print(f"  📂 数据源: {dataset_root} (split={split_ratio})")

    # 加载 data.yaml
    yaml_path = dataset_root / "data.yaml"
    src_names = {}
    if yaml_path.exists():
        import yaml
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
            names_list = cfg.get("names", [])
            # 转为 {index: name} 字典
            if isinstance(names_list, list):
                src_names = {i: name for i, name in enumerate(names_list)}
            elif isinstance(names_list, dict):
                src_names = names_list

    print(f"  源类别数: {len(src_names)}")

    # 构建重映射: E-Waste 37类 → 项目 20类
    remap = {}
    for old_id, old_name in src_names.items():
        old_name_lower = old_name.lower()
        for keyword, (new_id, new_name) in EWASTE_KEYWORDS.items():
            if keyword.lower() in old_name_lower:
                remap[int(old_id)] = new_id
                print(f"    映射: [{old_name}({old_id})] → [{new_id}] {new_name}")
                break

    # E-Waste split 命名: train, valid, test
    split_map = {"train": "train", "valid": "val", "test": "val"}  # test → val

    for src_split, dst_split in split_map.items():
        src_img = dataset_root / src_split / "images"
        src_lbl = dataset_root / src_split / "labels"
        if not src_img.exists() or not src_lbl.exists():
            continue

        # 创建临时标签目录用于重映射后标签
        tmp_lbl = ewaste_dir / "tmp_labels" / dst_split
        ensure_dir(tmp_lbl)

        # 遍历所有标签文件，重映射类别 ID
        for lbl_file in src_lbl.glob("*.txt"):
            new_lines = []
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    old_id = int(parts[0])
                    if old_id in remap:
                        parts[0] = str(remap[old_id])
                        new_lines.append(" ".join(parts) + "\n")
            if new_lines:
                with open(tmp_lbl / lbl_file.name, "w") as f:
                    f.writelines(new_lines)

        _copy_to_dataset(src_img, tmp_lbl, f"ewaste_{split_ratio}", dst_split)

    print("  ✅ E-Waste 处理完成")


# ============================================
# 源 3: Roboflow Universe 指引
# ============================================

ROBOTFLOW_RECOMMENDATIONS = """
  ┌──────────────────────────────────────────────────────────────┐
  │ 🎯 推荐 Roboflow 数据集 (在浏览器中打开链接下载 YOLOv8 格式) │
  ├──────────────────────────────────────────────────────────────┤
  │ 1. Mobile Accessories                                       │
  │    https://universe.roboflow.com/mi-apu8i/mobile-accessories │
  │    类: Charging cable, Headphones, Power bank, Phone case    │
  │                                                              │
  │ 2. Cable Final                                              │
  │    https://universe.roboflow.com/demo1-1qksm/cable-final     │
  │    类: USB Cable (Connected/Disconnected), IO Cable          │
  │                                                              │
  │ 3. Accessories Detection                                    │
  │    https://universe.roboflow.com/search?q=usb+cable+charger  │
  │    搜索更多...                                                │
  └──────────────────────────────────────────────────────────────┘

  💡 Roboflow Universe 下载步骤:
    1. 打开链接 → 点击页面上的 "Download this Dataset"
    2. Format 选择 "YOLOv8"
    3. 勾选 "Preprocessing: Auto-Orient, Resize 640×640"
    4. 下载 ZIP → 解压到 data/raw/roboflow/
"""


def download_roboflow():
    """Roboflow 数据集下载（指引 + API 自动下载）。"""
    print("\n" + "=" * 60)
    print("📱 源 3/3: Roboflow Universe → 移动配件/线缆")
    print("=" * 60)

    rf_dir = RAW_DIR / "roboflow"
    ensure_dir(rf_dir)

    print(ROBOTFLOW_RECOMMENDATIONS)

    # 尝试 API 自动下载
    api_key = os.environ.get("ROBOTFLOW_API_KEY")
    if api_key:
        print("  🔑 检测到 ROBOTFLOW_API_KEY，自动下载...")
        _download_roboflow_via_api(rf_dir)
    else:
        print("  💡 设置环境变量可自动下载:")
        print("     export ROBOTFLOW_API_KEY='your_key_here'")
        print("     python scripts/download_datasets.py --source roboflow")


def _download_roboflow_via_api(out_dir: Path):
    """通过 Roboflow API 自动下载指定数据集。"""
    _install_pkg("roboflow", "roboflow")
    from roboflow import Roboflow

    api_key = os.environ.get("ROBOTFLOW_API_KEY", "")
    rf = Roboflow(api_key=api_key)

    targets = [
        {
            "workspace": "mi-apu8i",
            "project": "mobile-accessories",
            "version": 1,
        },
        {
            "workspace": "demo1-1qksm",
            "project": "cable-final",
            "version": 1,
        },
    ]

    for cfg in targets:
        try:
            proj = rf.workspace(cfg["workspace"]).project(cfg["project"])
            ds = proj.version(cfg["version"]).download("yolov8")
            src = Path(ds.location)

            # 拷贝到 roboflow 目录
            dst = out_dir / cfg["project"]
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"  ✅ {cfg['project']} → {dst}")

            # 复制有效子集到 dataset 目录
            for split in ["train", "val"]:
                s_img = dst / split / "images"
                s_lbl = dst / split / "labels"
                if s_img.exists():
                    _copy_to_dataset(s_img, s_lbl, f"rf_{cfg['project']}", split)

        except Exception as e:
            print(f"  ⚠️  {cfg['project']} 下载失败: {e}")


# ============================================
# YOLO 格式工具
# ============================================

def _remap_yolo_labels(base_dir: Path, mapping: Dict[int, int]):
    """
    批量重映射 YOLO 标签文件中的类别 ID。

    Args:
        base_dir: 包含 images/ 和 labels/ 的目录
        mapping: {旧ID → 新ID}
    """
    for split in ["train", "val", "test"]:
        label_dir = base_dir / "labels" / split
        if not label_dir.exists():
            continue
        for lbl_file in label_dir.glob("*.txt"):
            new_lines = []
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    old_id = int(parts[0])
                    if old_id in mapping:
                        parts[0] = str(mapping[old_id])
                        new_lines.append(" ".join(parts) + "\n")
            if new_lines:
                with open(lbl_file, "w") as f:
                    f.writelines(new_lines)


def _copy_to_dataset(
    src_img_dir: Path,
    src_lbl_dir: Path,
    prefix: str,
    split: str,
):
    """
    将源图像和标签复制到 data/dataset/images/{split} 和 labels/{split}。
    文件名加前缀避免冲突。
    """
    dst_img = DATASET_DIR / "images" / split
    dst_lbl = DATASET_DIR / "labels" / split
    ensure_dir(dst_img)
    ensure_dir(dst_lbl)

    if not src_img_dir.exists():
        return

    count = 0
    for img_path in src_img_dir.glob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"

        new_name = f"{prefix}_{img_path.name}"
        shutil.copy2(img_path, dst_img / new_name)

        if lbl_path.exists():
            shutil.copy2(lbl_path, dst_lbl / f"{Path(new_name).stem}.txt")
        else:
            # 创建空标签文件（YOLO 要求标签存在）
            (dst_lbl / f"{Path(new_name).stem}.txt").touch()

        count += 1

    if count > 0:
        print(f"    [{prefix}] {split}: {count} 张")


# ============================================
# 统计汇总
# ============================================

def print_summary():
    """打印数据集下载汇总。"""
    print("\n" + "=" * 60)
    print("📊 数据集汇总")
    print("=" * 60)

    total = 0
    for split in ["train", "val"]:
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        if img_dir.exists():
            imgs = sorted(img_dir.glob("*"))
            non_empty = sum(1 for l in lbl_dir.glob("*.txt") if l.stat().st_size > 0)
            total += len(imgs)
            print(f"  {split}: {len(imgs)} 张图 ({non_empty} 有标注)")

    # 按类统计
    class_counts = defaultdict(int)
    for split in ["train", "val"]:
        lbl_dir = DATASET_DIR / "labels" / split
        if lbl_dir.exists():
            for lbl_file in lbl_dir.glob("*.txt"):
                if lbl_file.stat().st_size == 0:
                    continue
                with open(lbl_file) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            class_counts[cls_id] += 1

    if class_counts:
        print(f"\n  标注框分布:")
        for cls_id in sorted(class_counts.keys()):
            # 尝试从 settings.yaml 获取中文名
            print(f"    类 {cls_id:2d}: {class_counts[cls_id]:5d} 个框")

    print(f"\n  📁 数据集路径: {DATASET_DIR}")
    if total == 0:
        print("  ⚠️  尚未下载任何数据！请运行下载脚本")
    else:
        print(f"  ✅ 总计 {total} 张图像可开始训练")
        print(f"  🚀 下一步: python src/train.py")


# ============================================
# 主入口
# ============================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="多源数据集下载 & YOLO 格式转换",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/download_datasets.py --all                  # 下载全部
  python scripts/download_datasets.py --source open_images   # 仅 Open Images
  python scripts/download_datasets.py --source ewaste        # 仅 E-Waste
  python scripts/download_datasets.py --source roboflow      # 仅 Roboflow
  python scripts/download_datasets.py --all --max-oid 500    # 每类最多 500 张
        """,
    )
    parser.add_argument("--all", action="store_true", help="下载全部数据源")
    parser.add_argument("--source", choices=["open_images", "ewaste", "roboflow"],
                        help="指定单个数据源")
    parser.add_argument("--max-oid", type=int, default=1000,
                        help="Open Images 每类最大下载张数 (默认 1000)")
    parser.add_argument("--summary", action="store_true", help="仅打印数据集统计")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.summary:
        print_summary()
        return

    print("=" * 60)
    print("📦 智能极客桌面视觉管家 - 数据集下载工具")
    print("=" * 60)
    print(f"  数据根目录: {RAW_DIR}")
    print(f"  输出目录:   {DATASET_DIR}")
    print("")

    # 确保基础目录
    for d in [RAW_DIR, DATASET_DIR / "images" / "train",
              DATASET_DIR / "images" / "val",
              DATASET_DIR / "labels" / "train",
              DATASET_DIR / "labels" / "val"]:
        ensure_dir(d)

    if args.all or args.source == "open_images":
        download_open_images(max_per_class=args.max_oid)
    if args.all or args.source == "ewaste":
        download_ewaste()
    if args.all or args.source == "roboflow":
        download_roboflow()

    print_summary()


if __name__ == "__main__":
    main()
