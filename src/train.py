"""
============================================
src/train.py - YOLOv8 模型训练脚本
============================================

使用方法:
    python src/train.py                          # 使用默认配置训练
    python src/train.py --epochs 150 --batch 32  # 自定义参数
    python src/train.py --resume                 # 从断点恢复训练

训练输出将保存到:
    runs/detect/train/  (ultralytics 默认目录)
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from src.utils import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 桌面数码设备检测训练")
    parser.add_argument("--config", default="config/settings.yaml", help="配置文件路径")
    parser.add_argument("--model", default=None, help="基础模型 (覆盖配置)")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="批次大小")
    parser.add_argument("--lr", type=float, default=None, help="初始学习率")
    parser.add_argument("--device", default=None, help="计算设备")
    parser.add_argument("--resume", action="store_true", help="从断点恢复训练")
    parser.add_argument("--pretrained", default=None, help="预训练权重路径")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # 合并参数：CLI 参数优先于配置文件
    model_name = args.model or config["model"]["name"]
    epochs = args.epochs or config["training"]["epochs"]
    batch = args.batch or config["training"]["batch_size"]
    lr0 = args.lr or config["training"]["lr0"]
    device = args.device or config["model"]["device"]
    imgsz = config["training"]["imgsz"]
    data_yaml = config["dataset"]["yaml_path"]

    print("=" * 60)
    print("🚀 智能极客桌面视觉管家 - YOLOv8 训练启动")
    print("=" * 60)
    print(f"  基础模型:     {model_name}")
    print(f"  数据集配置:   {data_yaml}")
    print(f"  输入尺寸:     {imgsz}x{imgsz}")
    print(f"  训练轮数:     {epochs}")
    print(f"  批次大小:     {batch}")
    print(f"  初始学习率:   {lr0}")
    print(f"  计算设备:     {device}")
    print("=" * 60)

    # 初始化模型
    if args.pretrained:
        print(f"\n📦 加载预训练权重: {args.pretrained}")
        model = YOLO(args.pretrained)
    elif args.resume:
        # 查找最近的训练输出
        runs_dir = Path("runs/detect/train")
        if runs_dir.exists():
            latest = max(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime)
            weights = latest / "weights" / "last.pt"
            if weights.exists():
                print(f"\n📦 从断点恢复: {weights}")
                model = YOLO(str(weights))
            else:
                print("⚠️  未找到断点权重，从头开始训练")
                model = YOLO(f"{model_name}.pt")
        else:
            model = YOLO(f"{model_name}.pt")
    else:
        model = YOLO(f"{model_name}.pt")

    # 训练
    print("\n🔥 开始训练...\n")
    try:
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            lr0=lr0,
            lrf=config["training"]["lrf"],
            momentum=config["training"]["momentum"],
            weight_decay=config["training"]["weight_decay"],
            warmup_epochs=config["training"]["warmup_epochs"],
            # 数据增强参数
            hsv_h=config["training"]["augment"]["hsv_h"],
            hsv_s=config["training"]["augment"]["hsv_s"],
            hsv_v=config["training"]["augment"]["hsv_v"],
            degrees=config["training"]["augment"]["degrees"],
            translate=config["training"]["augment"]["translate"],
            scale=config["training"]["augment"]["scale"],
            shear=config["training"]["augment"]["shear"],
            perspective=config["training"]["augment"]["perspective"],
            flipud=config["training"]["augment"]["flipud"],
            fliplr=config["training"]["augment"]["fliplr"],
            mosaic=config["training"]["augment"]["mosaic"],
            mixup=config["training"]["augment"]["mixup"],
            device=device,
            resume=args.resume,
            # 保存最佳模型
            save=True,
            save_period=10,
            val=True,
            plots=True,
        )

        # 导出最佳权重到项目 models/ 目录
        best_src = Path(results.save_dir) / "weights" / "best.pt"
        best_dst = Path(config["model"]["weights_path"])
        best_dst.parent.mkdir(parents=True, exist_ok=True)

        if best_src.exists():
            import shutil
            shutil.copy(best_src, best_dst)
            print(f"\n✅ 最佳模型已保存至: {best_dst}")

        print("\n🎉 训练完成！")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        raise


if __name__ == "__main__":
    main()
