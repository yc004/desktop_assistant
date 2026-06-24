"""
============================================
backend/routes.py - API 路由定义
============================================

路由清单:
  GET  /health              - 服务健康检查
  GET  /model/info          - 模型信息
  POST /detect              - 上传图片并检测（JSON + Base64）
  POST /detect/upload       - 上传图片并检测（multipart/form-data）
"""

import time
import base64
import io
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

from backend.schemas import (
    DetectResponse,
    InventoryReport,
    ModelInfo,
    HealthResponse,
    ErrorResponse,
    DetectionItem,
)
from src.detect import Detector
from src.postprocess import generate_report
from src.utils import draw_detections

# ============================================
# 全局实例（由 main.py 注入）
# ============================================
detector: Optional[Detector] = None


def set_detector(det: Detector):
    """由 main.py 在启动时调用，注入检测器实例。"""
    global detector
    detector = det


# ============================================
# 路由定义
# ============================================

router = APIRouter(prefix="/api/v1", tags=["数字桌面视觉管家"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """服务健康检查。"""
    if detector is None:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                success=False,
                message="模型未加载",
                detail="检测器尚未初始化"
            ).model_dump()
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_info=ModelInfo(**detector.get_model_info()),
    )


@router.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """获取当前加载的模型信息。"""
    if detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")
    return ModelInfo(**detector.get_model_info())


@router.post("/detect", response_model=DetectResponse)
async def detect_image_json(payload: dict):
    """
    通过 JSON Base64 上传图像并执行检测。

    Request body:
        {
            "image": "<base64_encoded_image>",
            "draw_boxes": true,       // 可选：是否绘制检测框
        }
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 解析 Base64 图像
    img_b64 = payload.get("image", "")
    if not img_b64:
        raise HTTPException(status_code=400, detail="缺少 image 字段")

    # 去掉可能存在的 data:image 前缀
    if "," in img_b64 and img_b64.startswith("data:"):
        img_b64 = img_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(img_b64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Base64 解码失败: {e}")

    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解码图像")

    # 推理计时
    t0 = time.perf_counter()
    detections = detector.detect(image)
    t1 = time.perf_counter()

    # 后处理 & 报表
    report_data = generate_report(detections)
    # 转换 DetectionItem
    details = [DetectionItem(**d) for d in report_data["details"]]
    unplaced = [DetectionItem(**d) for d in report_data["unplaced"]]
    placed = [DetectionItem(**d) for d in report_data["placed"]]
    report = InventoryReport(
        total_devices=report_data["total_devices"],
        unique_classes=report_data["unique_classes"],
        by_class=report_data["by_class"],
        compliance_rate=report_data["compliance_rate"],
        placed_count=report_data["placed_count"],
        unplaced_count=report_data["unplaced_count"],
        unknown_count=report_data["unknown_count"],
        unplaced=unplaced,
        placed=placed,
        details=details,
    )

    # 可视化（可选）
    draw_boxes = payload.get("draw_boxes", True)
    img_base64 = None
    if draw_boxes:
        rendered = draw_detections(image, detections, detector.class_names)
        _, buffer = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_base64 = base64.b64encode(buffer).decode("utf-8")

    process_time = (t1 - t0) * 1000  # ms

    return DetectResponse(
        success=True,
        message=f"检测到 {report.total_devices} 个设备",
        report=report,
        image_base64=img_base64,
        process_time_ms=round(process_time, 2),
    )


@router.post("/detect/upload", response_model=DetectResponse)
async def detect_image_upload(
    file: UploadFile = File(..., description="上传的图像文件"),
    draw_boxes: bool = True,
):
    """
    通过 multipart/form-data 上传图像并执行检测。
    支持格式: JPG, PNG, BMP, WEBP
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 校验文件类型
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {file.content_type}")

    contents = await file.read()

    # 文件大小检查
    max_size = 20 * 1024 * 1024  # 20MB
    if len(contents) > max_size:
        raise HTTPException(status_code=413, detail="文件大小超过 20MB 限制")

    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="无法解码图像")

    # 推理
    t0 = time.perf_counter()
    detections = detector.detect(image)
    t1 = time.perf_counter()

    # 后处理
    report_data = generate_report(detections)
    details = [DetectionItem(**d) for d in report_data["details"]]
    unplaced = [DetectionItem(**d) for d in report_data["unplaced"]]
    placed = [DetectionItem(**d) for d in report_data["placed"]]
    report = InventoryReport(
        total_devices=report_data["total_devices"],
        unique_classes=report_data["unique_classes"],
        by_class=report_data["by_class"],
        compliance_rate=report_data["compliance_rate"],
        placed_count=report_data["placed_count"],
        unplaced_count=report_data["unplaced_count"],
        unknown_count=report_data["unknown_count"],
        unplaced=unplaced,
        placed=placed,
        details=details,
    )

    img_base64 = None
    if draw_boxes:
        rendered = draw_detections(image, detections, detector.class_names)
        _, buffer = cv2.imencode(".jpg", rendered, [cv2.IMWRITE_JPEG_QUALITY, 90])
        img_base64 = base64.b64encode(buffer).decode("utf-8")

    process_time = (t1 - t0) * 1000

    return DetectResponse(
        success=True,
        message=f"检测到 {report.total_devices} 个设备",
        report=report,
        image_base64=img_base64,
        process_time_ms=round(process_time, 2),
    )


# ============================================
# LAN 局域网信息（手机扫码拍照用）
# ============================================

@router.get("/lan-info")
async def get_lan_info():
    """
    返回当前服务器的局域网 IP 和手机端访问地址。
    手机连接同一 WiFi，打开 mobile_url 或扫码即可拍照上传。
    """
    import socket
    import subprocess

    lan_ip = "127.0.0.1"
    try:
        if subprocess.os.name == "posix":
            import fcntl, struct
            for iface in [b"en0", b"eth0", b"wlan0", b"en1"]:
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    ip = socket.inet_ntoa(
                        fcntl.ioctl(s.fileno(), 0xC0206921, struct.pack("256s", iface[:15]))[20:24]
                    )
                    if ip.startswith("192.168.") or ip.startswith("10.") or ip.startswith("172.16."):
                        lan_ip = ip
                        break
                except Exception:
                    continue
        if lan_ip == "127.0.0.1":
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.settimeout(1)
                s.connect(("8.8.8.8", 80))
                lan_ip = s.getsockname()[0]
                s.close()
            except Exception:
                pass
    except Exception:
        pass

    port = 8765
    mobile_url = f"http://{lan_ip}:{port}/mobile.html"
    desktop_url = f"http://{lan_ip}:{port}/"

    return {
        "lan_ip": lan_ip,
        "port": port,
        "desktop_url": desktop_url,
        "mobile_url": mobile_url,
        "qr_code_url": f"https://api.qrserver.com/v1/create-qr-code/?size=250x250&data={mobile_url}",
        "tip": "手机连接同一 WiFi 后，扫码或输入 mobile_url 即可拍照上传",
    }


# ============================================
# WebSocket 实时检测
# ============================================

from fastapi import WebSocket, WebSocketDisconnect
import json
import asyncio

router_ws = APIRouter()


@router_ws.websocket("/ws/detect")
async def websocket_detect(websocket: WebSocket):
    """
    WebSocket 实时检测端点。

    客户端发送: 二进制 JPEG 帧 (bytes)
    服务端返回: JSON
      {
        "detections": [...],
        "count": 3,
        "process_ms": 12.5,
        "frame_w": 640,
        "frame_h": 480
      }

    帧率控制: 客户端应控制发送频率（推荐 5-15 fps）
    """
    await websocket.accept()
    print(f"🔗 WebSocket 实时检测已连接")

    if detector is None:
        await websocket.send_json({"error": "模型未加载"})
        await websocket.close()
        return

    try:
        while True:
            # 接收二进制 JPEG 帧
            data = await websocket.receive_bytes()

            if len(data) == 0:
                continue

            # 解码图像
            nparr = np.frombuffer(data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if image is None:
                await websocket.send_json({"error": "无法解码图像"})
                continue

            # 推理计时
            t0 = time.perf_counter()
            detections = detector.detect(image)
            t1 = time.perf_counter()

            # 仅返回检测数据，不含图像（减少带宽）
            await websocket.send_json({
                "detections": detections,
                "count": len(detections),
                "process_ms": round((t1 - t0) * 1000, 2),
                "frame_w": image.shape[1],
                "frame_h": image.shape[0],
            })

    except WebSocketDisconnect:
        print(f"🔌 WebSocket 已断开")
    except Exception as e:
        print(f"⚠️ WebSocket 错误: {e}")
        try:
            await websocket.close()
        except Exception:
            pass


# ============================================
# 物品管理 CRUD API
# ============================================

import yaml as _yaml
from pydantic import BaseModel


class ItemCreate(BaseModel):
    name: str
    category: str = "数码外设"   # 数码外设 / 数码配件 / 摄影器材


class ItemUpdate(BaseModel):
    name: str
    category: str


def _get_config_paths():
    """获取两个配置文件路径。"""
    project_root = Path(__file__).resolve().parent.parent
    return (
        project_root / "config" / "settings.yaml",
        project_root / "data" / "dataset.yaml",
    )


def _load_items():
    """从配置文件读取当前物品列表。"""
    settings_path, _ = _get_config_paths()
    with open(settings_path, "r", encoding="utf-8") as f:
        config = _yaml.safe_load(f)
    classes = config.get("classes", {})
    items = []
    # 解析分类标记（从 YAML 注释推断）
    cat_ranges = {
        "数码外设": range(0, 8),
        "数码配件": range(8, 12),
        "摄影器材": range(12, 20),
    }
    for cls_id_str, name in sorted(classes.items(), key=lambda x: int(x[0])):
        cls_id = int(cls_id_str)
        cat = "其他"
        for cname, crange in cat_ranges.items():
            if cls_id in crange:
                cat = cname
                break
        items.append({"id": cls_id, "name": name, "category": cat})
    return items, config


def _save_items(items: list):
    """将物品列表写回配置文件。"""
    settings_path, dataset_path = _get_config_paths()

    # 读取原始 settings.yaml
    with open(settings_path, "r", encoding="utf-8") as f:
        config = _yaml.safe_load(f)

    # 更新 classes
    config["classes"] = {str(i): item["name"] for i, item in enumerate(items)}

    # 写回 settings.yaml（保留注释和结构）
    with open(settings_path, "w", encoding="utf-8") as f:
        f.write("# ============================================\n")
        f.write("# 智能极客桌面视觉管家 - 全局配置\n")
        f.write("# ============================================\n\n")
        # model section
        m = config["model"]
        f.write("# --- 模型配置 ---\n")
        f.write("model:\n")
        f.write(f"  name: \"{m['name']}\"\n")
        f.write(f"  input_size: {m['input_size']}\n")
        f.write(f"  conf_threshold: {m['conf_threshold']}\n")
        f.write(f"  iou_threshold: {m['iou_threshold']}\n")
        f.write(f"  device: \"{m['device']}\"\n")
        f.write(f"  weights_path: \"{m['weights_path']}\"\n\n")
        # classes
        f.write("# --- 类别定义（共 {} 类）---\n".format(len(items)))
        f.write("classes:\n")
        for item in items:
            f.write(f"  {item['id']}: \"{item['name']}\"\n")
        f.write("\n")
        # storage_zone
        sz = config["storage_zone"]
        f.write("# --- 收纳合规判定 ---\n")
        f.write("storage_zone:\n")
        f.write("  x_center: {}\n".format(sz["x_center"]))
        f.write("  y_center: {}\n".format(sz["y_center"]))
        f.write("  width: {}\n".format(sz["width"]))
        f.write("  height: {}\n".format(sz["height"]))
        f.write("\n")
        # training
        t = config["training"]
        aug = t["augment"]
        f.write("# --- 训练配置 ---\n")
        f.write("training:\n")
        f.write(f"  epochs: {t['epochs']}\n")
        f.write(f"  batch_size: {t['batch_size']}\n")
        f.write(f"  imgsz: {t['imgsz']}\n")
        f.write(f"  lr0: {t['lr0']}\n")
        f.write(f"  lrf: {t['lrf']}\n")
        f.write(f"  momentum: {t['momentum']}\n")
        f.write(f"  weight_decay: {t['weight_decay']}\n")
        f.write(f"  warmup_epochs: {t['warmup_epochs']}\n")
        f.write("  augment:\n")
        for k, v in aug.items():
            f.write(f"    {k}: {v}\n")
        f.write("\n")
        # dataset
        ds = config["dataset"]
        f.write("# --- 数据集 ---\n")
        f.write("dataset:\n")
        for k, v in ds.items():
            f.write(f"  {k}: \"{v}\"\n")
        f.write("\n")
        # server
        srv = config["server"]
        f.write("# --- 后端服务 ---\n")
        f.write("server:\n")
        for k, v in srv.items():
            f.write(f"  {k}: {v}\n")

    # 同步更新 dataset.yaml
    with open(dataset_path, "w", encoding="utf-8") as f:
        f.write("# ============================================\n")
        f.write("# YOLOv8 数据集配置\n")
        f.write("# ============================================\n\n")
        f.write("path: .\n\n")
        f.write("train: dataset/images/train\n\n")
        f.write("val: dataset/images/val\n\n")
        f.write(f"nc: {len(items)}\n\n")
        f.write("names:\n")
        for item in items:
            eng = item["name"].replace(" ", "-").replace("（", "(").replace("）", ")")
            f.write(f"  {item['id']}: \"{eng}\"\n")

    return True


@router.get("/items")
async def list_items():
    """获取所有物品列表。"""
    items, _ = _load_items()
    return {
        "total": len(items),
        "items": items,
        "categories": ["数码外设", "数码配件", "摄影器材", "其他"],
    }


@router.post("/items")
async def create_item(item: ItemCreate):
    """添加一个新物品。"""
    items, config = _load_items()

    # 分配新 ID
    new_id = max([i["id"] for i in items], default=-1) + 1
    items.append({"id": new_id, "name": item.name, "category": item.category})

    _save_items(items)

    # 刷新检测器
    if detector:
        detector.class_names = {str(i["id"]): i["name"] for i in items}
        detector.num_classes = len(items)

    return {"success": True, "item": {"id": new_id, "name": item.name, "category": item.category}}


@router.put("/items/{item_id}")
async def update_item(item_id: int, item: ItemUpdate):
    """更新物品名称或分类。"""
    items, _ = _load_items()

    for it in items:
        if it["id"] == item_id:
            it["name"] = item.name
            it["category"] = item.category
            _save_items(items)
            if detector:
                detector.class_names = {str(i["id"]): i["name"] for i in items}
            return {"success": True, "item": it}

    raise HTTPException(status_code=404, detail=f"物品 ID={item_id} 不存在")


@router.delete("/items/{item_id}")
async def delete_item(item_id: int):
    """删除一个物品。"""
    items, _ = _load_items()

    filtered = [it for it in items if it["id"] != item_id]
    if len(filtered) == len(items):
        raise HTTPException(status_code=404, detail=f"物品 ID={item_id} 不存在")

    # 重新编号
    for i, it in enumerate(filtered):
        it["id"] = i

    _save_items(filtered)
    if detector:
        detector.class_names = {str(i["id"]): i["name"] for i in filtered}
        detector.num_classes = len(filtered)

    return {"success": True, "deleted_id": item_id, "remaining": len(filtered)}
