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
