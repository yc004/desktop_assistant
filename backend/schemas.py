"""
============================================
backend/schemas.py - Pydantic 数据模型
============================================

定义 API 请求/响应的数据结构，确保前后端类型安全通信。
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


# ============================================
# 检测结果相关
# ============================================

class DetectionItem(BaseModel):
    """单个检测框信息。"""
    class_id: int = Field(..., description="类别编号")
    class_name: str = Field(..., description="类别中文名称")
    confidence: float = Field(..., ge=0, le=1, description="置信度")
    bbox: List[float] = Field(..., description="像素坐标 [x1, y1, x2, y2]")
    bbox_norm: List[float] = Field(..., description="归一化坐标 [cx, cy, w, h]")
    status: str = Field("未知", description="归位状态: 已归位|未归位|未知")
    in_zone: bool = Field(False, description="是否在收纳区内")


class InventoryReport(BaseModel):
    """资产盘点报告。"""
    total_devices: int = Field(..., description="检测到的设备总数")
    unique_classes: int = Field(..., description="出现的品类数")
    by_class: Dict[str, int] = Field(..., description="分类计数")
    compliance_rate: float = Field(..., ge=0, le=1, description="归位率")
    placed_count: int = Field(..., description="已归位数量")
    unplaced_count: int = Field(..., description="未归位数量")
    unknown_count: int = Field(0, description="未知状态数量")
    unplaced: List[DetectionItem] = Field(default_factory=list)
    placed: List[DetectionItem] = Field(default_factory=list)
    details: List[DetectionItem] = Field(default_factory=list)


class DetectResponse(BaseModel):
    """检测接口响应。"""
    success: bool = True
    message: str = "检测完成"
    report: InventoryReport
    image_base64: Optional[str] = Field(None, description="带检测框的Base64图像")
    process_time_ms: float = Field(0, description="推理耗时(毫秒)")


class ModelInfo(BaseModel):
    """模型信息。"""
    model_name: str
    input_size: List[int]
    conf_threshold: float
    iou_threshold: float
    device: str
    num_classes: int
    classes: Dict[int, str]


# ============================================
# 健康检查
# ============================================

class HealthResponse(BaseModel):
    """服务健康状态。"""
    status: str = "ok"
    model_loaded: bool = True
    model_info: ModelInfo


# ============================================
# 错误响应
# ============================================

class ErrorResponse(BaseModel):
    """统一错误响应。"""
    success: bool = False
    message: str
    detail: Optional[str] = None
