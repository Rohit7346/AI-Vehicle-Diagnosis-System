"""
Pydantic Schemas for Phase 6 Integrated Two-Stage Vehicle & Battery Defect Inspection API.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.app.schemas.component_detection import BoundingBoxNormalized, BoundingBoxPixels, ImageDimensions


class DetectedDefectItem(BaseModel):
    """Individual visible defect localized on a battery crop and mapped into full-image coordinates."""

    defect_id: str = Field(..., description="Unique defect detection identifier")
    battery_component_id: str = Field(..., description="Host battery component ID")
    class_id: int = Field(..., ge=0, description="Zero-indexed defect class ID (0: terminal_corrosion)")
    name: str = Field(..., description="Defect class name (e.g., terminal_corrosion)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model 2 confidence score")
    bbox: List[float] = Field(..., description="Original-image bounding box [x1, y1, x2, y2]")
    crop_bbox: List[float] = Field(default_factory=list, description="Crop-space bounding box [x1, y1, x2, y2]")
    box_normalized: BoundingBoxNormalized = Field(..., description="Original-image normalized coordinates")


class BatteryCropMetadata(BaseModel):
    """Metadata describing how a detected battery region was cropped for Model 2."""

    battery_component_id: str
    battery_index: int = Field(..., ge=0)
    battery_confidence: float = Field(..., ge=0.0, le=1.0)
    crop_bbox_in_original: List[int] = Field(..., description="[x1, y1, x2, y2] in original image pixels")
    crop_width_px: int = Field(..., gt=0)
    crop_height_px: int = Field(..., gt=0)
    output_width_px: int = Field(..., gt=0)
    output_height_px: int = Field(..., gt=0)
    upscale_factor: float = Field(..., ge=1.0)
    defect_count: int = Field(0, ge=0)


class InspectedComponentItem(BaseModel):
    """Model 1 localized vehicle component with optional Model 2 battery defect details."""

    component_id: str
    class_id: int = Field(..., ge=0, le=3)
    name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: List[float] = Field(..., description="[x1, y1, x2, y2] in original image pixels")
    box_pixels: BoundingBoxPixels
    box_normalized: BoundingBoxNormalized
    battery_crop: Optional[BatteryCropMetadata] = None
    defects: List[DetectedDefectItem] = Field(default_factory=list)


class InferenceStatusInfo(BaseModel):
    """Operational execution summary across Model 1 and Model 2."""

    component_model_loaded: bool
    defect_model_loaded: bool
    battery_detected: bool
    batteries_inspected: int = Field(0, ge=0)
    corrosion_detected: bool
    diagnosis_status: str
    inference_latency_ms: float = Field(..., ge=0.0)
    device: str
    component_conf_threshold: float
    defect_conf_threshold: float
    defect_iou_threshold: float
    defect_imgsz: int


class InspectionSummary(BaseModel):
    """Aggregate component and visible defect counts."""

    total_components: int = Field(..., ge=0)
    component_counts: Dict[str, int] = Field(default_factory=dict)
    battery_count: int = Field(..., ge=0)
    total_defects: int = Field(..., ge=0)
    defect_counts: Dict[str, int] = Field(default_factory=dict)


class VehicleInspectionResponse(BaseModel):
    """Complete structured Phase 6 integrated inspection payload."""

    inspection_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = Field("completed", description="High-level API execution status")
    inference_status: InferenceStatusInfo
    image: ImageDimensions
    components: List[InspectedComponentItem] = Field(default_factory=list)
    battery_crops: List[BatteryCropMetadata] = Field(default_factory=list)
    visible_defects: List[DetectedDefectItem] = Field(default_factory=list)
    summary: InspectionSummary
    recommendation: str
    disclaimer: str


class BatteryInspectionResponse(BaseModel):
    """Structured Stage 5 response for a separately uploaded/captured battery photo."""

    inspection_id: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = Field("completed", description="High-level API execution status")
    model_name: str
    model_version: str
    device: str
    inference_latency_ms: float = Field(..., ge=0.0)
    confidence_threshold: float
    iou_threshold: float
    imgsz: int
    image: ImageDimensions
    corrosion_detected: bool
    status_label: str
    visible_defects: List[DetectedDefectItem] = Field(default_factory=list)
    recommendation: str
    disclaimer: str

