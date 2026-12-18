"""
Phase 6 Integrated Two-Stage Vehicle Inspection Service.

Orchestrates singleton Model 1 (4-class component detector) + safe battery crop extraction
+ Model 2 (1-class terminal corrosion detector) for FastAPI endpoints.
"""

import io
import logging
from typing import Any, Dict, List, Optional
import uuid
from PIL import Image

from backend.app.core.config import settings
from backend.app.schemas.component_detection import (
    BoundingBoxNormalized,
    BoundingBoxPixels,
    ImageDimensions,
)
from backend.app.schemas.vehicle_inspection import (
    BatteryCropMetadata,
    DetectedDefectItem,
    InferenceStatusInfo,
    InspectedComponentItem,
    InspectionSummary,
    VehicleInspectionResponse,
)
from ml.inference.stage5_battery_pipeline import Stage5BatteryInspectionPipeline
from ml.models.base_model import ModelWeightsNotFoundError

logger = logging.getLogger(__name__)


class VehicleInspectionService:
    """Singleton service executing integrated Stage 4 + Stage 5 vehicle diagnosis."""

    def __init__(self):
        self._pipeline: Optional[Stage5BatteryInspectionPipeline] = None

    @property
    def pipeline(self) -> Stage5BatteryInspectionPipeline:
        """Lazy singleton initializer so Model 1 and Model 2 weights load once."""
        if self._pipeline is None:
            self._pipeline = Stage5BatteryInspectionPipeline(
                component_weights_path=settings.COMPONENT_MODEL_WEIGHTS,
                defect_weights_path=settings.BATTERY_DEFECT_MODEL_WEIGHTS,
                component_conf=settings.COMPONENT_CONFIDENCE_THRESHOLD,
                defect_conf=settings.BATTERY_DEFECT_CONFIDENCE_THRESHOLD,
                component_iou=settings.IOU_THRESHOLD,
                defect_iou=settings.BATTERY_DEFECT_IOU_THRESHOLD,
                defect_imgsz=settings.BATTERY_DEFECT_IMGSZ,
                device=settings.DEVICE,
            )
        return self._pipeline

    def get_status(self) -> Dict[str, Any]:
        """Returns safe model readiness and operating config without exposing filesystem paths."""
        pipe_status = self.pipeline.get_status()
        comp_loaded = bool(pipe_status.get("component_detector_ready", False))
        def_loaded = bool(pipe_status.get("defect_detector_ready", False))
        return {
            "ready": comp_loaded and def_loaded,
            "component_detector": {
                "model_name": settings.COMPONENT_MODEL_NAME,
                "version": settings.COMPONENT_MODEL_VERSION,
                "loaded": comp_loaded,
                "weights_exist_on_disk": settings.COMPONENT_MODEL_WEIGHTS.exists(),
                "classes": {str(k): v for k, v in pipe_status.get("component_classes", {}).items()},
                "default_confidence": settings.COMPONENT_CONFIDENCE_THRESHOLD,
            },
            "battery_defect_detector": {
                "model_name": settings.BATTERY_DEFECT_MODEL_NAME,
                "version": settings.BATTERY_DEFECT_MODEL_VERSION,
                "loaded": def_loaded,
                "weights_exist_on_disk": settings.BATTERY_DEFECT_MODEL_WEIGHTS.exists(),
                "classes": {str(k): v for k, v in pipe_status.get("defect_classes", {}).items()},
                "operating_config": {
                    "confidence_threshold": settings.BATTERY_DEFECT_CONFIDENCE_THRESHOLD,
                    "iou_threshold": settings.BATTERY_DEFECT_IOU_THRESHOLD,
                    "imgsz": settings.BATTERY_DEFECT_IMGSZ,
                },
            },
            "device": str(getattr(self.pipeline.component_detector, "device", "cpu")),
        }

    def inspect_vehicle_image(
        self,
        image_bytes: bytes,
        component_confidence_override: Optional[float] = None,
        defect_confidence_override: Optional[float] = None,
    ) -> VehicleInspectionResponse:
        """Validates image bytes, verifies both models, and runs integrated Model 1 -> Model 2 diagnosis."""
        # 1. Decode and verify image integrity and non-zero dimensions
        try:
            with Image.open(io.BytesIO(image_bytes)) as verified:
                verified.verify()
            with Image.open(io.BytesIO(image_bytes)) as opened:
                image_format = opened.format or "JPEG"
                rgb_image = opened.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

        img_w, img_h = rgb_image.size
        if img_w <= 0 or img_h <= 0:
            raise ValueError(f"Invalid image dimensions: {img_w}x{img_h}")

        # 2. Enforce loaded checkpoints (never return mock detections)
        pipe = self.pipeline
        if not getattr(pipe.component_detector, "is_loaded", False):
            raise ModelWeightsNotFoundError("Model 1 component detector weights are not loaded or unavailable.")
        if not getattr(pipe.defect_detector, "is_loaded", False):
            raise ModelWeightsNotFoundError("Model 2 battery defect detector weights are not loaded or unavailable.")

        # 3. Execute integrated pipeline
        comp_conf = (
            settings.COMPONENT_CONFIDENCE_THRESHOLD
            if component_confidence_override is None
            else float(component_confidence_override)
        )
        def_conf = (
            settings.BATTERY_DEFECT_CONFIDENCE_THRESHOLD
            if defect_confidence_override is None
            else float(defect_confidence_override)
        )

        raw = pipe.inspect(rgb_image, component_conf=comp_conf, defect_conf=def_conf)

        component_counts: Dict[str, int] = {}
        components: List[InspectedComponentItem] = []
        for comp in raw.get("components", []):
            cname = str(comp["name"])
            component_counts[cname] = component_counts.get(cname, 0) + 1
            crop_meta = BatteryCropMetadata(**comp["battery_crop"]) if comp.get("battery_crop") else None
            nested_defects = [
                DetectedDefectItem(
                    defect_id=str(d["defect_id"]),
                    battery_component_id=str(d["battery_component_id"]),
                    class_id=int(d["class_id"]),
                    name=str(d["name"]),
                    confidence=float(d["confidence"]),
                    bbox=[float(v) for v in d["bbox"]],
                    crop_bbox=[float(v) for v in d.get("crop_bounding_box", [])],
                    box_normalized=BoundingBoxNormalized(**d["box_normalized"]),
                )
                for d in comp.get("defects", [])
            ]
            components.append(
                InspectedComponentItem(
                    component_id=str(comp["component_id"]),
                    class_id=int(comp["class_id"]),
                    name=cname,
                    confidence=float(comp["confidence"]),
                    bbox=[float(v) for v in comp["bbox"]],
                    box_pixels=BoundingBoxPixels(**comp["box_pixels"]),
                    box_normalized=BoundingBoxNormalized(**comp["box_normalized"]),
                    battery_crop=crop_meta,
                    defects=nested_defects,
                )
            )

        battery_crops = [BatteryCropMetadata(**c) for c in raw.get("battery_crops", [])]
        defect_counts: Dict[str, int] = {}
        visible_defects: List[DetectedDefectItem] = []
        for d in raw.get("visible_defects", []):
            dname = str(d["name"])
            defect_counts[dname] = defect_counts.get(dname, 0) + 1
            visible_defects.append(
                DetectedDefectItem(
                    defect_id=str(d["defect_id"]),
                    battery_component_id=str(d["battery_component_id"]),
                    class_id=int(d["class_id"]),
                    name=dname,
                    confidence=float(d["confidence"]),
                    bbox=[float(v) for v in d["bbox"]],
                    crop_bbox=[float(v) for v in d.get("crop_bounding_box", [])],
                    box_normalized=BoundingBoxNormalized(**d["box_normalized"]),
                )
            )

        battery_count = component_counts.get("battery", 0)
        return VehicleInspectionResponse(
            inspection_id=f"insp_{uuid.uuid4().hex[:12]}",
            status="completed",
            inference_status=InferenceStatusInfo(
                component_model_loaded=True,
                defect_model_loaded=True,
                battery_detected=bool(raw.get("component_detected", False)),
                batteries_inspected=len(battery_crops),
                corrosion_detected=len(visible_defects) > 0,
                diagnosis_status=str(raw.get("diagnosis_status", "completed")),
                inference_latency_ms=float(raw.get("inference_latency_ms", 0.0)),
                device=str(getattr(pipe.component_detector, "device", "cpu")),
                component_conf_threshold=comp_conf,
                defect_conf_threshold=def_conf,
                defect_iou_threshold=pipe.defect_iou,
                defect_imgsz=pipe.defect_imgsz,
            ),
            image=ImageDimensions(width=img_w, height=img_h, format=image_format),
            components=components,
            battery_crops=battery_crops,
            visible_defects=visible_defects,
            summary=InspectionSummary(
                total_components=len(components),
                component_counts=component_counts,
                battery_count=battery_count,
                total_defects=len(visible_defects),
                defect_counts=defect_counts,
            ),
            recommendation=str(raw.get("recommendation", "")),
            disclaimer=(
                "Prototype visual inspection only (Stage 4 components + Stage 5 terminal_corrosion on synthetic-heavy training data). "
                "Does not assess internal cell health, state-of-charge, or non-visual electrical faults."
            ),
        )


vehicle_inspection_service = VehicleInspectionService()
