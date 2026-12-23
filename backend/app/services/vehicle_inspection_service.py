"""
Phase 6 Integrated Two-Stage Vehicle Inspection Service.

Orchestrates singleton Model 1 (4-class component detector) + safe battery crop extraction
+ Model 2 (1-class terminal corrosion detector) for FastAPI endpoints.
"""

import io
import logging
import time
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
    BatteryInspectionResponse,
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

    def inspect_battery_photo(
        self,
        image_bytes: bytes,
        confidence_override: Optional[float] = None,
    ) -> BatteryInspectionResponse:
        """Runs Stage 5 terminal_corrosion detection directly on a separate battery photo using singleton Model 2."""
        t_start = time.perf_counter()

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

        defect_detector = self.pipeline.defect_detector
        if not getattr(defect_detector, "is_loaded", False):
            raise ModelWeightsNotFoundError("Model 2 battery defect detector weights are not loaded or unavailable.")

        conf_thresh = (
            settings.BATTERY_DEFECT_CONFIDENCE_THRESHOLD
            if confidence_override is None
            else float(confidence_override)
        )

        raw_defects = defect_detector.predict(rgb_image, confidence=conf_thresh)
        visible_defects: List[DetectedDefectItem] = []

        for idx, d in enumerate(raw_defects):
            cls_id = int(d.get("class_id", 0))
            cls_name = str(d.get("class", "terminal_corrosion"))
            if cls_id != 0 or cls_name != "terminal_corrosion":
                continue
            conf_score = round(float(d.get("confidence", 0.0)), 4)
            if conf_score < conf_thresh:
                continue

            coords = [float(v) for v in d.get("bounding_box", [])]
            if len(coords) != 4:
                continue
            x1 = round(max(0.0, min(float(img_w), coords[0])), 2)
            y1 = round(max(0.0, min(float(img_h), coords[1])), 2)
            x2 = round(max(0.0, min(float(img_w), coords[2])), 2)
            y2 = round(max(0.0, min(float(img_h), coords[3])), 2)

            visible_defects.append(
                DetectedDefectItem(
                    defect_id=f"bat_def_{idx + 1}",
                    battery_component_id="selected_battery",
                    class_id=0,
                    name="terminal_corrosion",
                    confidence=conf_score,
                    bbox=[x1, y1, x2, y2],
                    crop_bbox=[x1, y1, x2, y2],
                    box_normalized=BoundingBoxNormalized(
                        x_min=round(x1 / img_w, 4) if img_w else 0.0,
                        y_min=round(y1 / img_h, 4) if img_h else 0.0,
                        x_max=round(x2 / img_w, 4) if img_w else 0.0,
                        y_max=round(y2 / img_h, 4) if img_h else 0.0,
                    ),
                )
            )

        visible_defects.sort(key=lambda item: item.confidence, reverse=True)
        corrosion_detected = len(visible_defects) > 0
        if corrosion_detected:
            status_label = "Suspected terminal corrosion detected."
            recommendation = (
                "Suspected terminal corrosion detected. Physically inspect battery posts and cable clamps, "
                "disconnect terminals safely before cleaning buildup, and check connections."
            )
        else:
            status_label = "No visible terminal corrosion detected."
            recommendation = (
                "No visible terminal corrosion detected in this photograph. "
                "Continue periodic visual checks; internal battery health cannot be verified visually."
            )

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return BatteryInspectionResponse(
            inspection_id=f"bat_{uuid.uuid4().hex[:12]}",
            status="completed",
            model_name=settings.BATTERY_DEFECT_MODEL_NAME,
            model_version=settings.BATTERY_DEFECT_MODEL_VERSION,
            device=str(getattr(defect_detector, "device", "cpu")),
            inference_latency_ms=latency_ms,
            confidence_threshold=conf_thresh,
            iou_threshold=float(getattr(defect_detector, "iou_threshold", settings.BATTERY_DEFECT_IOU_THRESHOLD)),
            imgsz=int(getattr(defect_detector, "imgsz", settings.BATTERY_DEFECT_IMGSZ)),
            image=ImageDimensions(width=img_w, height=img_h, format=image_format),
            corrosion_detected=corrosion_detected,
            status_label=status_label,
            visible_defects=visible_defects,
            recommendation=recommendation,
            disclaimer=(
                "Screens visible battery terminal corrosion only (class 0: terminal_corrosion). "
                "Does not classify casing damage or detect hidden internal battery faults."
            ),
        )


vehicle_inspection_service = VehicleInspectionService()
