"""
Stage 5 Two-Stage Modular Battery Inspection Pipeline.

Stage 1 (Model 1): Run existing Stage 4.1 YOLOv8n component detector to locate the battery.
Stage 2 (Crop)   : Safely crop battery region with bounded padding and adequate resolution.
Stage 3 (Model 2): Run Stage 5 Battery Defect Detector (when weights are present).

Strictly never fabricates predictions when Model 2 weights are missing.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference.predict_stage5_battery_defects import (
    BatteryDefectDetector,
    DEFAULT_STAGE5_CONF,
    DEFAULT_STAGE5_IMGSZ,
    DEFAULT_STAGE5_IOU,
    DEFAULT_STAGE5_WEIGHTS,
    DEFECT_RECOMMENDATIONS,
    load_pil_rgb,
)
from ml.models.component_detector import ComponentDetector

DEFAULT_STAGE4_WEIGHTS = Path("runs/detect/stage4_1_yolov8n_cpu/weights/best.pt")

logger = logging.getLogger(__name__)


def clamp_and_pad_bbox(
    bbox: List[float],
    image_width: int,
    image_height: int,
    padding_ratio: float = 0.08,
) -> Tuple[int, int, int, int]:
    """Clamps an [x1, y1, x2, y2] bounding box to image bounds with optional fractional padding."""
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid bbox or image dimensions: bbox={bbox}, size=({image_width}, {image_height})")

    x1, y1, x2, y2 = [float(v) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Degenerate bounding box coordinates: {bbox}")

    bw = x2 - x1
    bh = y2 - y1
    pad_x = bw * max(0.0, padding_ratio)
    pad_y = bh * max(0.0, padding_ratio)

    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(image_width, int(round(x2 + pad_x)))
    cy2 = min(image_height, int(round(y2 + pad_y)))

    if cx2 <= cx1 or cy2 <= cy1:
        raise ValueError(f"Clamped crop has zero area: ({cx1}, {cy1}, {cx2}, {cy2})")
    return cx1, cy1, cx2, cy2


def crop_battery_region(
    image: Image.Image,
    bbox: List[float],
    padding_ratio: float = 0.08,
    min_crop_short_side: int = 128,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Crops the battery ROI cleanly while preserving original resolution (or gently upscaling
    very small crops so fine terminal corrosion remains legible).
    """
    w, h = image.size
    cx1, cy1, cx2, cy2 = clamp_and_pad_bbox(bbox, w, h, padding_ratio=padding_ratio)
    crop = image.crop((cx1, cy1, cx2, cy2))
    crop_w, crop_h = crop.size
    scale_factor = 1.0

    short_side = min(crop_w, crop_h)
    if short_side < min_crop_short_side and short_side > 0:
        scale_factor = min_crop_short_side / float(short_side)
        new_w = max(1, int(round(crop_w * scale_factor)))
        new_h = max(1, int(round(crop_h * scale_factor)))
        crop = crop.resize((new_w, new_h), Image.Resampling.BICUBIC)

    metadata = {
        "crop_bbox_in_original": [cx1, cy1, cx2, cy2],
        "crop_width_px": crop_w,
        "crop_height_px": crop_h,
        "output_width_px": crop.size[0],
        "output_height_px": crop.size[1],
        "upscale_factor": round(scale_factor, 4),
    }
    return crop, metadata


def map_crop_box_to_original(
    crop_box: List[float],
    crop_meta: Dict[str, Any],
) -> List[float]:
    """Maps crop-space [x1, y1, x2, y2] back into full-image pixel coordinates."""
    ox1, oy1, _, _ = crop_meta["crop_bbox_in_original"]
    scale = float(crop_meta.get("upscale_factor", 1.0)) or 1.0
    dx1, dy1, dx2, dy2 = [float(v) for v in crop_box]
    return [
        round(ox1 + dx1 / scale, 2),
        round(oy1 + dy1 / scale, 2),
        round(ox1 + dx2 / scale, 2),
        round(oy1 + dy2 / scale, 2),
    ]


class Stage5BatteryInspectionPipeline:
    """Two-stage component localization + multi-battery defect detection pipeline."""

    def __init__(
        self,
        component_detector: Optional[Any] = None,
        defect_detector: Optional[Any] = None,
        component_weights_path: Union[str, Path] = DEFAULT_STAGE4_WEIGHTS,
        defect_weights_path: Union[str, Path] = DEFAULT_STAGE5_WEIGHTS,
        component_conf: float = 0.25,
        defect_conf: float = DEFAULT_STAGE5_CONF,
        component_iou: float = 0.45,
        defect_iou: float = DEFAULT_STAGE5_IOU,
        defect_imgsz: int = DEFAULT_STAGE5_IMGSZ,
        device: str = "auto",
        padding_ratio: float = 0.08,
        min_crop_short_side: int = 128,
    ):
        self.component_conf = float(component_conf)
        self.defect_conf = float(defect_conf)
        self.component_iou = float(component_iou)
        self.defect_iou = float(defect_iou)
        self.defect_imgsz = int(defect_imgsz)
        self.padding_ratio = float(padding_ratio)
        self.min_crop_short_side = int(min_crop_short_side)

        self.component_detector = (
            component_detector
            if component_detector is not None
            else ComponentDetector(
                weights_path=component_weights_path,
                confidence_threshold=self.component_conf,
                iou_threshold=self.component_iou,
                device=device,
            )
        )
        self.defect_detector = (
            defect_detector
            if defect_detector is not None
            else BatteryDefectDetector(
                weights_path=defect_weights_path,
                confidence_threshold=self.defect_conf,
                iou_threshold=self.defect_iou,
                imgsz=self.defect_imgsz,
                device=device,
            )
        )

    def get_status(self) -> Dict[str, Any]:
        """Reports Model 1 and Model 2 readiness cleanly without exposing internal paths."""
        return {
            "component_detector_ready": bool(getattr(self.component_detector, "is_loaded", False)),
            "defect_detector_ready": bool(getattr(self.defect_detector, "is_loaded", False)),
            "component_classes": dict(getattr(self.component_detector, "class_names", {}) or {}),
            "defect_classes": dict(getattr(self.defect_detector, "class_names", {}) or {}),
            "operating_config": {
                "component_conf": self.component_conf,
                "defect_conf": self.defect_conf,
                "defect_iou": self.defect_iou,
                "defect_imgsz": self.defect_imgsz,
            },
        }

    def inspect(
        self,
        image_source: Union[str, Path, np.ndarray, Image.Image],
        component_conf: Optional[float] = None,
        defect_conf: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Executes Model 1 -> All-Battery Crops -> Model 2 pipeline and returns structured dict."""
        t_start = time.perf_counter()
        rgb = load_pil_rgb(image_source)
        img_w, img_h = rgb.size
        comp_thresh = self.component_conf if component_conf is None else float(component_conf)
        def_thresh = self.defect_conf if defect_conf is None else float(defect_conf)
        defect_ready = bool(getattr(self.defect_detector, "is_loaded", False))

        if not getattr(self.component_detector, "is_loaded", False):
            return {
                "image": {"width": img_w, "height": img_h},
                "components": [],
                "battery_crops": [],
                "component": "battery",
                "component_detected": False,
                "component_confidence": 0.0,
                "component_bounding_box": [],
                "crop_metadata": None,
                "visible_defects": [],
                "defect_model_ready": defect_ready,
                "diagnosis_status": "component_model_unavailable",
                "recommendation": "Component detector weights are unavailable; cannot localize components.",
                "inference_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        raw_components = self.component_detector.predict(rgb, confidence=comp_thresh)

        formatted_components: List[Dict[str, Any]] = []
        battery_entries: List[Dict[str, Any]] = []
        for idx, c in enumerate(raw_components):
            name = str(c.get("class_name") or c.get("label") or f"class_{c.get('class_id', 0)}")
            cid = str(c.get("component_id") or f"comp_{idx + 1}")
            bbox = [round(float(v), 2) for v in c.get("bbox", [])]
            conf = round(float(c.get("confidence", 0.0)), 4)
            bx1, by1, bx2, by2 = bbox if len(bbox) == 4 else (0.0, 0.0, 0.0, 0.0)
            entry: Dict[str, Any] = {
                "component_id": cid,
                "class_id": int(c.get("class_id", 0)),
                "name": name,
                "confidence": conf,
                "bbox": bbox,
                "box_pixels": {
                    "x_min": int(round(bx1)),
                    "y_min": int(round(by1)),
                    "x_max": int(round(bx2)),
                    "y_max": int(round(by2)),
                },
                "box_normalized": {
                    "x_min": round(max(0.0, min(1.0, bx1 / img_w)), 4) if img_w else 0.0,
                    "y_min": round(max(0.0, min(1.0, by1 / img_h)), 4) if img_h else 0.0,
                    "x_max": round(max(0.0, min(1.0, bx2 / img_w)), 4) if img_w else 0.0,
                    "y_max": round(max(0.0, min(1.0, by2 / img_h)), 4) if img_h else 0.0,
                },
                "battery_crop": None,
                "defects": [],
            }
            formatted_components.append(entry)
            if name.lower() == "battery" and conf >= comp_thresh and len(bbox) == 4:
                battery_entries.append(entry)

        battery_entries.sort(key=lambda d: float(d["confidence"]), reverse=True)

        if not battery_entries:
            return {
                "image": {"width": img_w, "height": img_h},
                "components": formatted_components,
                "battery_crops": [],
                "component": "battery",
                "component_detected": False,
                "component_confidence": 0.0,
                "component_bounding_box": [],
                "crop_metadata": None,
                "visible_defects": [],
                "defect_model_ready": defect_ready,
                "diagnosis_status": "battery_not_detected",
                "recommendation": "No vehicle battery detected above confidence threshold; capture a clearer engine-bay view showing the battery.",
                "inference_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        primary_battery = battery_entries[0]
        battery_crops: List[Dict[str, Any]] = []
        all_defects: List[Dict[str, Any]] = []
        recs: List[str] = []

        for bat_idx, bat_entry in enumerate(battery_entries):
            crop_img, crop_meta = crop_battery_region(
                rgb,
                bat_entry["bbox"],
                padding_ratio=self.padding_ratio,
                min_crop_short_side=self.min_crop_short_side,
            )
            crop_info = {
                "battery_component_id": bat_entry["component_id"],
                "battery_index": bat_idx,
                "battery_confidence": bat_entry["confidence"],
                **crop_meta,
                "defect_count": 0,
            }
            bat_entry["battery_crop"] = crop_info

            if defect_ready:
                raw_defects = self.defect_detector.predict(crop_img, confidence=def_thresh)
                for def_idx, d in enumerate(raw_defects):
                    conf_score = round(float(d.get("confidence", 0.0)), 4)
                    if conf_score < def_thresh:
                        continue
                    cls_name = str(d.get("class", "terminal_corrosion"))
                    cls_id = int(d.get("class_id", 0))
                    crop_box = [round(float(v), 2) for v in d.get("bounding_box", [])]
                    full_box = map_crop_box_to_original(crop_box, crop_meta) if len(crop_box) == 4 else []
                    # Clamp mapped full-image box strictly inside original image bounds
                    if len(full_box) == 4:
                        fx1 = round(max(0.0, min(float(img_w), full_box[0])), 2)
                        fy1 = round(max(0.0, min(float(img_h), full_box[1])), 2)
                        fx2 = round(max(0.0, min(float(img_w), full_box[2])), 2)
                        fy2 = round(max(0.0, min(float(img_h), full_box[3])), 2)
                        full_box = [fx1, fy1, fx2, fy2]
                        norm_box = {
                            "x_min": round(fx1 / img_w, 4) if img_w else 0.0,
                            "y_min": round(fy1 / img_h, 4) if img_h else 0.0,
                            "x_max": round(fx2 / img_w, 4) if img_w else 0.0,
                            "y_max": round(fy2 / img_h, 4) if img_h else 0.0,
                        }
                    else:
                        norm_box = {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0}

                    defect_record = {
                        "defect_id": f"{bat_entry['component_id']}_def_{def_idx + 1}",
                        "battery_component_id": bat_entry["component_id"],
                        "class_id": cls_id,
                        "class": cls_name,
                        "name": cls_name,
                        "confidence": conf_score,
                        "bbox": full_box,
                        "bounding_box": full_box,
                        "crop_bounding_box": crop_box,
                        "box_normalized": norm_box,
                    }
                    bat_entry["defects"].append(defect_record)
                    all_defects.append(defect_record)
                    rec_text = DEFECT_RECOMMENDATIONS.get(cls_name)
                    if rec_text and rec_text not in recs:
                        recs.append(rec_text)

                crop_info["defect_count"] = len(bat_entry["defects"])
            battery_crops.append(crop_info)

        if not defect_ready:
            return {
                "image": {"width": img_w, "height": img_h},
                "components": formatted_components,
                "battery_crops": battery_crops,
                "component": "battery",
                "component_detected": True,
                "component_confidence": primary_battery["confidence"],
                "component_bounding_box": primary_battery["bbox"],
                "crop_metadata": battery_crops[0],
                "visible_defects": [],
                "defect_model_ready": False,
                "diagnosis_status": "awaiting_defect_model_weights",
                "recommendation": "Inspect the battery terminals visually (Stage 5 defect model weights are unavailable).",
                "inference_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        all_defects.sort(key=lambda d: float(d["confidence"]), reverse=True)
        if all_defects:
            status = "visual_inspection_required"
            recommendation = (
                "Visible terminal corrosion detected. "
                + (" ".join(recs) if recs else "Inspect and clean battery terminals and cable clamps.")
            )
        else:
            status = "no_visible_defect_detected"
            recommendation = (
                "No visible terminal corrosion detected across inspected battery crop(s). "
                "This visual check does not measure internal battery voltage, cranking health, or hidden faults."
            )

        return {
            "image": {"width": img_w, "height": img_h},
            "components": formatted_components,
            "battery_crops": battery_crops,
            "component": "battery",
            "component_detected": True,
            "component_confidence": primary_battery["confidence"],
            "component_bounding_box": primary_battery["bbox"],
            "crop_metadata": battery_crops[0],
            "visible_defects": all_defects,
            "defect_model_ready": True,
            "diagnosis_status": status,
            "recommendation": recommendation,
            "inference_latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 5 Two-Stage Battery Defect Pipeline")
    parser.add_argument("image", type=Path, help="Input vehicle engine-bay image path")
    parser.add_argument("--component-weights", type=Path, default=DEFAULT_STAGE4_WEIGHTS)
    parser.add_argument("--defect-weights", type=Path, default=DEFAULT_STAGE5_WEIGHTS)
    parser.add_argument("--component-conf", type=float, default=0.25)
    parser.add_argument("--defect-conf", type=float, default=DEFAULT_STAGE5_CONF)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    pipeline = Stage5BatteryInspectionPipeline(
        component_weights_path=args.component_weights,
        defect_weights_path=args.defect_weights,
        component_conf=args.component_conf,
        defect_conf=args.defect_conf,
        device=args.device,
    )
    print(json.dumps(pipeline.inspect(args.image), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
