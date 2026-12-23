"""
Stage 5 Crop-Level Battery Defect Prediction Module (Model 2).

Loads trained YOLOv8n defect weights when available and executes defect inference
on cropped battery images. Never returns hardcoded or mocked predictions.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.base_model import BaseVehicleDetector, ModelWeightsNotFoundError

BATTERY_DEFECT_CLASSES: Dict[int, str] = {
    0: "terminal_corrosion",
}

DEFECT_RECOMMENDATIONS: Dict[str, str] = {
    "terminal_corrosion": "Inspect and clean corroded battery terminals and cable clamps.",
}

DEFAULT_STAGE5_WEIGHTS = Path("runs/detect/stage5_battery_defects_yolov8n/weights/best.pt")
DEFAULT_STAGE5_CONF = 0.20
DEFAULT_STAGE5_IOU = 0.45
DEFAULT_STAGE5_IMGSZ = 640

logger = logging.getLogger(__name__)


def load_pil_rgb(image: Union[str, Path, np.ndarray, Image.Image]) -> Image.Image:
    """Validates and converts image inputs to RGB PIL Image cleanly."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.is_file():
            raise ValueError(f"Image file not found: {p}")
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                return im.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid or corrupted image file '{p}': {exc}") from exc
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[0] == 0 or image.shape[1] == 0 or image.shape[2] not in (3, 4):
            raise ValueError(f"Invalid image ndarray shape: {image.shape}")
        return Image.fromarray(image[:, :, :3].astype(np.uint8), mode="RGB")
    raise ValueError(f"Unsupported image input type: {type(image).__name__}")


class BatteryDefectDetector(BaseVehicleDetector):
    """Detects Stage 5 battery defects on battery crops using loaded checkpoint classes."""

    _cached_model = None
    _cached_weights_path: Optional[str] = None
    _cached_device: Optional[str] = None

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = DEFAULT_STAGE5_WEIGHTS,
        confidence_threshold: float = DEFAULT_STAGE5_CONF,
        iou_threshold: float = DEFAULT_STAGE5_IOU,
        imgsz: int = DEFAULT_STAGE5_IMGSZ,
        device: str = "auto",
    ):
        self.imgsz = int(imgsz)
        resolved_device = self._resolve_device(device)
        super().__init__(
            weights_path=weights_path,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=resolved_device,
        )

    @staticmethod
    def _resolve_device(requested_device: Optional[str]) -> str:
        """Resolves compute target with safe CPU fallback on workstations without CUDA."""
        try:
            import torch

            cuda_available = torch.cuda.is_available()
        except ImportError:
            cuda_available = False

        if requested_device in ("auto", None):
            return "cuda:0" if cuda_available else "cpu"
        if "cuda" in str(requested_device).lower():
            return str(requested_device) if cuda_available else "cpu"
        return "cpu"

    def _load_weights(self, weights_path: Path) -> None:
        resolved_path = weights_path.resolve() if weights_path.exists() else weights_path
        if (
            BatteryDefectDetector._cached_model is not None
            and BatteryDefectDetector._cached_weights_path == str(resolved_path)
            and BatteryDefectDetector._cached_device == self.device
        ):
            self.model = BatteryDefectDetector._cached_model
            if hasattr(self.model, "names") and self.model.names:
                self._class_names = {int(k): str(v) for k, v in self.model.names.items()}
            else:
                self._class_names = BATTERY_DEFECT_CLASSES.copy()
            return

        try:
            from ultralytics import YOLO

            loaded = YOLO(str(weights_path))
            if hasattr(loaded, "to"):
                try:
                    loaded.to(self.device)
                except Exception:
                    pass
            self.model = loaded
            BatteryDefectDetector._cached_model = loaded
            BatteryDefectDetector._cached_weights_path = str(resolved_path)
            BatteryDefectDetector._cached_device = self.device
            if hasattr(self.model, "names") and self.model.names:
                self._class_names = {int(k): str(v) for k, v in self.model.names.items()}
            else:
                self._class_names = BATTERY_DEFECT_CLASSES.copy()
        except Exception as exc:
            self.model = None
            logger.exception("Failed to load Stage 5 battery defect checkpoint '%s': %s", weights_path, exc)
            raise RuntimeError(f"Failed to load battery defect model checkpoint: {exc}") from exc

    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        confidence: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Runs defect detection on a cropped battery image; raises if weights are absent."""
        if not self.is_loaded:
            raise ModelWeightsNotFoundError(
                f"Stage 5 battery defect weights not loaded (expected at '{self.weights_path}'). "
                "Await trained Model 2 checkpoint before predicting."
            )

        rgb = load_pil_rgb(image)
        thresh = self.confidence_threshold if confidence is None else float(confidence)
        if not 0.0 <= thresh <= 1.0:
            raise ValueError(f"Confidence threshold must be in [0, 1], got {thresh}")

        try:
            # Pass PIL RGB image directly so Ultralytics handles RGB->BGR conversion consistently.
            results = self.model.predict(
                source=rgb,
                conf=thresh,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("Stage 5 defect inference failure: %s", exc)
            raise RuntimeError(f"Battery defect inference failed: {exc}") from exc

        detections: List[Dict[str, Any]] = []
        if not results or results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            conf_score = round(float(box.conf[0].item()), 4)
            if conf_score < thresh:
                continue
            coords = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            cls_name = self._class_names.get(cls_id, BATTERY_DEFECT_CLASSES.get(cls_id, f"class_{cls_id}"))
            detections.append(
                {
                    "class": cls_name,
                    "class_id": cls_id,
                    "confidence": conf_score,
                    "bounding_box": coords,
                }
            )
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5 Battery Defect Prediction on a Crop")
    parser.add_argument("image", type=Path, help="Path to cropped battery image")
    parser.add_argument("--weights", type=Path, default=DEFAULT_STAGE5_WEIGHTS)
    parser.add_argument("--conf", type=float, default=DEFAULT_STAGE5_CONF)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    detector = BatteryDefectDetector(weights_path=args.weights, confidence_threshold=args.conf, device=args.device)
    if not detector.is_loaded:
        print(
            json.dumps(
                {
                    "defect_model_ready": False,
                    "weights_path": str(args.weights),
                    "visible_defects": [],
                    "diagnosis_status": "awaiting_defect_model_weights",
                    "recommendation": "Stage 5 defect model weights are not trained yet; visual inspection required.",
                },
                indent=2,
            )
        )
        return 0

    preds = detector.predict(args.image)
    print(json.dumps({"defect_model_ready": True, "visible_defects": preds}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
