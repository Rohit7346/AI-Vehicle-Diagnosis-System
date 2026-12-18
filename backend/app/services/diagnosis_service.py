"""
Service layer encapsulating ML inference orchestration and image handling.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import sys
from PIL import Image

from backend.app.core.config import settings
from backend.app.services.vehicle_inspection_service import vehicle_inspection_service
from ml.inference.engine import DiagnosticInferenceEngine
from ml.inference.schemas import DiagnosticReport
from ml.models.base_model import ModelWeightsNotFoundError
from ml.models.component_detector import ComponentDetector


class DiagnosisService:
    """Manages ML model lifecycle and image diagnostic execution."""

    def __init__(self):
        self._engine: Optional[DiagnosticInferenceEngine] = None

    @property
    def engine(self) -> DiagnosticInferenceEngine:
        """Lazy initializer for the diagnostic engine."""
        if self._engine is None:
            self._engine = DiagnosticInferenceEngine(
                component_weights_path=settings.COMPONENT_MODEL_WEIGHTS,
                fault_weights_path=settings.FAULT_MODEL_WEIGHTS,
                device=settings.DEVICE,
                confidence_threshold=settings.CONFIDENCE_THRESHOLD,
                iou_threshold=settings.IOU_THRESHOLD,
            )
        return self._engine

    def get_system_health(self) -> Dict[str, object]:
        """Collects health and model readiness metrics without exposing internal host paths."""
        import platform

        try:
            import torch

            cuda_avail = torch.cuda.is_available()
        except ImportError:
            cuda_avail = False

        upload_path = Path(settings.UPLOAD_DIR)
        upload_path.mkdir(parents=True, exist_ok=True)
        writable = upload_path.exists() and upload_path.is_dir()

        legacy_status = self.engine.get_status()
        inspection_status = vehicle_inspection_service.get_status()
        comp_info = inspection_status["component_detector"]
        bat_def_info = inspection_status["battery_defect_detector"]

        return {
            "status": "healthy",
            "version": settings.VERSION,
            "environment": settings.ENVIRONMENT,
            "system": {
                "python_version": platform.python_version(),
                "cuda_available": cuda_avail,
                "device": ComponentDetector._resolve_device(settings.DEVICE),
                "upload_dir_writable": writable,
            },
            "models": {
                "component_detector": {
                    "loaded": comp_info["loaded"],
                    "weights_exist_on_disk": comp_info["weights_exist_on_disk"],
                    "model_name": comp_info["model_name"],
                    "version": comp_info["version"],
                    "classes": comp_info["classes"],
                },
                "battery_defect_detector": {
                    "loaded": bat_def_info["loaded"],
                    "weights_exist_on_disk": bat_def_info["weights_exist_on_disk"],
                    "model_name": bat_def_info["model_name"],
                    "version": bat_def_info["version"],
                    "classes": bat_def_info["classes"],
                    "operating_config": bat_def_info["operating_config"],
                },
                "fault_detector": {
                    "loaded": legacy_status["fault_detector"]["loaded"],
                    "weights_exist_on_disk": legacy_status["fault_detector"]["weights_exist_on_disk"],
                },
                "device": ComponentDetector._resolve_device(settings.DEVICE),
                "pipeline_ready": bool(legacy_status["pipeline_ready"]),
                "two_stage_battery_ready": bool(inspection_status["ready"]),
            },
        }

    def process_image_diagnosis(
        self,
        image_bytes: bytes,
        confidence_override: Optional[float] = None,
    ) -> DiagnosticReport:
        """
        Executes end-to-end diagnosis on uploaded image bytes.
        Raises ModelWeightsNotFoundError if weights are not ready on disk.
        """
        return self.engine.diagnose(image_bytes, confidence_override=confidence_override)


diagnosis_service = DiagnosisService()
