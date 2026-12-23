"""
Integrated Phase 6 Two-Stage Vehicle Inspection API Endpoints.
"""

import logging
from typing import Any, Dict, Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.app.core.config import settings
from backend.app.schemas.vehicle_inspection import BatteryInspectionResponse, VehicleInspectionResponse
from backend.app.services.vehicle_inspection_service import vehicle_inspection_service
from ml.models.base_model import ModelWeightsNotFoundError

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.get(
    "/inspect/status",
    status_code=status.HTTP_200_OK,
    summary="Two-stage vehicle & battery defect pipeline readiness",
    description="Returns Model 1 (4-class components) and Model 2 (terminal_corrosion) status and operating defaults.",
)
async def get_inspection_status() -> Dict[str, Any]:
    return vehicle_inspection_service.get_status()


@router.post(
    "/inspect/vehicle",
    response_model=VehicleInspectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run two-stage vehicle component + battery corrosion inspection",
    description=(
        "Uploads a vehicle engine-bay or battery image, localizes components (Model 1), "
        "safely crops each detected battery, runs terminal corrosion detection (Model 2), "
        "and maps defect boxes back into original-image coordinates."
    ),
    responses={
        200: {"description": "Two-stage visual inspection executed cleanly."},
        400: {"description": "Unsupported format, empty file, corrupt image, or invalid threshold."},
        413: {"description": "Uploaded file exceeds configured maximum size."},
        503: {"description": "Model 1 or Model 2 checkpoint is unavailable."},
    },
)
async def inspect_vehicle_image(
    file: UploadFile = File(..., description="Vehicle engine-bay or battery photograph (JPEG, PNG, WEBP)"),
    component_confidence: Optional[float] = Form(
        None, description="Optional Model 1 component confidence cutoff (0.01 to 1.0)"
    ),
    defect_confidence: Optional[float] = Form(
        None, description="Optional Model 2 terminal corrosion confidence cutoff (0.01 to 1.0)"
    ),
) -> VehicleInspectionResponse:
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Supported: JPEG, PNG, WEBP.",
        )

    contents = await file.read()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image ({round(len(contents) / (1024 * 1024), 2)}MB) exceeds limit of {settings.MAX_UPLOAD_SIZE_MB}MB.",
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file uploaded.",
        )

    for label, val in (("component_confidence", component_confidence), ("defect_confidence", defect_confidence)):
        if val is not None and not (0.01 <= val <= 1.0):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{label} must be between 0.01 and 1.0.",
            )

    try:
        return vehicle_inspection_service.inspect_vehicle_image(
            image_bytes=contents,
            component_confidence_override=component_confidence,
            defect_confidence_override=defect_confidence,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {str(exc)}",
        )
    except ModelWeightsNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "Required ML model weights are unavailable on the backend.",
                "action_required": "Verify Stage 4 and Stage 5 trained checkpoints are available to the backend service.",
            },
        )
    except Exception as exc:
        logger.exception("Unhandled vehicle inspection failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Vehicle inspection inference failed due to an internal server error.",
        )


@router.post(
    "/inspect/battery",
    response_model=BatteryInspectionResponse,
    status_code=status.HTTP_200_OK,
    summary="Run Stage 5 terminal corrosion detection on a dedicated battery photo",
    description=(
        "Accepts a separately captured or uploaded battery photograph and runs the cached Stage 5 "
        "terminal_corrosion detector directly, returning coordinates in the uploaded image frame."
    ),
    responses={
        200: {"description": "Battery corrosion inspection completed cleanly."},
        400: {"description": "Unsupported format, empty file, corrupt image, or invalid threshold."},
        413: {"description": "Uploaded file exceeds configured maximum size."},
        503: {"description": "Model 2 checkpoint is unavailable."},
    },
)
async def inspect_battery_photo(
    file: UploadFile = File(..., description="Close-up or standalone 12V battery photograph (JPEG, PNG, WEBP)"),
    confidence_threshold: Optional[float] = Form(
        None, description="Optional Stage 5 confidence threshold override (0.01 to 1.0)"
    ),
) -> BatteryInspectionResponse:
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file.content_type}'. Supported: JPEG, PNG, WEBP.",
        )

    contents = await file.read()
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image ({round(len(contents) / (1024 * 1024), 2)}MB) exceeds limit of {settings.MAX_UPLOAD_SIZE_MB}MB.",
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file uploaded.",
        )

    if confidence_threshold is not None and not (0.01 <= confidence_threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="confidence_threshold must be between 0.01 and 1.0.",
        )

    try:
        return vehicle_inspection_service.inspect_battery_photo(
            image_bytes=contents,
            confidence_override=confidence_threshold,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupted image file: {str(exc)}",
        )
    except ModelWeightsNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "Stage 5 battery defect model weights are unavailable on the backend.",
                "action_required": "Verify the Stage 5 trained checkpoint is available to the backend service.",
            },
        )
    except Exception as exc:
        logger.exception("Unhandled battery photo inspection failure: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Battery inspection inference failed due to an internal server error.",
        )
