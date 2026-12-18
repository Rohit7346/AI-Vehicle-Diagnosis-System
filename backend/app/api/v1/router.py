"""
Aggregator router for API version 1.
"""

from fastapi import APIRouter
from backend.app.api.v1.endpoints import health_router, diagnosis_router, component_router, inspection_router

api_v1_router = APIRouter()

api_v1_router.include_router(health_router, tags=["Health & System"])
api_v1_router.include_router(diagnosis_router, tags=["Multimodal Diagnosis"])
api_v1_router.include_router(component_router, tags=["Component Detection"])
api_v1_router.include_router(inspection_router, tags=["Two-Stage Vehicle Inspection"])
