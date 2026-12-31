"""
General and diagnostics routes (root info, health check).
Module: src/api/routes_general.py
"""

from fastapi import FastAPI

from src.face_recognition_system import FaceRecognitionSystem
from src.utils import format_ist_timestamp
from src.api.schemas import HealthResponse


def register_general_routes(app: FastAPI) -> None:
    @app.get("/", tags=["General"], summary="Root API Information")
    async def root():
        """Returns API identity, status, and interactive documentation links."""
        return {
            "name": "Biometric Face Recognition & Anti-Spoofing Edge API",
            "version": "2.1.0",
            "status": "online",
            "timezone": "Indian Standard Time (IST, UTC+05:30)",
            "developer": "Nilay Naha",
            "documentation": {
                "swagger_ui": "/docs",
                "redoc": "/redoc",
                "openapi": "/openapi.json"
            }
        }

    @app.get("/api/v1/health", response_model=HealthResponse, tags=["Diagnostics"],
             summary="System Operational Health Check")
    async def get_health():
        """
        Query system operational status, model configurations, and enrolled identities.
        """
        sys_instance: FaceRecognitionSystem = app.state.system
        if sys_instance is None:
            sys_instance = FaceRecognitionSystem()
            app.state.system = sys_instance

        enrolled = sys_instance.get_known_faces()
        return HealthResponse(
            status="healthy",
            timestamp_ist=format_ist_timestamp(),
            enrolled_count=len(enrolled),
            enrolled_identities=enrolled,
            detector_model=sys_instance.model_type,
            encoding_model=sys_instance.encoding_model,
            anti_spoofing_enabled=sys_instance.anti_spoof.enabled,
            vector_index_active=sys_instance.vector_index.is_fitted(),
            system_version="2.1.0"
        )
