"""
FastAPI application factory and ASGI singleton.
Module: src/api/app.py
"""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.face_recognition_system import FaceRecognitionSystem
from src.database_manager import DatabaseManager
from src.api.auth import ApiKeyAuth, add_openapi_security
from src.api.routes_general import register_general_routes
from src.api.routes_biometrics import register_biometric_routes
from src.api.routes_attendance import register_attendance_routes
from src.api.routes_webhooks import register_webhook_routes
from src.api.websocket import register_websocket_routes


def create_app(system: Optional[FaceRecognitionSystem] = None,
               db_manager: Optional[DatabaseManager] = None,
               require_auth: Optional[bool] = None,
               api_key: Optional[str] = None) -> FastAPI:
    """
    Factory function to construct the FastAPI application.
    Supports dependency injection of core systems for unit testing.

    Args:
        require_auth: Force API-key authentication on/off. None reads api.require_auth
                      from config.yaml (default on).
        api_key: Explicit key (otherwise FRS_API_KEY or the data/.api_key file).
    """
    auth = ApiKeyAuth(enabled=require_auth, api_key=api_key)
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup phase
        if not hasattr(app.state, "system") or app.state.system is None:
            app.state.system = FaceRecognitionSystem()
            # Attempt to load encodings from encrypted store or reference photos
            if not app.state.system.load_encodings():
                if app.state.system.load_known_faces():
                    app.state.system.save_encodings()

        if not hasattr(app.state, "db_manager") or app.state.db_manager is None:
            app.state.db_manager = DatabaseManager()

        yield

        # Shutdown phase
        # Gracefully release any active hardware or thread resources
        pass

    app = FastAPI(
        title="Biometric Face Recognition & Anti-Spoofing Edge API",
        description=(
            "Enterprise Edge Microservice for real-time biometric face recognition, "
            "anti-spoofing liveness verification, and cryptographic attendance tracking.\n\n"
            "Developer: Nilay Naha | Timezone: Indian Standard Time (IST, UTC+05:30)"
        ),
        version="2.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        dependencies=[Depends(auth.dependency())]
    )
    app.state.auth = auth
    add_openapi_security(app)

    # Attach injected systems to state if provided
    app.state.system = system
    app.state.db_manager = db_manager

    # Enable Cross-Origin Resource Sharing (CORS) for web dashboard access
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_general_routes(app)
    register_biometric_routes(app)
    register_attendance_routes(app)
    register_webhook_routes(app)
    register_websocket_routes(app)

    return app


# Application singleton for Uvicorn ASGI server
app = create_app()
