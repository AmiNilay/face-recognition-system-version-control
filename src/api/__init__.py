"""
Biometric Face Recognition & Anti-Spoofing Edge API
Module: src/api/ (package)

Enterprise Edge Microservice built with FastAPI, OpenCV, and Dlib:
1. High-Performance REST Endpoints:
   - GET  /api/v1/health: System operational health, models, and enrolled identity counts.
   - POST /api/v1/verify: Biometric verification with EAR blink & 2D FFT moire anti-spoofing.
   - POST /api/v1/enroll: Remote biometric facial enrollment with AES encrypted vector storage.
   - GET  /api/v1/attendance: Real-time IST attendance logs, absentees, and executive metrics.
2. Real-Time Telemetry Streaming:
   - WebSocket /ws/stream: Low-latency frame streaming and JSON telemetry for edge clients.
3. Interactive API Documentation:
   - Swagger UI at /docs
   - ReDoc at /redoc
   - OpenAPI Schema at /openapi.json

All timestamps follow Indian Standard Time (IST, UTC+05:30).
Zero emojis across all code, logs, and telemetry. Developer: Nilay Naha.

Package layout:
   schemas.py          Pydantic request/response models
   helpers.py          Image decoding helpers and enrollment status map
   routes_general.py   Root info and health check
   routes_biometrics.py  Verify and enroll endpoints
   routes_attendance.py  Attendance analytics
   routes_webhooks.py  Outbound webhook management
   websocket.py        /ws/stream endpoint
   app.py              create_app factory and ASGI singleton
   server.py           start_server (Uvicorn launcher)
"""

from src.api.schemas import (
    BoundingBox, HeadPoseAngles, FaceVerificationDetail, VerifyResponse, VerifyRequest,
    EnrollRequest, EnrollResponse, CompositeAngleInput, CompositeEnrollRequest,
    HealthResponse, AttendanceAttendee, AttendanceSummaryResponse,
    WebhookTestRequest, WebhookConfigRequest, WebhookStatusResponse,
)
from src.api.helpers import decode_image_bytes, decode_base64_image, _ENROLL_STATUS
from src.api.app import create_app, app
from src.api.server import start_server

__all__ = [
    "BoundingBox", "HeadPoseAngles", "FaceVerificationDetail", "VerifyResponse",
    "VerifyRequest", "EnrollRequest", "EnrollResponse", "CompositeAngleInput",
    "CompositeEnrollRequest", "HealthResponse", "AttendanceAttendee",
    "AttendanceSummaryResponse", "WebhookTestRequest", "WebhookConfigRequest",
    "WebhookStatusResponse", "decode_image_bytes", "decode_base64_image",
    "_ENROLL_STATUS", "create_app", "app", "start_server",
]
