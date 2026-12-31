"""
Pydantic request and response schemas for the Edge API.
Module: src/api/schemas.py
"""

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pydantic Request & Response Data Schemas (V2)
# ---------------------------------------------------------------------------

class BoundingBox(BaseModel):
    """Coordinates of detected face in video frame."""
    top: int = Field(..., description="Top edge pixel coordinate")
    right: int = Field(..., description="Right edge pixel coordinate")
    bottom: int = Field(..., description="Bottom edge pixel coordinate")
    left: int = Field(..., description="Left edge pixel coordinate")


class HeadPoseAngles(BaseModel):
    """Estimated 3D head pose orientation in degrees."""
    yaw: float = Field(..., description="Horizontal rotation in degrees")
    pitch: float = Field(..., description="Vertical tilt in degrees")
    roll: float = Field(..., description="Lateral tilt in degrees")


class FaceVerificationDetail(BaseModel):
    """Detailed verification result for a single detected face."""
    name: str = Field(..., description="Recognized identity or 'Unknown'")
    confidence: float = Field(..., description="Biometric match confidence percentage (0-100)")
    box: BoundingBox = Field(..., description="Bounding box coordinates")
    is_live: bool = Field(..., description="True if verified as a live human subject")
    liveness_status: str = Field(..., description="Human-readable anti-spoofing verdict")
    head_pose: Optional[HeadPoseAngles] = Field(None, description="Euler head pose angles")
    challenge: Optional[str] = Field(None, description="Current interactive challenge prompt")


class VerifyResponse(BaseModel):
    """Response payload for face verification endpoint."""
    success: bool = Field(True, description="Request execution status")
    faces_detected: int = Field(..., description="Total faces detected in the image")
    timestamp_ist: str = Field(..., description="Processing timestamp in IST")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    verifications: List[FaceVerificationDetail] = Field(..., description="List of recognized faces")


class VerifyRequest(BaseModel):
    """JSON payload for face verification using base64 encoded image."""
    image_base64: str = Field(..., description="Base64-encoded image (JPEG, PNG, or WEBP)")
    auto_log_attendance: bool = Field(True, description="Automatically log recognized faces to database")


class EnrollRequest(BaseModel):
    """JSON payload for enrolling a new face using base64 encoded image."""
    name: str = Field(..., min_length=2, max_length=50, description="Full name of the person")
    image_base64: str = Field(..., description="Base64-encoded portrait image")


class EnrollResponse(BaseModel):
    """Response payload following face enrollment."""
    success: bool = Field(..., description="Enrollment status")
    message: str = Field(..., description="Status summary message")
    name: str = Field(..., description="Sanitized identity name")
    enrolled_at_ist: str = Field(..., description="Enrollment timestamp in IST")
    total_enrolled: int = Field(..., description="Total registered identities after enrollment")


class CompositeAngleInput(BaseModel):
    """Single facial angle snapshot for composite enrollment."""
    angle: str = Field(..., description="Angle label: FRONTAL, TURN_LEFT, TURN_RIGHT, TILT_UP, NOD_DOWN")
    image_base64: str = Field(..., description="Base64-encoded image captured at this angle")


class CompositeEnrollRequest(BaseModel):
    """Payload for multi-angle Face ID composite enrollment."""
    name: str = Field(..., min_length=2, max_length=50, description="Full name of the person")
    angles: List[CompositeAngleInput] = Field(..., min_length=2, description="List of multi-angle images (min 2, rec 5)")


class HealthResponse(BaseModel):
    """System health and operational status telemetry."""
    status: str = Field("healthy", description="Operational service status")
    timestamp_ist: str = Field(..., description="Current system time in IST")
    enrolled_count: int = Field(..., description="Total enrolled identities in vector index")
    enrolled_identities: List[str] = Field(..., description="Registered identity names")
    detector_model: str = Field(..., description="Active face detection backend (hog, cnn, yunet)")
    encoding_model: str = Field(..., description="Facial embedding model (small, large)")
    anti_spoofing_enabled: bool = Field(..., description="Anti-spoofing engine state")
    vector_index_active: bool = Field(..., description="KD-Tree vector indexing state")
    system_version: str = Field("2.1.0", description="API microservice version")


class AttendanceAttendee(BaseModel):
    """Per-person attendance summary metrics."""
    name: str
    first_seen: str
    last_seen: str
    sightings: int
    avg_confidence: float


class AttendanceSummaryResponse(BaseModel):
    """Daily attendance executive summary."""
    date: str
    generated_at_ist: str
    total_enrolled: int
    total_present: int
    total_absent: int
    attendance_rate: float
    overall_avg_confidence: float
    total_sightings: int
    attendees: List[AttendanceAttendee]
    absentees: List[str]


class WebhookTestRequest(BaseModel):
    """Payload to test an outbound webhook endpoint."""
    endpoint_url: str = Field(..., description="Destination HTTP/HTTPS webhook URL")


class WebhookConfigRequest(BaseModel):
    """Payload to register an outbound webhook endpoint."""
    endpoint_url: str = Field(..., description="Destination HTTP/HTTPS webhook URL")
    enabled: bool = Field(True, description="Enable webhook dispatching")


class WebhookStatusResponse(BaseModel):
    """Diagnostics and telemetry for outbound security webhooks."""
    enabled: bool
    endpoints: List[str]
    cooldown_seconds: float
    total_dispatched: int
    total_failed: int
    total_suppressed: int
