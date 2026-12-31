"""
Biometric routes: face verification and enrollment (JSON, multipart, composite).
Module: src/api/routes_biometrics.py
"""

import time
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, status

from src.face_recognition_system import FaceRecognitionSystem
from src.database_manager import DatabaseManager
from src.enrollment import EnrollmentService, EnrollmentError
from src.composite_enrollment import compute_l2_normalized_composite
from src.utils import format_ist_timestamp
from src.api.schemas import (
    BoundingBox, HeadPoseAngles, FaceVerificationDetail, VerifyResponse, VerifyRequest,
    EnrollRequest, EnrollResponse, CompositeEnrollRequest,
)
from src.api.helpers import decode_image_bytes, decode_base64_image, _ENROLL_STATUS


def register_biometric_routes(app: FastAPI) -> None:
    # Internal verification helper shared by JSON and multipart endpoints
    def _execute_verification(bgr_image: np.ndarray, auto_log: bool) -> VerifyResponse:
        start_time = time.perf_counter()
        sys_instance: FaceRecognitionSystem = app.state.system
        db: DatabaseManager = app.state.db_manager

        # Process frame through unified pipeline
        _, telemetry = sys_instance.process_frame(bgr_image, draw_overlays=False)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        names = telemetry.get('names', [])
        locations = telemetry.get('locations', [])
        confidences = telemetry.get('confidences', [])
        liveness_results = telemetry.get('liveness', [])

        verifications: List[FaceVerificationDetail] = []

        for i, name in enumerate(names):
            conf = confidences[i] if i < len(confidences) else 0.0
            # Locations are returned in (top, right, bottom, left) from 0.25 small frame
            # Scale coordinates up by 4 to map back to original frame dimensions
            top_s, right_s, bottom_s, left_s = locations[i]
            box = BoundingBox(
                top=int(top_s * 4),
                right=int(right_s * 4),
                bottom=int(bottom_s * 4),
                left=int(left_s * 4)
            )

            liveness = liveness_results[i] if i < len(liveness_results) else None
            is_live = bool(liveness.is_live) if liveness else False
            status_text = liveness.status_text if liveness else "Liveness Disabled"

            head_pose = None
            challenge = None
            if liveness:
                challenge = liveness.challenge_prompt
                if liveness.head_pose is not None:
                    yaw_val, pitch_val, roll_val = liveness.head_pose
                    head_pose = HeadPoseAngles(
                        yaw=round(float(yaw_val), 1),
                        pitch=round(float(pitch_val), 1),
                        roll=round(float(roll_val), 1)
                    )

            verifications.append(
                FaceVerificationDetail(
                    name=name,
                    confidence=round(float(conf), 2),
                    box=box,
                    is_live=is_live,
                    liveness_status=status_text,
                    head_pose=head_pose,
                    challenge=challenge
                )
            )

            # Auto-log recognized identities to attendance database if requested
            if auto_log and db is not None and name != "Unknown" and is_live:
                try:
                    db.log_recognition(person_name=name, confidence=float(conf))
                except Exception:
                    # Logging failure should not disrupt the real-time API response
                    pass

        return VerifyResponse(
            success=True,
            faces_detected=len(names),
            timestamp_ist=format_ist_timestamp(),
            latency_ms=round(latency_ms, 2),
            verifications=verifications
        )

    @app.post("/api/v1/verify", response_model=VerifyResponse, tags=["Biometrics"],
              summary="Verify Face Identity and Anti-Spoofing Liveness (JSON)")
    async def verify_face_json(payload: VerifyRequest):
        """
        Verify face identity from a base64-encoded image string.
        Performs 128-d biometric feature extraction, KD-Tree search, and anti-spoofing.
        """
        bgr_image = decode_base64_image(payload.image_base64)
        return _execute_verification(bgr_image, auto_log=payload.auto_log_attendance)

    @app.post("/api/v1/verify/upload", response_model=VerifyResponse, tags=["Biometrics"],
              summary="Verify Face Identity from File Upload (Multipart)")
    async def verify_face_upload(
        file: UploadFile = File(..., description="Portrait image file (JPEG, PNG, WEBP)"),
        auto_log_attendance: bool = Form(True, description="Auto-record attendance in database")
    ):
        """
        Verify face identity from an uploaded image file via multipart form.
        """
        raw_bytes = await file.read()
        bgr_image = decode_image_bytes(raw_bytes)
        return _execute_verification(bgr_image, auto_log=auto_log_attendance)

    # Internal enrollment helper shared by JSON and multipart endpoints
    def _execute_enrollment(name: str, bgr_image: np.ndarray) -> EnrollResponse:
        sys_instance: FaceRecognitionSystem = app.state.system
        db: DatabaseManager = app.state.db_manager

        try:
            result = EnrollmentService(sys_instance, db).enroll_from_bgr(name, bgr_image)
        except EnrollmentError as err:
            raise HTTPException(status_code=_ENROLL_STATUS.get(err.code, 500), detail=err.message)

        return EnrollResponse(
            success=True,
            message=f"Identity '{result.name}' successfully enrolled into biometric database.",
            name=result.name,
            enrolled_at_ist=format_ist_timestamp(),
            total_enrolled=result.total_enrolled
        )

    @app.post("/api/v1/enroll", response_model=EnrollResponse, tags=["Biometrics"],
              summary="Enroll New Biometric Identity (JSON)")
    async def enroll_face_json(payload: EnrollRequest):
        """
        Enroll a new identity remotely using a base64 encoded portrait image.
        Encrypts vector embedding with AES Fernet and saves reference photo.
        """
        bgr_image = decode_base64_image(payload.image_base64)
        return _execute_enrollment(payload.name, bgr_image)

    @app.post("/api/v1/enroll/upload", response_model=EnrollResponse, tags=["Biometrics"],
              summary="Enroll New Biometric Identity from File Upload (Multipart)")
    async def enroll_face_upload(
        name: str = Form(..., description="Full name of the person"),
        file: UploadFile = File(..., description="Reference portrait image")
    ):
        """
        Enroll a new identity remotely using a multipart file upload.
        """
        raw_bytes = await file.read()
        bgr_image = decode_image_bytes(raw_bytes)
        return _execute_enrollment(name, bgr_image)

    @app.post("/api/v1/enroll/composite", response_model=EnrollResponse, tags=["Biometrics"],
              summary="Enroll Identity via Apple Face ID Multi-Angle Composite Embeddings")
    async def enroll_face_composite(payload: CompositeEnrollRequest):
        """
        Enroll an identity using multiple face angles (e.g. Frontal, Left, Right, Up, Down).
        Extracts 128-d embeddings for each angle and synthesizes an L2-normalized composite vector.
        """
        try:
            clean_name = EnrollmentService.clean_name(payload.name)
        except EnrollmentError as err:
            raise HTTPException(status_code=_ENROLL_STATUS.get(err.code, 500), detail=err.message)

        sys_instance: FaceRecognitionSystem = app.state.system
        db: DatabaseManager = app.state.db_manager

        embeddings: List[np.ndarray] = []
        portraits: List[np.ndarray] = []

        for item in payload.angles:
            try:
                bgr_img = decode_base64_image(item.image_base64)
                rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
                locs = sys_instance.detector.detect_faces(rgb_img)
                if locs:
                    encs = sys_instance.encoder.encode_faces(rgb_img, [locs[0]])
                    if encs:
                        embeddings.append(encs[0])
                        portraits.append(bgr_img)
            except Exception:
                continue

        if len(embeddings) < 2:
            raise HTTPException(
                status_code=422,
                detail=f"Insufficient valid facial poses ({len(embeddings)}). At least 2 clear facial angles are required."
            )

        composite_vector = compute_l2_normalized_composite(embeddings)
        reference_portrait = portraits[0] if portraits else None

        # Enroll composite embedding into system and vector index
        enrolled_ok = sys_instance.enroll_composite_identity(
            name=clean_name,
            composite_embedding=composite_vector,
            reference_portrait=reference_portrait
        )

        if not enrolled_ok:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to save composite biometric embedding."
            )

        EnrollmentService(sys_instance, db).record_in_database(clean_name)

        return EnrollResponse(
            success=True,
            message=f"Identity '{clean_name}' enrolled with {len(embeddings)}-angle composite Face ID embedding.",
            name=clean_name,
            enrolled_at_ist=format_ist_timestamp(),
            total_enrolled=len(sys_instance.known_face_names)
        )
