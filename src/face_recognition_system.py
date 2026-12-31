"""
Primary Face Recognition System Module

This module coordinates the complete computer vision pipeline:
1. Ingesting and decoding reference photos from the known_faces/ folder.
2. Generating and caching 128-dimensional biometric embeddings.
3. Leveraging modular FaceDetector and FaceEncoder components.
4. Capturing real-time video feeds from camera devices with settings from config.yaml.
5. Downscaling frames for accelerated inference (frame skipping and 0.25 scale).
6. Computing Euclidean face distance and mapping distance to confidence percentages.
7. Drawing bounding overlays with confidence scores and telemetry.
8. Managing facial additions, removals, and frame captures with IST timestamps.
"""

import os
import re
import cv2
import pickle
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Tuple, List, Optional, Dict, Any

from src.utils import get_ist_filename_timestamp, format_ist_timestamp, load_config
from src import paths
from src.face_detector import FaceDetector
from src.face_encoder import FaceEncoder
from src.anti_spoofing import AntiSpoofEngine, LivenessResult
from src.security import SecurityManager
from src.enrollment import EnrollmentService, EnrollmentError
from src.vector_index import VectorIndex
from src.motion_detector import MotionDetector
from src.webhook_dispatcher import WebhookDispatcher, SecurityEventType
from src.recognition_storage import EncodingStorageMixin
from src.recognition_overlay import OverlayMixin
from src.recognition_loop import CameraLoopMixin

def sanitize_identity_name(name: str) -> str:
    """
    Sanitize a human identity name to prevent path traversal and filesystem errors.
    Delegates to SecurityManager for centralized cryptographic security policy (SEC-02).
    """
    return SecurityManager.sanitize_identity_name(name)

class FaceRecognitionSystem(EncodingStorageMixin, OverlayMixin, CameraLoopMixin):
    """
    Core facial recognition controller and video processing engine.
    Integrates FaceDetector and FaceEncoder with configuration-driven tuning.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the system with configuration and modular detector/encoder engines.

        Args:
            config (dict, optional): Custom configuration dictionary.
                                     If None, loads settings from config/config.yaml.
        """
        self.config = config if config is not None else load_config()

        # Extract config parameters with robust fallbacks
        recog_cfg = self.config.get('face_recognition', {})
        self.tolerance = float(recog_cfg.get('tolerance', 0.6))
        self.model_type = str(recog_cfg.get('model', 'hog'))
        self.encoding_model = str(recog_cfg.get('encoding_model', 'large'))
        self.process_interval = int(recog_cfg.get('process_interval', 3))

        cam_cfg = self.config.get('camera', {})
        self.cam_width = int(cam_cfg.get('width', 640))
        self.cam_height = int(cam_cfg.get('height', 480))
        self.cam_fps = int(cam_cfg.get('fps', 30))

        # Modular engines
        self.detector = FaceDetector(detection_method=self.model_type)
        self.encoder = FaceEncoder(encoding_model=self.encoding_model)
        self.anti_spoof = AntiSpoofEngine(self.config)
        self.sec = SecurityManager()
        self.vector_index = VectorIndex(use_kdtree=True)

        # Motion detection gating
        motion_cfg = self.config.get('motion_detection', {})
        self.motion_detector = MotionDetector(
            enabled=bool(motion_cfg.get('enabled', False)),
            min_motion_area=int(motion_cfg.get('min_area', 800)),
            var_threshold=float(motion_cfg.get('threshold', 25.0)),
            cooldown_frames=int(motion_cfg.get('cooldown_frames', 20))
        )

        # Webhook alert dispatcher
        webhook_cfg = self.config.get('webhooks', {})
        self.webhook_dispatcher = WebhookDispatcher(
            endpoints=webhook_cfg.get('endpoints', []),
            enabled=bool(webhook_cfg.get('enabled', False)),
            cooldown_seconds=float(webhook_cfg.get('cooldown_seconds', 30.0)),
            include_snapshot=bool(webhook_cfg.get('include_snapshot', True)),
            camera_id=str(self.config.get('camera', {}).get('device', 'Camera_0'))
        )

        # Internal state collections
        self.known_face_encodings: List[np.ndarray] = []
        self.known_face_names: List[str] = []
        self.face_locations: List[Tuple[int, int, int, int]] = []
        self.face_encodings: List[np.ndarray] = []
        self.face_names: List[str] = []
        self.face_confidences: List[float] = []
        self.face_liveness: List[LivenessResult] = []

    def recognize_face(self, face_encoding: np.ndarray, tolerance: Optional[float] = None) -> Tuple[str, float]:
        """
        Identify a face encoding by calculating Euclidean distances to all known identities
        accelerated via spatial VectorIndex (cKDTree).

        Beginner Concept:
        - Euclidean Distance: Measures distance between two vectors.
          Distance 0.0 means identical. Distance > 0.6 means distinct faces.
        - Confidence Score: Inverted percentage scale:
          Confidence = max(0.0, (1.0 - distance)) * 100

        Args:
            face_encoding (np.ndarray): 128-d vector of newly detected face.
            tolerance (float, optional): Match threshold. Defaults to configured tolerance.

        Returns:
            tuple[str, float]: (matched_person_name, confidence_percentage).
        """
        tol = self.tolerance if tolerance is None else tolerance

        # Keep vector index synchronized if known_face_encodings list was mutated directly
        if len(self.vector_index) != len(self.known_face_encodings):
            self.vector_index.build(self.known_face_encodings, self.known_face_names)

        name, confidence, _ = self.vector_index.query(face_encoding, tolerance=tol)
        return name, confidence

    def add_face_from_frame(self, frame: np.ndarray, name: str) -> bool:
        """
        Add a face from a camera frame programmatically (frame must contain exactly one face).

        Args:
            frame (np.ndarray): Video frame array in BGR format.
            name (str): Person's name.

        Returns:
            bool: True if enrolled successfully; False otherwise.
        """
        try:
            EnrollmentService(self).enroll_from_bgr(name, frame)
            return True
        except EnrollmentError:
            return False

    def add_face_from_image(self, image_path: str, name: str) -> bool:
        """
        Add a face from an image file on disk programmatically.

        Args:
            image_path (str): Filepath to portrait.
            name (str): Person's name.

        Returns:
            bool: True if enrolled successfully; False otherwise.
        """
        try:
            EnrollmentService(self).enroll_from_image_file(name, image_path)
            return True
        except EnrollmentError as err:
            print(f"[ERROR] Could not enroll from {image_path}: {err.message}")
            return False

    def enroll_composite_identity(
        self,
        name: str,
        composite_embedding: np.ndarray,
        reference_portrait: Optional[np.ndarray] = None
    ) -> bool:
        """
        Enroll an identity using a multi-angle composite embedding (Apple Face ID mode).

        Args:
            name (str): Person's full name.
            composite_embedding (np.ndarray): 128-d L2-normalized composite embedding.
            reference_portrait (np.ndarray, optional): Reference image in BGR format.

        Returns:
            bool: True if enrolled and saved successfully; False otherwise.
        """
        try:
            EnrollmentService(self).enroll_composite(name, composite_embedding, reference_portrait)
            return True
        except EnrollmentError as err:
            print(f"[ERROR] Failed to enroll composite identity '{name}': {err.message}")
            return False

    def remove_face(self, name: str) -> bool:
        """
        Safely remove an identity and their reference photos.
        Sanitizes name parameter to prevent path traversal vulnerabilities.

        Args:
            name (str): Person name to delete.

        Returns:
            bool: True if identity was located and removed; False otherwise.
        """
        clean_name = sanitize_identity_name(name)
        if clean_name in self.known_face_names:
            idx = self.known_face_names.index(clean_name)
            del self.known_face_names[idx]
            del self.known_face_encodings[idx]

            # Secure file deletion constrained to known_faces folder
            base_dir = paths.KNOWN_FACES_DIR.resolve()
            safe_filename = clean_name.replace(" ", "_")

            for candidate in [f"{clean_name}.jpg", f"{safe_filename}.jpg"]:
                cand_path = (base_dir / candidate).resolve()
                if cand_path.is_relative_to(base_dir) and cand_path.exists():
                    try:
                        cand_path.unlink()
                    except Exception as err:
                        print(f"[WARNING] Could not delete image file {cand_path}: {err}")

            self.save_encodings()
            self.vector_index.build(self.known_face_encodings, self.known_face_names)
            return True
        return False

    def process_frame(
        self,
        frame: np.ndarray,
        draw_overlays: bool = True
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Unified end-to-end computer vision processing pipeline for a single frame:
        1. Downscales frame (0.25x) for low-latency inference.
        2. Locates faces via configured FaceDetector (HOG / YuNet / Haar / CNN).
        3. Generates 128-dimensional embedding vectors using FaceEncoder.
        4. Matches identities in O(log N) using spatial VectorIndex (cKDTree).
        5. Computes multi-modal liveness and 3D head pose via AntiSpoofEngine.
        6. Renders color-coded bounding boxes, Euler telemetry, and privacy blur.

        Args:
            frame (np.ndarray): Input video frame (BGR format).
            draw_overlays (bool): Whether to render visual overlays onto frame.

        Returns:
            tuple: (processed_frame, telemetry_dict)
        """
        if frame is None or frame.size == 0:
            return frame, {
                'names': [], 'locations': [], 'confidences': [],
                'liveness': [], 'poses': [], 'challenges': [],
                'num_faces': 0, 'num_enrolled': len(self.known_face_names)
            }

        h_f, w_f = frame.shape[:2]

        # Motion gating optimization: if scene is static and no face is currently tracked, skip heavy inference
        if self.motion_detector.enabled:
            has_motion, motion_area, _ = self.motion_detector.detect_motion(frame)
            if not has_motion and len(self.face_locations) == 0:
                output_frame = frame.copy() if draw_overlays else frame
                if draw_overlays:
                    cv2.putText(
                        output_frame,
                        "Motion: IDLE (Power Save Mode)",
                        (10, h_f - 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (100, 200, 100),
                        1,
                        cv2.LINE_AA
                    )
                telemetry = {
                    'names': [], 'locations': [], 'confidences': [],
                    'liveness': [], 'poses': [], 'challenges': [],
                    'num_faces': 0, 'num_enrolled': len(self.known_face_names),
                    'motion_active': False,
                    'savings_ratio': round(self.motion_detector.savings_ratio, 1)
                }
                return output_frame, telemetry

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        self.face_locations = self.detector.detect_faces(rgb_small_frame)
        self.face_encodings = []
        self.face_names = []
        self.face_confidences = []
        self.face_liveness = []

        if self.face_locations:
            import face_recognition
            self.face_encodings = self.encoder.encode_faces(rgb_small_frame, self.face_locations)
            landmarks_list = face_recognition.face_landmarks(rgb_small_frame, self.face_locations)

            for idx, enc in enumerate(self.face_encodings):
                name, conf = self.recognize_face(enc)
                self.face_names.append(name)
                self.face_confidences.append(conf)

                top_s, right_s, bottom_s, left_s = self.face_locations[idx]
                y1, y2 = max(0, top_s * 4), min(h_f, bottom_s * 4)
                x1, x2 = max(0, left_s * 4), min(w_f, right_s * 4)
                face_crop = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None

                lms = landmarks_list[idx] if idx < len(landmarks_list) else None
                liveness_res = self.anti_spoof.verify_liveness(
                    name, face_crop, lms, frame_shape=(h_f, w_f), scale=4.0
                )
                self.face_liveness.append(liveness_res)

                # Webhook security alert dispatch
                if self.webhook_dispatcher.enabled:
                    snapshot_img = face_crop if face_crop is not None else frame
                    if name == "Unknown":
                        self.webhook_dispatcher.dispatch(
                            event_type=SecurityEventType.UNKNOWN_FACE,
                            details="Unregistered subject sighted in camera view",
                            subject_name="Unknown",
                            confidence=0.0,
                            frame_bgr=snapshot_img
                        )
                    elif liveness_res and not liveness_res.is_live:
                        self.webhook_dispatcher.dispatch(
                            event_type=SecurityEventType.SPOOF_ATTEMPT,
                            details=f"Presentation attack spoof detected: {liveness_res.spoof_reason or 'Failed Liveness'}",
                            subject_name=name,
                            confidence=float(conf),
                            frame_bgr=snapshot_img
                        )

        output_frame = frame.copy() if draw_overlays else frame
        if draw_overlays:
            self.draw_results(output_frame)

        telemetry = {
            'names': list(self.face_names),
            'locations': list(self.face_locations),
            'confidences': list(self.face_confidences),
            'liveness': list(self.face_liveness),
            'poses': [r.head_pose for r in self.face_liveness],
            'challenges': [r.challenge_prompt for r in self.face_liveness],
            'num_faces': len(self.face_locations),
            'num_enrolled': len(self.known_face_names),
            'motion_active': True,
            'savings_ratio': round(self.motion_detector.savings_ratio, 1)
        }
        return output_frame, telemetry

    def get_known_faces(self) -> List[str]:
        """Return a copy of the list of currently registered identity names."""
        return list(self.known_face_names)
