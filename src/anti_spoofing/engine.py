"""
Anti-spoofing engine: orchestrates blink, texture, head pose, challenge-response
and privacy checks into a single liveness verdict.
Module: src/anti_spoofing/engine.py
"""

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .blink import BlinkTracker, compute_ear, extract_average_ear
from .challenge import ChallengeResponseTracker
from .head_pose import estimate_head_pose, extract_6_landmarks
from .models import STATUS_PASSED, STATUS_TIMEOUT, LivenessResult
from .privacy import apply_privacy_blur
from .texture import analyze_texture_frequency


# ------------------------------------------------------------------------------
# ANTI-SPOOFING MAIN ENGINE
# ------------------------------------------------------------------------------

class AntiSpoofEngine:
    """
    Coordinates multi-layered anti-spoofing checks, 3D head pose estimation,
    challenge-response verification, and privacy transformations.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the Anti-Spoofing engine with configuration parameters.

        Args:
            config (dict, optional): Full application configuration dictionary.
        """
        cfg = config.get('anti_spoofing', {}) if config else {}
        self.enabled: bool = bool(cfg.get('enabled', True))
        self.ear_threshold: float = float(cfg.get('ear_threshold', 0.22))
        self.consecutive_closed_frames: int = int(cfg.get('consecutive_closed_frames', 2))
        self.texture_analysis_enabled: bool = bool(cfg.get('texture_analysis', True))
        self.privacy_blur_enabled: bool = bool(cfg.get('privacy_blur_bystanders', False))

        # Advanced Phase 3 features
        self.head_pose_enabled: bool = bool(cfg.get('head_pose', True))
        self.challenge_response_enabled: bool = bool(cfg.get('challenge_response', False))
        self.challenge_timeout: float = float(cfg.get('challenge_timeout', 5.0))

        # A blink only counts while it is fresh, and a face that leaves the camera
        # loses its blink/challenge history, so an old blink cannot vouch for a later photo.
        self.blink_valid_seconds: float = float(cfg.get('blink_valid_seconds', 10.0))
        self.absence_reset_seconds: float = float(cfg.get('absence_reset_seconds', 3.0))
        self.last_seen: Dict[str, float] = {}

        # Track blinks per subject identity
        self.blink_trackers: Dict[str, BlinkTracker] = {}

        # Track interactive challenges per subject identity
        self.challenge_trackers: Dict[str, ChallengeResponseTracker] = {}


    # --------------------------------------------------------------------------
    # EYE ASPECT RATIO (EAR) CALCULATION
    # --------------------------------------------------------------------------
    @staticmethod
    def compute_ear(eye_landmarks: List[Tuple[int, int]]) -> float:
        """Calculate the Eye Aspect Ratio (EAR); see blink.compute_ear."""
        return compute_ear(eye_landmarks)

    def extract_average_ear(self, facial_landmarks: Dict[str, List[Tuple[int, int]]]) -> float:
        """Mean EAR across both eyes; see blink.extract_average_ear."""
        return extract_average_ear(facial_landmarks)

    # --------------------------------------------------------------------------
    # SCREEN TEXTURE & MOIRE FREQUENCY ANALYSIS
    # --------------------------------------------------------------------------
    @staticmethod
    def analyze_texture_frequency(face_crop: np.ndarray) -> float:
        """2D FFT screen-replay score; see texture.analyze_texture_frequency."""
        return analyze_texture_frequency(face_crop)

    # --------------------------------------------------------------------------
    # 3D HEAD POSE ESTIMATION (PERSPECTIVE-N-POINT / solvePnP)
    # --------------------------------------------------------------------------
    @staticmethod
    def extract_6_landmarks(
        landmarks: Union[Dict[str, List[Tuple[int, int]]], List[Tuple[int, int]], np.ndarray],
        scale: float = 1.0
    ) -> Optional[np.ndarray]:
        """Extract the 6 solvePnP landmarks; see head_pose.extract_6_landmarks."""
        return extract_6_landmarks(landmarks, scale=scale)

    def estimate_head_pose(
        self,
        landmarks: Union[Dict[str, List[Tuple[int, int]]], List[Tuple[int, int]], np.ndarray],
        frame_shape: Tuple[int, int],
        scale: float = 1.0
    ) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[Tuple[int, int], Tuple[int, int]]]]:
        """Estimate Yaw/Pitch/Roll and nose ray; see head_pose.estimate_head_pose."""
        return estimate_head_pose(landmarks, frame_shape, scale=scale)

    # --------------------------------------------------------------------------
    # UNIFIED LIVENESS & ANTI-SPOOFING VERIFICATION
    # --------------------------------------------------------------------------
    def verify_liveness(
        self,
        subject_id: str,
        face_crop: Optional[np.ndarray],
        facial_landmarks: Optional[Union[Dict[str, List[Tuple[int, int]]], Any]] = None,
        frame_shape: Tuple[int, int] = (480, 640),
        scale: float = 1.0,
        current_time: Optional[float] = None
    ) -> LivenessResult:
        """
        Evaluate full multi-modal anti-spoofing criteria on a detected face.

        Args:
            subject_id (str): Identifier or tracking label of the person.
            face_crop (np.ndarray, optional): Cropped facial region of interest.
            facial_landmarks (dict, optional): Detected landmark points.
            frame_shape (tuple): Height and width of reference frame.
            scale (float): Scale multiplier from detection crop to reference frame.
            current_time (float, optional): Custom timestamp for deterministic testing.

        Returns:
            LivenessResult: Diagnostic object with boolean verdict, metrics, and text.
        """
        if not self.enabled:
            return LivenessResult(
                is_live=True,
                ear=0.30,
                blinks=1,
                texture_score=0.90,
                status_text="[LIVENESS: BYPASS]",
                hud_color=(0, 255, 0)
            )

        # 1. Track blink events
        now = time.time() if current_time is None else current_time
        previous = self.last_seen.get(subject_id)
        if previous is not None and now - previous > self.absence_reset_seconds:
            self.blink_trackers.pop(subject_id, None)
            self.challenge_trackers.pop(subject_id, None)
        self.last_seen[subject_id] = now

        if subject_id not in self.blink_trackers:
            self.blink_trackers[subject_id] = BlinkTracker(
                min_closed_frames=self.consecutive_closed_frames
            )
        b_tracker = self.blink_trackers[subject_id]

        current_ear = 0.0
        if isinstance(facial_landmarks, dict):
            current_ear = self.extract_average_ear(facial_landmarks)

        total_blinks = b_tracker.update(current_ear, self.ear_threshold, now=now) if current_ear > 0.0 else b_tracker.total_blinks

        # 2. Analyze screen texture & frequency spectrum
        texture_score = 0.85
        if self.texture_analysis_enabled and face_crop is not None:
            texture_score = self.analyze_texture_frequency(face_crop)

        # 3. 3D Head Pose Estimation
        head_pose = None
        nose_ray = None
        if self.head_pose_enabled and facial_landmarks is not None:
            head_pose, nose_ray = self.estimate_head_pose(
                facial_landmarks, frame_shape=frame_shape, scale=scale
            )

        # 4. Interactive Challenge-Response Evaluation
        challenge_status = None
        challenge_prompt = None
        if self.challenge_response_enabled:
            if subject_id not in self.challenge_trackers:
                self.challenge_trackers[subject_id] = ChallengeResponseTracker(
                    challenge_timeout=self.challenge_timeout,
                    current_time=current_time
                )
                self.challenge_trackers[subject_id].base_blinks = total_blinks

            c_tracker = self.challenge_trackers[subject_id]
            yaw_val = head_pose[0] if head_pose else 0.0
            pitch_val = head_pose[1] if head_pose else 0.0
            roll_val = head_pose[2] if head_pose else 0.0

            challenge_status = c_tracker.update(
                yaw_val, pitch_val, roll_val, total_blinks, current_time=current_time
            )
            challenge_prompt = c_tracker.get_prompt(current_time=current_time)

        # ----------------------------------------------------------------------
        # 5. DECISION ENGINE
        # ----------------------------------------------------------------------

        # Check 1: Screen replay or flat printed attack
        if texture_score < 0.35:
            return LivenessResult(
                is_live=False,
                ear=current_ear,
                blinks=total_blinks,
                texture_score=texture_score,
                status_text="[SPOOF: SCREEN DETECTED]",
                hud_color=(0, 0, 255),  # Red
                spoof_reason="Digital screen lattice or flat image artifact detected",
                head_pose=head_pose,
                challenge_status=challenge_status,
                challenge_prompt=challenge_prompt,
                nose_ray=nose_ray
            )

        # Check 2: Challenge-Response mode active
        if self.challenge_response_enabled and challenge_status is not None:
            if challenge_status == STATUS_PASSED:
                return LivenessResult(
                    is_live=True,
                    ear=current_ear,
                    blinks=total_blinks,
                    texture_score=texture_score,
                    status_text=f"[LIVE: CHALLENGE PASSED] {challenge_prompt}",
                    hud_color=(0, 255, 0),  # Green
                    head_pose=head_pose,
                    challenge_status=challenge_status,
                    challenge_prompt=challenge_prompt,
                    nose_ray=nose_ray
                )
            elif challenge_status == STATUS_TIMEOUT:
                return LivenessResult(
                    is_live=False,
                    ear=current_ear,
                    blinks=total_blinks,
                    texture_score=texture_score,
                    status_text="[SPOOF: CHALLENGE TIMEOUT]",
                    hud_color=(0, 0, 255),  # Red
                    spoof_reason="Failed to respond to dynamic liveness challenge within timeout",
                    head_pose=head_pose,
                    challenge_status=challenge_status,
                    challenge_prompt=challenge_prompt,
                    nose_ray=nose_ray
                )
            else:  # PENDING
                return LivenessResult(
                    is_live=False,
                    ear=current_ear,
                    blinks=total_blinks,
                    texture_score=texture_score,
                    status_text=f"[CHALLENGE] {challenge_prompt}",
                    hud_color=(0, 255, 255),  # Cyan/Yellow
                    spoof_reason="Awaiting active challenge response",
                    head_pose=head_pose,
                    challenge_status=challenge_status,
                    challenge_prompt=challenge_prompt,
                    nose_ray=nose_ray
                )

        # Check 3: Standard Blink-based Liveness Verification
        recent_blink = (
            b_tracker.last_blink_time is not None
            and now - b_tracker.last_blink_time <= self.blink_valid_seconds
        )
        if recent_blink:
            return LivenessResult(
                is_live=True,
                ear=current_ear,
                blinks=total_blinks,
                texture_score=texture_score,
                status_text=f"[LIVE: VERIFIED] Blinks: {total_blinks}",
                hud_color=(0, 255, 0),  # Green
                head_pose=head_pose,
                challenge_status=challenge_status,
                challenge_prompt=challenge_prompt,
                nose_ray=nose_ray
            )

        # Default state: eyes open and texture clear, awaiting verification blink
        return LivenessResult(
            is_live=False,
            ear=current_ear,
            blinks=total_blinks,
            texture_score=texture_score,
            status_text=f"[VERIFYING: BLINK NOW] EAR: {current_ear:.2f}",
            hud_color=(0, 165, 255),  # Orange/Amber
            spoof_reason="Awaiting active blink verification",
            head_pose=head_pose,
            challenge_status=challenge_status,
            challenge_prompt=challenge_prompt,
            nose_ray=nose_ray
        )


    # --------------------------------------------------------------------------
    # PRIVACY PROTECTION (AUTOMATIC BYSTANDER FACE BLUR)
    # --------------------------------------------------------------------------
    def apply_privacy_blur(
        self,
        frame: np.ndarray,
        face_locations: List[Tuple[int, int, int, int]],
        face_names: List[str]
    ) -> np.ndarray:
        """Blur unregistered bystander faces; see privacy.apply_privacy_blur."""
        return apply_privacy_blur(
            frame, face_locations, face_names, enabled=self.privacy_blur_enabled
        )
