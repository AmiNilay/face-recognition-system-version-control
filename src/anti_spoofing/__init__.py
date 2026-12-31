"""
Biometric Anti-Spoofing & Liveness Detection Engine
Module: src/anti_spoofing.py

This module implements multi-layered 2026 biometric liveness verification,
3D head pose estimation, interactive challenge-response, and privacy protection:
1. Eye Aspect Ratio (EAR) Blink Detection: Defeats static printed photo attacks
   by measuring dynamic eyelid movement and blink cycles.
2. Screen Moiré & Frequency Analysis: Defeats digital screen replays (smartphones,
   tablets, monitors) by analyzing 2D Fourier Transform frequency spectrums.
3. 3D Head Pose Estimation (solvePnP): Solves the Perspective-n-Point problem
   mapping 2D facial landmarks onto a canonical 3D anthropometric skull model
   to determine 3D orientation (Yaw, Pitch, Roll) and project a 3D nose ray.
4. Interactive Challenge-Response: Defeats prerecorded deepfake video replay loops
   by issuing randomized temporal challenges (e.g. turn head left/right, nod down)
   with strict timeout expiration.
5. Automated Bystander Face Blur (Privacy Mode): Automatically applies Gaussian
   blur to unregistered faces for GDPR/privacy compliance.
6. Zero emojis across all code, HUD readouts, and logs. Developer: Nilay Naha.

Mathematical Foundations for Beginners:
- Eye Aspect Ratio (Soukupova & Cech, 2016):
  EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
  When eyes are open, EAR is typically between 0.25 and 0.38.
  During a blink, EAR rapidly drops below 0.20 and recovers.

- Fourier Frequency Analysis:
  Digital screens contain regular RGB sub-pixel lattices that produce high-frequency
  interference patterns (moiré patterns) in the 2D FFT magnitude spectrum.
  Natural human skin exhibits smooth, continuous diffuse scattering without
  periodic frequency spikes.

- Perspective-n-Point (PnP) 3D Head Pose:
  Estimates the rotation vector (rvec) and translation vector (tvec) of the head
  relative to the camera coordinate system by minimizing reprojection error between
  known 3D facial landmarks (nose tip, chin, eye corners, mouth corners) and their
  2D camera image coordinates:
  s * [u, v, 1]^T = K * [R | t] * [X, Y, Z, 1]^T
  Euler angles (Yaw, Pitch, Roll) are derived via RQ-decomposition of the rotation matrix.
"""

from .blink import BlinkTracker, compute_ear, extract_average_ear
from .challenge import ChallengeResponseTracker
from .engine import AntiSpoofEngine
from .head_pose import MODEL_POINTS_6, estimate_head_pose, extract_6_landmarks
from .models import (
    CHALLENGE_PROMPTS,
    STATUS_PASSED,
    STATUS_PENDING,
    STATUS_TIMEOUT,
    ChallengeType,
    LivenessResult,
)
from .privacy import apply_privacy_blur
from .texture import analyze_texture_frequency

__all__ = [
    "AntiSpoofEngine",
    "BlinkTracker",
    "ChallengeResponseTracker",
    "ChallengeType",
    "CHALLENGE_PROMPTS",
    "STATUS_PENDING",
    "STATUS_PASSED",
    "STATUS_TIMEOUT",
    "MODEL_POINTS_6",
    "LivenessResult",
    "compute_ear",
    "extract_average_ear",
    "analyze_texture_frequency",
    "extract_6_landmarks",
    "estimate_head_pose",
    "apply_privacy_blur",
]
