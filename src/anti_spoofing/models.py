"""
Shared data structures and constants for the anti-spoofing package.
Module: src/anti_spoofing/models.py
"""

from dataclasses import dataclass
from typing import Optional, Tuple

# ------------------------------------------------------------------------------
# DATA STRUCTURES & CONSTANTS
# ------------------------------------------------------------------------------

class ChallengeType:
    """Supported interactive liveness challenge types."""
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    NOD_DOWN = "NOD_DOWN"
    TILT_UP = "TILT_UP"
    BLINK = "BLINK"

CHALLENGE_PROMPTS = {
    ChallengeType.TURN_LEFT: "TURN HEAD LEFT",
    ChallengeType.TURN_RIGHT: "TURN HEAD RIGHT",
    ChallengeType.NOD_DOWN: "NOD HEAD DOWN",
    ChallengeType.TILT_UP: "TILT HEAD UP",
    ChallengeType.BLINK: "BLINK EYES"
}

STATUS_PENDING = "PENDING"
STATUS_PASSED = "PASSED"
STATUS_TIMEOUT = "TIMEOUT"


@dataclass
class LivenessResult:
    """
    Data structure containing comprehensive liveness diagnostic telemetry.
    """
    is_live: bool
    ear: float
    blinks: int
    texture_score: float
    status_text: str
    hud_color: Tuple[int, int, int]  # BGR format for OpenCV rendering
    spoof_reason: Optional[str] = None
    head_pose: Optional[Tuple[float, float, float]] = None  # (yaw, pitch, roll) in degrees
    challenge_status: Optional[str] = None                  # PENDING, PASSED, TIMEOUT
    challenge_prompt: Optional[str] = None                  # e.g. "TURN HEAD LEFT (3.2s)"
    nose_ray: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None  # ((x1, y1), (x2, y2))
