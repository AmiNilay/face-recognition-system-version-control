"""
Eye Aspect Ratio (EAR) computation and blink state machine.
Module: src/anti_spoofing/blink.py
"""

from typing import Dict, List, Optional, Tuple
import time

import numpy as np


# ------------------------------------------------------------------------------
# 1. BLINK TRACKER STATE MACHINE
# ------------------------------------------------------------------------------

class BlinkTracker:
    """
    State machine tracking temporal eye closure and blink events for a face.
    """
    def __init__(self, min_closed_frames: int = 2):
        self.min_closed_frames = min_closed_frames
        self.closed_frame_count: int = 0
        self.total_blinks: int = 0
        self.last_ear: float = 0.30
        self.last_blink_time: Optional[float] = None

    def update(self, current_ear: float, ear_threshold: float = 0.22,
               now: Optional[float] = None) -> int:
        """
        Update the blink state machine with the latest Eye Aspect Ratio.

        Args:
            current_ear (float): Calculated Eye Aspect Ratio for the current frame.
            ear_threshold (float): Threshold below which eyes are considered closed.
            now (float, optional): Timestamp of this frame (defaults to time.time()).

        Returns:
            int: Updated cumulative blink count.
        """
        self.last_ear = current_ear

        if current_ear < ear_threshold:
            # Eyes are currently closed
            self.closed_frame_count += 1
        else:
            # Eyes are open; check if a complete blink cycle just completed
            if self.closed_frame_count >= self.min_closed_frames:
                self.total_blinks += 1
                self.last_blink_time = time.time() if now is None else now
            self.closed_frame_count = 0

        return self.total_blinks

    def reset(self):
        """Reset the blink tracker state."""
        self.closed_frame_count = 0
        self.total_blinks = 0
        self.last_ear = 0.30
        self.last_blink_time = None


def compute_ear(eye_landmarks: List[Tuple[int, int]]) -> float:
    """
    Calculate the Eye Aspect Ratio (EAR) from 6 landmark coordinate pairs.

    Points layout for 6-point eye contour:
    p0: outer corner, p3: inner corner
    p1, p2: upper eyelid points
    p5, p4: lower eyelid points

    Formula:
        EAR = (||p1 - p5|| + ||p2 - p4||) / (2.0 * ||p0 - p3||)

    Args:
        eye_landmarks: List of (x, y) coordinate tuples with length >= 6.

    Returns:
        float: Eye Aspect Ratio value (typically 0.15 - 0.38).
    """
    if not eye_landmarks or len(eye_landmarks) < 6:
        return 0.0

    pts = np.array(eye_landmarks, dtype=np.float32)

    # Vertical distances between upper and lower eyelids
    dist_vertical_1 = float(np.linalg.norm(pts[1] - pts[5]))
    dist_vertical_2 = float(np.linalg.norm(pts[2] - pts[4]))

    # Horizontal distance between lateral eye corners
    dist_horizontal = float(np.linalg.norm(pts[0] - pts[3]))

    if dist_horizontal <= 1e-6:
        return 0.0

    ear = (dist_vertical_1 + dist_vertical_2) / (2.0 * dist_horizontal)
    return float(ear)

def extract_average_ear(facial_landmarks: Dict[str, List[Tuple[int, int]]]) -> float:
    """
    Extract eye landmarks and compute mean Eye Aspect Ratio across both eyes.

    Args:
        facial_landmarks: Dictionary containing 'left_eye' and 'right_eye' keys.

    Returns:
        float: Mean EAR across both eyes, or 0.0 if landmarks are unavailable.
    """
    left_eye = facial_landmarks.get('left_eye', [])
    right_eye = facial_landmarks.get('right_eye', [])

    left_ear = compute_ear(left_eye) if len(left_eye) >= 6 else 0.0
    right_ear = compute_ear(right_eye) if len(right_eye) >= 6 else 0.0

    if left_ear > 0.0 and right_ear > 0.0:
        return (left_ear + right_ear) / 2.0
    elif left_ear > 0.0:
        return left_ear
    elif right_ear > 0.0:
        return right_ear
    return 0.0
