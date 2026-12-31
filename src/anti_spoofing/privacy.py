"""
Automatic bystander face blur (privacy mode).
Module: src/anti_spoofing/privacy.py
"""

from typing import List, Tuple

import cv2
import numpy as np


def apply_privacy_blur(
    frame: np.ndarray,
    face_locations: List[Tuple[int, int, int, int]],
    face_names: List[str],
    enabled: bool = True
) -> np.ndarray:
    """
    Apply Gaussian blurring to unregistered bystanders or background faces.

    Args:
        frame (np.ndarray): Video frame (modified in-place).
        face_locations (list): Scaled (top, right, bottom, left) tuples.
        face_names (list): Recognition labels corresponding to face_locations.

    Returns:
        np.ndarray: Frame with bystander faces blurred.
    """
    if not enabled:
        return frame

    h_frame, w_frame = frame.shape[:2]

    for (top, right, bottom, left), name in zip(face_locations, face_names):
        if name == "Unknown":
            y1 = max(0, min(h_frame - 1, top))
            y2 = max(0, min(h_frame, bottom))
            x1 = max(0, min(w_frame - 1, left))
            x2 = max(0, min(w_frame, right))

            if y2 > y1 and x2 > x1:
                face_roi = frame[y1:y2, x1:x2]
                blurred_roi = cv2.GaussianBlur(face_roi, (51, 51), 30)
                frame[y1:y2, x1:x2] = blurred_roi

                cv2.putText(
                    frame,
                    "[PRIVACY BLUR]",
                    (x1 + 4, max(y1 + 18, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1
                )

    return frame
