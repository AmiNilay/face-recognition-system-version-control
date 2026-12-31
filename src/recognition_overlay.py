"""
Overlay / snapshot mixin for FaceRecognitionSystem.

Covers HUD and bounding-box rendering and snapshot saving.
"""

import os
import cv2
import numpy as np

from src.utils import get_ist_filename_timestamp
from src import paths


class OverlayMixin:
    """Frame overlay drawing and snapshot saving."""

    def draw_results(self, frame: np.ndarray):
        """
        Render color-coded bounding boxes, confidence readouts, and liveness HUD onto a frame.

        Color Code:
        - Green (High confidence: >= 70%)
        - Orange (Medium confidence: 50% - 69%)
        - Yellow (Low confidence: < 50%)
        - Red (Unknown / Unregistered)
        """
        # Upscale coordinates by 4 to map back from 0.25 downscaled frame
        scaled_locations = [
            (top * 4, right * 4, bottom * 4, left * 4) 
            for (top, right, bottom, left) in self.face_locations
        ]

        # Apply automated bystander face blur (Privacy Mode) if enabled
        if self.anti_spoof.privacy_blur_enabled:
            self.anti_spoof.apply_privacy_blur(frame, scaled_locations, self.face_names)

        for i, ((top, right, bottom, left), name) in enumerate(zip(scaled_locations, self.face_names)):
            confidence = self.face_confidences[i] if i < len(self.face_confidences) else 0.0

            if name == "Unknown":
                color = (0, 0, 255)       # Red
            elif confidence >= 70.0:
                color = (0, 255, 0)       # Green
            elif confidence >= 50.0:
                color = (0, 165, 255)     # Orange
            else:
                color = (0, 255, 255)     # Yellow

            # Draw bounding rectangle around face
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Draw label banner
            cv2.rectangle(frame, (left, bottom - 50), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 30), font, 0.6, (255, 255, 255), 1)

            if name != "Unknown":
                conf_text = f"{confidence:.1f}%"
                cv2.putText(frame, conf_text, (left + 6, bottom - 10), font, 0.5, (255, 255, 255), 1)

            # Render liveness indicator banner above top bounding box
            liveness = self.face_liveness[i] if i < len(self.face_liveness) else None
            if liveness:
                # 1. Primary status / challenge banner
                cv2.putText(
                    frame,
                    liveness.status_text,
                    (left, max(top - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    liveness.hud_color,
                    1
                )

                # 2. 3D Head Pose Euler angles (Yaw, Pitch, Roll)
                if liveness.head_pose is not None:
                    yaw_val, pitch_val, roll_val = liveness.head_pose
                    pose_text = f"Y:{yaw_val:+.0f} P:{pitch_val:+.0f} R:{roll_val:+.0f}"
                    cv2.putText(
                        frame,
                        pose_text,
                        (left, max(top - 26, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (200, 255, 200),
                        1
                    )

                # 3. 3D projected nose ray vector
                if liveness.nose_ray is not None:
                    p_start, p_end = liveness.nose_ray
                    cv2.arrowedLine(frame, p_start, p_end, (0, 255, 255), 2, tipLength=0.2)

        # Draw HUD text telemetry in top-left corner
        cv2.putText(frame, f"Faces: {len(self.face_locations)}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Enrolled: {len(self.known_face_names)}", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Average confidence display
        valid_confs = [c for c in self.face_confidences if c > 0.0]
        if valid_confs:
            avg_conf = sum(valid_confs) / float(len(valid_confs))
            cv2.putText(frame, f"Avg Confidence: {avg_conf:.1f}%", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if self.anti_spoof.enabled:
            hud_mode = "[ACTIVE]"
            if self.anti_spoof.privacy_blur_enabled:
                hud_mode += " [PRIVACY: ON]"
            cv2.putText(frame, f"Anti-Spoof: {hud_mode}", 
                        (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    def save_frame(self, frame: np.ndarray):
        """Save a snapshot of the current frame with an IST timestamp."""
        directory = str(paths.CAPTURED_IMAGES_DIR)
        os.makedirs(directory, exist_ok=True)
        timestamp = get_ist_filename_timestamp()
        filepath = os.path.join(directory, f"capture_{timestamp}.jpg")
        cv2.imwrite(filepath, frame)
        print(f"[CAPTURE] Snapshot saved: {filepath}")
