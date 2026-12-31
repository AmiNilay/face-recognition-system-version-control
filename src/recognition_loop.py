"""
Interactive camera loop mixin for FaceRecognitionSystem.

Covers the CLI recognition loop and live enrollment from the video feed.
"""

import cv2
import face_recognition
import numpy as np

from src.security import SecurityManager
from src.enrollment import EnrollmentService, EnrollmentError


class CameraLoopMixin:
    """Command-line camera recognition loop and live enrollment."""

    def run_recognition(self, video_source=0):
        """
        Run the interactive command-line recognition loop on a video stream
        using camera resolution and interval settings from config.yaml.

        Args:
            video_source: Camera index (0) or path to video file.
        """
        video_capture = cv2.VideoCapture(video_source)
        video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_width)
        video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_height)
        video_capture.set(cv2.CAP_PROP_FPS, self.cam_fps)
        video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not video_capture.isOpened():
            print(f"[ERROR] Could not open video source: {video_source}")
            return

        print("\n[START] Camera stream initiated.")
        print("Keyboard Controls:")
        print("  - 'Q': Quit")
        print("  - 'S': Save screenshot (IST timestamped)")
        print("  - 'C': Enroll new face live\n")

        frame_count = 0

        while True:
            ret, frame = video_capture.read()
            if not ret:
                print("[ERROR] Failed to read video frame from camera.")
                break

            frame_count += 1

            # Performance Optimization from config: process 1 of every N frames
            if frame_count % self.process_interval == 0:
                # Downscale frame to 25% (1/4 size) for rapid inference
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                # Locate faces using modular detector
                self.face_locations = self.detector.detect_faces(rgb_small_frame)

                if self.face_locations:
                    self.face_encodings = self.encoder.encode_faces(rgb_small_frame, self.face_locations)
                    # Extract 68-point landmarks for anti-spoofing and 3D head pose estimation
                    landmarks_list = face_recognition.face_landmarks(rgb_small_frame, self.face_locations)
                    self.face_names = []
                    self.face_confidences = []
                    self.face_liveness = []
                    h_f, w_f = frame.shape[:2]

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
                else:
                    self.face_encodings = []
                    self.face_names = []
                    self.face_confidences = []
                    self.face_liveness = []

            # Draw visual bounding boxes and HUD stats on full-sized frame
            self.draw_results(frame)
            cv2.imshow("Face Recognition System (CLI Mode) - Press Q to Quit", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'Q' or ESC
                break
            elif key == ord('s'):
                self.save_frame(frame)
            elif key == ord('c'):
                self.capture_new_face(frame)

        video_capture.release()
        cv2.destroyAllWindows()
        print("\n[STOP] Camera closed.")

    def capture_new_face(self, frame: np.ndarray):
        """Enroll a new identity directly from the live video feed."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        temp_locations = self.detector.detect_faces(rgb_frame)

        if not temp_locations:
            print("[WARNING] No face detected in frame. Please reposition.")
            return

        if len(temp_locations) > 1:
            print("[WARNING] Multiple faces detected. Ensure only one person is in view.")
            return

        print("\nEnter name for the detected face: ", end='', flush=True)
        raw_name = input().strip()
        clean_name = SecurityManager.sanitize_identity_name(raw_name)

        if not clean_name:
            print("[ERROR] Invalid name. Only alphanumeric characters are allowed.")
            return

        try:
            result = EnrollmentService(self).enroll_from_rgb(clean_name, rgb_frame)
            print(f"[SUCCESS] Enrolled {result.name} into known faces directory.")
        except EnrollmentError as err:
            print(f"[ERROR] {err.message}")
