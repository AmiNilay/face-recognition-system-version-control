"""Camera capture thread, frame rendering and detection telemetry."""

import tkinter as tk
from tkinter import messagebox
import cv2
from PIL import Image, ImageTk
import threading
import sys
import time
import logging
from typing import Optional, Dict, Any


class CameraMixin:
    """Camera capture thread, frame rendering and detection telemetry."""

    # --------------------------------------------------------------------------
    # 3. CAMERA & THREAD-SAFE VIDEO PIPELINE
    # --------------------------------------------------------------------------
    def _open_camera(self, device_index: int) -> Optional[cv2.VideoCapture]:
        """
        Helper method to open a video capture device reliably across platforms.
        On Windows, attempts cv2.CAP_DSHOW first to avoid MSMF threading deadlocks.
        """
        if sys.platform.startswith("win"):
            try:
                cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
                if cap.isOpened():
                    return cap
                cap.release()
            except Exception as dshow_err:
                self.logger.debug(f"DirectShow open attempt: {dshow_err}")

        try:
            cap = cv2.VideoCapture(device_index)
            if cap.isOpened():
                return cap
            cap.release()
        except Exception as cap_err:
            self.logger.error(f"Error opening camera with default backend: {cap_err}")

        return None

    def start_camera(self):
        """Initiate video capture in a dedicated background worker thread."""
        if self.is_running:
            return

        self.is_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.capture_btn.config(state="normal")
        self.update_status("Connecting to camera device...")

        # Spawn video capture loop in background daemon thread
        # Crucial Rule: cv2.VideoCapture is opened, read, and released entirely inside the worker thread
        self.video_thread = threading.Thread(target=self.video_loop, daemon=True)
        self.video_thread.start()

        # Start thread-safe UI update polling loop on the main Tkinter thread
        self.root.after(30, self._render_ui_loop)

    def stop_camera(self):
        """Gracefully signal camera worker thread to stop and restore UI controls."""
        self.is_running = False

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.capture_btn.config(state="disabled")

        self.video_label.config(image="", text="Camera Inactive\nClick 'Start Camera' below", fg="#666666")
        self.current_photo = None
        with self.frame_lock:
            self.latest_display_frame = None
            self.latest_raw_frame = None

        self.update_status("Camera stream stopped")
        self.logger.info("Camera stopped")

    def _handle_camera_error(self, err_msg: str):
        """Notify user and reset camera controls when camera encounters an unrecoverable error."""
        self.stop_camera()
        messagebox.showerror("Camera Error", err_msg)
        self.update_status(f"Camera Error: {err_msg}")

    def video_loop(self):
        """
        Background worker thread executing video decoding and face recognition.

        Threading Rule:
        1. All OpenCV hardware access (VideoCapture.open, read, release) stays in this thread.
        2. Zero Tkinter/ImageTk widgets or objects are accessed from this thread.
        3. Decoded RGB frames and telemetry dictionaries are placed into a thread-safe buffer
           protected by self.frame_lock for consumption by the main thread.
        """
        import face_recognition

        device_index = int(self.config.get('camera', {}).get('device', 0))
        cap = self._open_camera(device_index)

        if cap is None or not cap.isOpened():
            self.logger.error(f"Could not open camera device {device_index}")
            self.root.after(
                0, 
                self._handle_camera_error, 
                f"Could not access camera device {device_index}!\nPlease verify your camera is connected and not in use."
            )
            return

        # Configure camera capture properties
        try:
            cam_w = int(self.config.get('camera', {}).get('width', 640))
            cam_h = int(self.config.get('camera', {}).get('height', 480))
            cam_fps = int(self.config.get('camera', {}).get('fps', 30))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
            cap.set(cv2.CAP_PROP_FPS, cam_fps)
        except Exception as prop_err:
            self.logger.warning(f"Could not set camera properties: {prop_err}")

        self.logger.info("Camera started")
        self.root.after(0, lambda: self.update_status("Camera stream active"))

        frame_count = 0
        consecutive_read_failures = 0
        process_interval = int(self.config.get('face_recognition', {}).get('process_interval', 3))

        try:
            while self.is_running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures > 15:
                        self.logger.error("Camera read stream lost or disconnected")
                        self.root.after(
                            0, 
                            self._handle_camera_error, 
                            "Camera stream disconnected or stopped responding."
                        )
                        break
                    time.sleep(0.02)
                    continue

                consecutive_read_failures = 0
                frame_count += 1

                if frame_count == 1 or frame_count % 30 == 0:
                    self.logger.debug(f"Camera frame #{frame_count} captured successfully: shape={frame.shape}")

                # Keep untouched raw copy for facial enrollment capture
                raw_frame = frame.copy()

                # Process face recognition every Nth frame to optimize CPU load
                if frame_count % process_interval == 0:
                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                    locations = face_recognition.face_locations(
                        rgb_small_frame,
                        number_of_times_to_upsample=1,
                        model="hog"
                    )
                    self.system.face_locations = locations

                    if locations:
                        self.logger.debug(f"Frame #{frame_count}: Detected {len(locations)} face location(s)")
                        encodings = face_recognition.face_encodings(
                            rgb_small_frame,
                            locations,
                            num_jitters=1
                        )
                        # Extract 68 facial landmarks for Eye Aspect Ratio & blink verification
                        landmarks_list = face_recognition.face_landmarks(rgb_small_frame, locations)

                        self.system.face_encodings = encodings
                        self.system.face_names = []
                        self.system.face_confidences = []
                        self.system.face_liveness = []

                        h_f, w_f = frame.shape[:2]

                        for i, enc in enumerate(encodings):
                            name, conf = self.system.recognize_face(enc)
                            self.system.face_names.append(name)
                            self.system.face_confidences.append(conf)

                            # Crop face region from full frame for screen moire texture analysis
                            top_s, right_s, bottom_s, left_s = locations[i]
                            y1, y2 = max(0, top_s * 4), min(h_f, bottom_s * 4)
                            x1, x2 = max(0, left_s * 4), min(w_f, right_s * 4)
                            face_crop = frame[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else None

                            lms = landmarks_list[i] if i < len(landmarks_list) else None
                            liveness_res = self.system.anti_spoof.verify_liveness(
                                name, face_crop, lms, frame_shape=frame.shape[:2], scale=4.0
                            )
                            self.system.face_liveness.append(liveness_res)

                            self.logger.debug(
                                f"Subject '{name}': {conf:.1f}% match | Liveness: {liveness_res.status_text}"
                            )

                            # Anti-Spoofing Security Gate: Only log attendance when confirmed LIVE
                            if name != "Unknown" and conf >= 50.0 and liveness_res.is_live:
                                self.add_recognition_to_history(name, conf)
                                if hasattr(self, 'announcer') and self.announcer is not None:
                                    self.announcer.announce_recognition(name)
                                try:
                                    self.db_manager.log_recognition(name, conf / 100.0)
                                except Exception as log_err:
                                    self.logger.warning(f"Database logging warning: {log_err}")
                    else:
                        self.system.face_encodings = []
                        self.system.face_names = []
                        self.system.face_confidences = []
                        self.system.face_liveness = []

                # Render overlays onto display frame copy
                display_frame = frame.copy()
                self.system.draw_results(display_frame)

                # Prepare frame for Tkinter rendering (BGR -> RGB)
                frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

                # Package safe snapshot for main UI thread
                with self.frame_lock:
                    self.latest_display_frame = frame_rgb
                    self.latest_raw_frame = raw_frame
                    self.latest_telemetry = {
                        'names': list(self.system.face_names),
                        'locations': list(self.system.face_locations),
                        'confidences': list(self.system.face_confidences),
                        'liveness': [r.status_text for r in self.system.face_liveness],
                        'poses': [r.head_pose for r in self.system.face_liveness],
                        'challenges': [r.challenge_prompt for r in self.system.face_liveness]
                    }

                # Yield CPU briefly to prevent thread starvation
                time.sleep(0.01)

        except Exception as loop_err:
            self.logger.error(f"Error in video loop: {loop_err}")
        finally:
            try:
                cap.release()
            except Exception:
                pass
            self.logger.info("Camera capture hardware released")

    def _render_ui_loop(self):
        """
        Main-thread consumer updating video canvas and telemetry.
        Runs periodically on the Tkinter main event loop via root.after().
        """
        if not self.is_running:
            return

        frame_rgb = None
        telemetry = None

        with self.frame_lock:
            if self.latest_display_frame is not None:
                frame_rgb = self.latest_display_frame
                self.latest_display_frame = None
                telemetry = self.latest_telemetry

        if frame_rgb is not None:
            try:
                h, w = frame_rgb.shape[:2]
                max_width = 750
                if w > max_width:
                    ratio = max_width / float(w)
                    frame_rgb = cv2.resize(frame_rgb, (max_width, int(h * ratio)))

                pil_image = Image.fromarray(frame_rgb)
                # Create ImageTk.PhotoImage strictly on the MainThread!
                self.current_photo = ImageTk.PhotoImage(image=pil_image)
                self.video_label.config(image=self.current_photo, text="")
            except Exception as render_err:
                self.logger.debug(f"Render warning: {render_err}")

        if telemetry is not None:
            self._update_detection_telemetry(telemetry)

        # Schedule next tick on main event loop
        self.root.after(30, self._render_ui_loop)

    def _update_detection_telemetry(self, telemetry: Dict[str, Any]):
        """Update detection telemetry text panel safely on the main thread."""
        try:
            self.info_text.config(state="normal")
            self.info_text.delete("1.0", tk.END)

            names = telemetry.get('names', [])
            locations = telemetry.get('locations', [])
            confidences = telemetry.get('confidences', [])
            liveness_list = telemetry.get('liveness', [])
            poses = telemetry.get('poses', [])
            challenges = telemetry.get('challenges', [])

            count = len(locations)
            if count == 0:
                self.info_text.insert("1.0", "Status: Monitoring feed...\nNo faces detected in view.")
            else:
                info_lines = [f"Faces in View: {count}", "=" * 32]

                for i, name in enumerate(names):
                    conf = confidences[i] if i < len(confidences) else 0.0
                    live_str = liveness_list[i] if i < len(liveness_list) else ""
                    pose = poses[i] if i < len(poses) else None
                    chal = challenges[i] if i < len(challenges) else None

                    if name != "Unknown":
                        if conf >= 70.0:
                            level = "[HIGH]  "
                        elif conf >= 50.0:
                            level = "[MEDIUM]"
                        else:
                            level = "[LOW]   "
                        info_lines.append(f"{level} {name} ({conf:.1f}%)")
                    else:
                        info_lines.append("[UNKNOWN] Unregistered Subject")

                    if live_str:
                        info_lines.append(f"  {live_str}")
                    if pose:
                        info_lines.append(f"  Pose: Y:{pose[0]:+.0f} P:{pose[1]:+.0f} R:{pose[2]:+.0f}")
                    if chal:
                        info_lines.append(f"  Task: {chal}")

                # Show average confidence score
                valid_confs = [c for c in confidences if c > 0.0]
                if valid_confs:
                    avg = sum(valid_confs) / float(len(valid_confs))
                    info_lines.append("=" * 32)
                    info_lines.append(f"Mean Confidence: {avg:.1f}%")

                self.info_text.insert("1.0", "\n".join(info_lines))

            self.info_text.config(state="disabled")
        except Exception:
            pass

    def update_detection_info(self):
        """Backward compatibility wrapper for updating detection telemetry."""
        if hasattr(self, 'latest_telemetry'):
            self._update_detection_telemetry(self.latest_telemetry)
