"""Top menu bar construction."""

import tkinter as tk
from PIL import Image


class MenuMixin:
    """Top menu bar construction."""

    # --------------------------------------------------------------------------
    # 2. MENU BAR SETUP
    # --------------------------------------------------------------------------
    def create_menu(self):
        """Configure the top window application menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        # File Menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Face ID Multi-Angle Enrollment Wizard", command=self.open_face_id_wizard)
        file_menu.add_command(label="Enroll Face from Image File", command=self.add_face_dialog)
        file_menu.add_separator()
        file_menu.add_command(label="Generate Executive Attendance Report (HTML)", command=self.generate_attendance_report)
        file_menu.add_command(label="Export Recognition History (CSV)", command=self.export_recognition_history)
        file_menu.add_command(label="Export Database Attendance Logs", command=self.export_logs)
        file_menu.add_separator()
        file_menu.add_command(label="Clear Recognition History", command=self.clear_history)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_closing)

        # View Menu
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Recognition History", command=self.show_history)
        view_menu.add_command(label="Database History", command=self.show_db_history)
        view_menu.add_command(label="Enrolled Faces Gallery", command=self.show_gallery)
        view_menu.add_separator()
        view_menu.add_command(label="Today's Recognitions (IST)", command=self.show_today_history)

        # Settings Menu
        settings_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Settings", menu=settings_menu)
        self.auto_save_var = tk.BooleanVar(value=True)
        settings_menu.add_checkbutton(
            label="Auto-save History to Disk",
            variable=self.auto_save_var,
            command=self.toggle_auto_save
        )
        anti_spoof_enabled = bool(getattr(getattr(self.system, 'anti_spoof', None), 'enabled', True))
        self.anti_spoof_var = tk.BooleanVar(value=anti_spoof_enabled)
        settings_menu.add_checkbutton(
            label="Anti-Spoofing (Liveness Verification)",
            variable=self.anti_spoof_var,
            command=self.toggle_anti_spoofing
        )
        privacy_blur_enabled = bool(getattr(getattr(self.system, 'anti_spoof', None), 'privacy_blur_enabled', False))
        self.privacy_blur_var = tk.BooleanVar(value=privacy_blur_enabled)
        settings_menu.add_checkbutton(
            label="Privacy Mode (Blur Unknown Bystanders)",
            variable=self.privacy_blur_var,
            command=self.toggle_privacy_blur
        )
        head_pose_enabled = bool(getattr(getattr(self.system, 'anti_spoof', None), 'head_pose_enabled', True))
        self.head_pose_var = tk.BooleanVar(value=head_pose_enabled)
        settings_menu.add_checkbutton(
            label="3D Head Pose Estimation (solvePnP)",
            variable=self.head_pose_var,
            command=self.toggle_head_pose
        )
        challenge_enabled = bool(getattr(getattr(self.system, 'anti_spoof', None), 'challenge_response_enabled', False))
        self.challenge_var = tk.BooleanVar(value=challenge_enabled)
        settings_menu.add_checkbutton(
            label="Interactive Challenge-Response Mode",
            variable=self.challenge_var,
            command=self.toggle_challenge_response
        )
        audio_enabled = bool(getattr(self, 'announcer', None) and self.announcer.enabled)
        self.audio_var = tk.BooleanVar(value=audio_enabled)
        settings_menu.add_checkbutton(
            label="Voice Announcements (Text-to-Speech)",
            variable=self.audio_var,
            command=self.toggle_audio
        )
        motion_enabled = bool(getattr(getattr(self.system, 'motion_detector', None), 'enabled', False))
        self.motion_var = tk.BooleanVar(value=motion_enabled)
        settings_menu.add_checkbutton(
            label="Motion Gating (Power Save Mode)",
            variable=self.motion_var,
            command=self.toggle_motion_gating
        )
        webhook_enabled = bool(getattr(getattr(self.system, 'webhook_dispatcher', None), 'enabled', False))
        self.webhook_var = tk.BooleanVar(value=webhook_enabled)
        settings_menu.add_checkbutton(
            label="Security Webhook Alerts",
            variable=self.webhook_var,
            command=self.toggle_webhooks
        )
        settings_menu.add_command(label="Configure Webhook Endpoint...", command=self.configure_webhook_dialog)
        settings_menu.add_separator()
        settings_menu.add_command(label="Set Recognition Cooldown...", command=self.set_cooldown)

        # Help Menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="About System", command=self.show_about)
