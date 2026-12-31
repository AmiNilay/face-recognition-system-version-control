"""Feature toggles, webhook/report dialogs, cooldown, about and status helpers."""

from tkinter import messagebox, simpledialog
import time
import logging
from src import paths


class SettingsMixin:
    """Feature toggles, webhook/report dialogs, cooldown, about and status helpers."""

    def toggle_anti_spoofing(self):
        """Toggle biometric anti-spoofing liveness verification."""
        self.system.anti_spoof.enabled = self.anti_spoof_var.get()
        state = "Enabled" if self.system.anti_spoof.enabled else "Disabled"
        self.update_status(f"Anti-Spoofing: {state}")
        self.logger.info(f"Anti-Spoofing liveness toggled: {state}")

    def toggle_privacy_blur(self):
        """Toggle automated bystander face blurring."""
        self.system.anti_spoof.privacy_blur_enabled = self.privacy_blur_var.get()
        state = "Enabled" if self.system.anti_spoof.privacy_blur_enabled else "Disabled"
        self.update_status(f"Privacy Mode (Bystander Blur): {state}")
        self.logger.info(f"Privacy Mode toggled: {state}")

    def toggle_head_pose(self):
        """Toggle 3D head pose estimation."""
        self.system.anti_spoof.head_pose_enabled = self.head_pose_var.get()
        state = "Enabled" if self.system.anti_spoof.head_pose_enabled else "Disabled"
        self.update_status(f"3D Head Pose: {state}")
        self.logger.info(f"3D Head Pose estimation toggled: {state}")

    def toggle_challenge_response(self):
        """Toggle interactive anti-spoofing challenge-response mode."""
        self.system.anti_spoof.challenge_response_enabled = self.challenge_var.get()
        state = "Enabled" if self.system.anti_spoof.challenge_response_enabled else "Disabled"
        self.update_status(f"Challenge-Response: {state}")
        self.logger.info(f"Challenge-Response mode toggled: {state}")

    def toggle_audio(self):
        """Toggle offline voice announcement synthesizer."""
        if hasattr(self, 'announcer') and self.announcer is not None:
            self.announcer.set_enabled(self.audio_var.get())
            state = "Enabled" if self.announcer.enabled else "Disabled"
            self.update_status(f"Voice Announcements: {state}")
            self.logger.info(f"Voice Announcements toggled: {state}")

    def toggle_motion_gating(self):
        """Toggle motion-triggered frame analysis to optimize idle compute."""
        self.system.motion_detector.enabled = self.motion_var.get()
        state = "Enabled" if self.system.motion_detector.enabled else "Disabled"
        self.update_status(f"Motion Gating: {state}")
        self.logger.info(f"Motion detection gating toggled: {state}")

    def toggle_webhooks(self):
        """Toggle outbound security webhook alerts."""
        self.system.webhook_dispatcher.enabled = self.webhook_var.get()
        state = "Enabled" if self.system.webhook_dispatcher.enabled else "Disabled"
        self.update_status(f"Webhook Alerts: {state}")
        self.logger.info(f"Security Webhook Alerts toggled: {state}")

    def configure_webhook_dialog(self):
        """Prompt user to add or update an outbound webhook URL."""
        current_endpoints = ", ".join(self.system.webhook_dispatcher.endpoints)
        url = simpledialog.askstring(
            "Webhook Configuration",
            f"Enter target webhook endpoint URL:\n(Currently: {current_endpoints or 'None'})",
            parent=self.root
        )
        if url and url.strip():
            clean_url = url.strip()
            self.system.webhook_dispatcher.add_endpoint(clean_url)
            self.system.webhook_dispatcher.enabled = True
            self.webhook_var.set(True)
            self.update_status(f"Added webhook endpoint: {clean_url}")
            messagebox.showinfo("Webhook Added", f"Webhook registered:\n{clean_url}\nAlerts will now be sent on unknown subjects or spoof events.")

    def generate_attendance_report(self):
        """Generate and export presentation-grade Apple-style attendance report in HTML."""
        try:
            summary = self.reporter.generate_daily_summary()
            report_path = self.reporter.export_html(summary, str(paths.DATA_DIR / "attendance_report.html"))
            messagebox.showinfo(
                "Report Generated",
                f"Executive Attendance Report created successfully:\n\n{report_path}\n\n"
                f"Present: {summary['total_present']} / {summary['total_enrolled']} ({summary['attendance_rate']}%)"
            )
            self.update_status(f"Generated report: {report_path}")
        except Exception as err:
            messagebox.showerror("Report Error", f"Failed to generate attendance report: {err}")

    def toggle_auto_save(self):
        """Toggle auto-save state."""
        self.auto_save_enabled = self.auto_save_var.get()
        state = "enabled" if self.auto_save_enabled else "disabled"
        self.update_status(f"Auto-save {state}")

    def set_cooldown(self):
        """Configure recognition cooldown period in seconds."""
        cooldown = simpledialog.askinteger(
            "Configure Cooldown",
            "Enter cooldown period in seconds (1-60):",
            initialvalue=self.recognition_cooldown,
            minvalue=1,
            maxvalue=60
        )
        if cooldown:
            self.recognition_cooldown = cooldown
            messagebox.showinfo("Success", f"Recognition cooldown set to {cooldown} seconds.")

    def show_about(self):
        """Display about information."""
        about_text = (
            "Face Recognition System v2.0\n"
            "Indian Standard Time (IST) Edition\n\n"
            "Key Capabilities:\n"
            "  [+] Real-time multi-face detection (HOG / Haar)\n"
            "  [+] 128-dimensional deep metric embeddings\n"
            "  [+] Color-coded confidence feedback\n"
            "  [+] Relational SQLite database attendance logging\n"
            "  [+] Thread-safe Tkinter desktop architecture\n"
            "  [+] 2026 Anti-Spoofing and Security Architecture\n\n"
            "Developer: Nilay Naha\n"
            "License: MIT License"
        )
        messagebox.showinfo("About Face Recognition System", about_text)

    def update_status(self, message: str):
        """Update bottom status bar message."""
        self.status_bar.config(text=f"  {message}")
