"""Enrolled identity management (load, capture, wizard, add, remove)."""

import tkinter as tk
from tkinter import messagebox, filedialog, simpledialog
from PIL import Image
from src.enrollment import EnrollmentService, EnrollmentError, NO_FACE, MULTIPLE_FACES


class IdentitiesMixin:
    """Enrolled identity management (load, capture, wizard, add, remove)."""

    # --------------------------------------------------------------------------
    # 4. IDENTITY MANAGEMENT
    # --------------------------------------------------------------------------
    def load_faces(self):
        """Load enrolled identities into system and update GUI listbox."""
        if not self.system.load_encodings():
            if self.system.load_known_faces():
                self.system.save_encodings()
        self.refresh_faces()

    def refresh_faces(self):
        """Repopulate the enrolled identities listbox."""
        self.faces_listbox.delete(0, tk.END)
        for i, name in enumerate(self.system.known_face_names, 1):
            self.faces_listbox.insert(tk.END, f"  {i}. {name}")

        if not self.system.known_face_names:
            self.faces_listbox.insert(tk.END, "  (No enrolled identities)")

    def capture_face(self):
        """Enroll a face detected in the live camera frame."""
        if not self.is_running:
            messagebox.showwarning("Warning", "Camera is not active. Click 'Start Camera' first.")
            return

        with self.frame_lock:
            frame = self.latest_raw_frame.copy() if self.latest_raw_frame is not None else None

        if frame is None:
            messagebox.showerror("Error", "No camera frame is currently available. Please wait a moment.")
            return

        name = simpledialog.askstring("Enroll Face", "Enter person's name:")
        if name and name.strip():
            try:
                result = EnrollmentService(self.system, self.db_manager).enroll_from_bgr(name, frame)
            except EnrollmentError as err:
                title = {NO_FACE: "No Face Detected", MULTIPLE_FACES: "Multiple Faces"}.get(err.code, "Error")
                messagebox.showwarning(title, err.message)
                return
            self.refresh_faces()
            messagebox.showinfo("Success", f"Enrolled '{result.name}' successfully.")
            self.update_status(f"Enrolled: {result.name}")
            self.logger.info(f"Enrolled face: {result.name}")

    def open_face_id_wizard(self):
        """Launch the Apple Face ID Multi-Angle Enrollment Wizard modal window."""
        from src.security import SecurityManager
        was_running = self.is_running
        if was_running:
            self.stop_camera()

        name = simpledialog.askstring(
            "Apple Face ID Setup",
            "Enter full name of person to enroll:",
            parent=self.root
        )
        if not name:
            if was_running:
                self.start_camera()
            return

        clean_name = SecurityManager.sanitize_identity_name(name)
        if not clean_name or clean_name == "Unknown":
            messagebox.showerror("Invalid Name", "Please provide a valid alphanumeric name.", parent=self.root)
            if was_running:
                self.start_camera()
            return

        # Launch Face ID Wizard modal dialog
        from gui.face_id_wizard import FaceIDWizardModal
        FaceIDWizardModal(
            parent=self.root,
            system=self.system,
            db_manager=self.db_manager,
            announcer=self.announcer,
            identity_name=clean_name,
            on_complete=self._on_face_id_wizard_complete
        )

    def _on_face_id_wizard_complete(self, success: bool, name: str):
        """Callback triggered when the Face ID modal closes."""
        if success:
            self.refresh_faces()
            self.update_status(f"Face ID enrollment complete for '{name}'")
            messagebox.showinfo(
                "Face ID Setup Complete",
                f"Successfully synthesized multi-angle composite embedding for '{name}'.",
                parent=self.root
            )
        else:
            self.update_status("Face ID enrollment was cancelled.")

    def add_face_dialog(self):
        """Enroll an identity from an image file on disk."""
        file_path = filedialog.askopenfilename(
            title="Select Portrait Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")]
        )
        if file_path:
            name = simpledialog.askstring("Enroll Identity", "Enter person's name:")
            if name and name.strip():
                try:
                    result = EnrollmentService(self.system, self.db_manager).enroll_from_image_file(name, file_path)
                except EnrollmentError as err:
                    messagebox.showerror("Error", err.message)
                    return
                except Exception as err:
                    messagebox.showerror("Error", f"Failed to process image: {err}")
                    return
                self.refresh_faces()
                messagebox.showinfo("Success", f"Enrolled '{result.name}' from file.")
                self.update_status(f"Enrolled: {result.name}")

    def remove_face(self):
        """Delete selected identity from enrolled faces."""
        selection = self.faces_listbox.curselection()
        if not selection:
            messagebox.showwarning("Selection Required", "Please select an identity from the list to remove.")
            return

        selected_text = self.faces_listbox.get(selection[0])
        name = selected_text.split(". ", 1)[1] if ". " in selected_text else selected_text.strip()

        if name == "(No enrolled identities)":
            return

        if messagebox.askyesno("Confirm Deletion", f"Permanently remove '{name}' from enrolled identities?"):
            if self.system.remove_face(name):
                self.db_manager.delete_person(name)
                self.refresh_faces()
                messagebox.showinfo("Success", f"Removed '{name}' from system.")
                self.update_status(f"Removed: {name}")
            else:
                messagebox.showerror("Error", f"Could not remove '{name}'.")
