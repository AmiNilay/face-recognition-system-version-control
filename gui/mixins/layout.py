"""Main window layout construction (header, panels, status bar)."""

import tkinter as tk
import time
from typing import List
from src.utils import format_ist_timestamp


class LayoutMixin:
    """Main window layout construction (header, panels, status bar)."""

    # --------------------------------------------------------------------------
    # 1. GUI LAYOUT SETUP
    # --------------------------------------------------------------------------
    def setup_gui(self):
        """Construct the visual window layout and control panels using Apple design foundations."""
        self.create_menu()

        # Header Title Bar
        title_frame = tk.Frame(self.root, bg="#1c1c1e", height=65)
        title_frame.pack(fill="x", padx=12, pady=(12, 6))
        title_frame.pack_propagate(False)

        title_container = tk.Frame(title_frame, bg="#1c1c1e")
        title_container.pack(side="left", padx=16, pady=10)

        title_label = tk.Label(
            title_container,
            text="Face Recognition System",
            font=("Segoe UI", 16, "bold"),
            bg="#1c1c1e",
            fg="#f5f5f7"
        )
        title_label.pack(anchor="w")

        subtitle_label = tk.Label(
            title_container,
            text="Biometric Authentication, Anti-Spoofing & Live Attendance",
            font=("Segoe UI", 9),
            bg="#1c1c1e",
            fg="#98989d"
        )
        subtitle_label.pack(anchor="w")

        # IST Live Clock Subtitle Badge
        self.clock_label = tk.Label(
            title_frame,
            text=f"IST: {format_ist_timestamp()}",
            font=("Consolas", 10),
            bg="#28282b",
            fg="#a1a1a6",
            padx=12,
            pady=6
        )
        self.clock_label.pack(side="right", padx=16, pady=14)
        self._update_clock()

        # Main Body Container
        main_container = tk.Frame(self.root, bg="#161618")
        main_container.pack(fill="both", expand=True, padx=12, pady=6)

        # Left Panel: Video Feed & Controls
        left_panel = tk.Frame(main_container, bg="#1c1c1e", highlightthickness=1, highlightbackground="#2c2c2e")
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 6))

        # Video Canvas
        video_frame = tk.Frame(left_panel, bg="#0d0d0e")
        video_frame.pack(padx=12, pady=12, fill="both", expand=True)

        self.video_label = tk.Label(
            video_frame,
            bg="#0d0d0e",
            text="Camera Inactive\nClick 'Start Camera' below",
            font=("Segoe UI", 13),
            fg="#636366"
        )
        self.video_label.pack(fill="both", expand=True)

        # Camera Control Action Buttons
        controls_frame = tk.Frame(left_panel, bg="#1c1c1e")
        controls_frame.pack(pady=(0, 14))

        self.start_btn = tk.Button(
            controls_frame,
            text="Start Camera",
            command=self.start_camera,
            bg="#30d158",
            fg="#000000",
            activebackground="#28b84c",
            activeforeground="#000000",
            font=("Segoe UI", 10, "bold"),
            width=14,
            height=2,
            cursor="hand2",
            relief="flat",
            bd=0
        )
        self.start_btn.grid(row=0, column=0, padx=8)

        self.stop_btn = tk.Button(
            controls_frame,
            text="Stop Camera",
            command=self.stop_camera,
            bg="#ff453a",
            fg="#ffffff",
            activebackground="#d63a31",
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            width=14,
            height=2,
            state="disabled",
            cursor="hand2",
            relief="flat",
            bd=0
        )
        self.stop_btn.grid(row=0, column=1, padx=8)

        self.capture_btn = tk.Button(
            controls_frame,
            text="Capture Face",
            command=self.capture_face,
            bg="#0a84ff",
            fg="#ffffff",
            activebackground="#0071e3",
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            width=14,
            height=2,
            state="disabled",
            cursor="hand2",
            relief="flat",
            bd=0
        )
        self.capture_btn.grid(row=0, column=2, padx=8)

        self.wizard_btn = tk.Button(
            controls_frame,
            text="Face ID Wizard",
            command=self.open_face_id_wizard,
            bg="#af52de",
            fg="#ffffff",
            activebackground="#9b45c7",
            activeforeground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            width=14,
            height=2,
            cursor="hand2",
            relief="flat",
            bd=0
        )
        self.wizard_btn.grid(row=0, column=3, padx=8)

        # Right Panel: Telemetry & Face Management
        right_panel = tk.Frame(main_container, bg="#1c1c1e", width=380, highlightthickness=1, highlightbackground="#2c2c2e")
        right_panel.pack(side="right", fill="both", padx=(6, 0))
        right_panel.pack_propagate(False)

        # Live Detection Telemetry Box
        info_frame = tk.LabelFrame(
            right_panel,
            text="Detection Telemetry",
            bg="#1c1c1e",
            fg="#30d158",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=8
        )
        info_frame.pack(fill="x", padx=12, pady=(12, 6))

        self.info_text = tk.Text(
            info_frame,
            height=8,
            bg="#121214",
            fg="#30d158",
            font=("Consolas", 10),
            wrap="word",
            state="disabled",
            relief="flat",
            padx=8,
            pady=8
        )
        self.info_text.pack(fill="both", expand=True)

        # Enrolled Faces List Panel
        faces_frame = tk.LabelFrame(
            right_panel,
            text="Enrolled Identities",
            bg="#1c1c1e",
            fg="#0a84ff",
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=8
        )
        faces_frame.pack(fill="both", expand=True, padx=12, pady=6)

        list_container = tk.Frame(faces_frame, bg="#1c1c1e")
        list_container.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(list_container)
        scrollbar.pack(side="right", fill="y")

        self.faces_listbox = tk.Listbox(
            list_container,
            yscrollcommand=scrollbar.set,
            bg="#121214",
            fg="#f5f5f7",
            font=("Segoe UI", 10),
            selectmode="single",
            relief="flat",
            highlightthickness=0,
            selectbackground="#0a84ff",
            selectforeground="#ffffff"
        )
        self.faces_listbox.pack(fill="both", expand=True, side="left")
        scrollbar.config(command=self.faces_listbox.yview)

        # Face Management Buttons
        btn_frame = tk.Frame(faces_frame, bg="#1c1c1e")
        btn_frame.pack(pady=10)

        tk.Button(
            btn_frame,
            text="Add Face",
            command=self.add_face_dialog,
            bg="#30d158",
            fg="#000000",
            activebackground="#28b84c",
            activeforeground="#000000",
            font=("Segoe UI", 9, "bold"),
            width=10,
            cursor="hand2",
            relief="flat",
            bd=0
        ).grid(row=0, column=0, padx=4)

        tk.Button(
            btn_frame,
            text="Remove Face",
            command=self.remove_face,
            bg="#2c2c2e",
            fg="#ff453a",
            activebackground="#3a3a3c",
            activeforeground="#ff453a",
            font=("Segoe UI", 9, "bold"),
            width=11,
            cursor="hand2",
            relief="flat",
            bd=0
        ).grid(row=0, column=1, padx=4)

        tk.Button(
            btn_frame,
            text="Refresh",
            command=self.refresh_faces,
            bg="#2c2c2e",
            fg="#0a84ff",
            activebackground="#3a3a3c",
            activeforeground="#0a84ff",
            font=("Segoe UI", 9, "bold"),
            width=10,
            cursor="hand2",
            relief="flat",
            bd=0
        ).grid(row=0, column=2, padx=4)

        # Bottom Status Bar
        self.status_bar = tk.Label(
            self.root,
            text=" Ready",
            bg="#1c1c1e",
            fg="#30d158",
            font=("Segoe UI", 9),
            anchor="w",
            relief="flat",
            padx=8,
            pady=4
        )
        self.status_bar.pack(side="bottom", fill="x")

    def _update_clock(self):
        """Update top-bar clock with current IST time every second."""
        if hasattr(self, 'clock_label') and self.root.winfo_exists():
            self.clock_label.config(text=f"IST: {format_ist_timestamp()}")
            self.root.after(1000, self._update_clock)
