"""
Graphical User Interface (GUI) Application Module

This module implements the primary desktop user interface for the Face Recognition System.
Built with Tkinter, it provides:
1. Real-time video rendering with thread-safe UI scheduling.
2. Live face detection telemetry and confidence scoring indicators.
3. Enrolled identity management (live camera enrollment, image import, deletion).
4. Recognition history viewer and database log viewer.
5. Exporting attendance logs to CSV with Indian Standard Time (IST) timestamps.
6. Clean, professional dark theme styling without emojis.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import cv2
from PIL import Image, ImageTk
import threading
import os
import sys
import time
from pathlib import Path
from datetime import datetime
import csv
import logging
import numpy as np
from typing import Optional, List, Dict, Any

# Ensure parent directory is in Python module search path
sys.path.append(str(Path(__file__).parent.parent))

from src.face_recognition_system import FaceRecognitionSystem
from src.database_manager import DatabaseManager
from src.audio_announcer import AudioAnnouncer
from src.enrollment import EnrollmentService, EnrollmentError, NO_FACE, MULTIPLE_FACES
from src import paths
from src.reporting import AttendanceReporter
from src.utils import (
    load_config, 
    setup_logging, 
    get_ist_now, 
    format_ist_timestamp, 
    get_ist_date_string, 
    get_ist_filename_timestamp
)

from gui.mixins.layout import LayoutMixin
from gui.mixins.menu import MenuMixin
from gui.mixins.camera import CameraMixin
from gui.mixins.settings import SettingsMixin
from gui.mixins.identities import IdentitiesMixin
from gui.mixins.history import HistoryMixin
from gui.mixins.gallery_export import GalleryExportMixin

class FaceRecognitionGUI(
    LayoutMixin,
    MenuMixin,
    CameraMixin,
    SettingsMixin,
    IdentitiesMixin,
    HistoryMixin,
    GalleryExportMixin,
):
    """
    Main Tkinter Desktop Dashboard for Face Recognition & History Tracking.
    """

    def __init__(self):
        """Initialize the GUI application window and system dependencies."""
        self.root = tk.Tk()
        self.root.title("Face Recognition System - Professional Edition")
        self.root.geometry("1200x720")
        self.root.minsize(1000, 650)
        self.root.configure(bg="#161618")

        # Initialize logging with IST timestamps
        setup_logging()
        self.logger = logging.getLogger("FaceRecognitionSystem")

        # Core operational components
        self.system = FaceRecognitionSystem()
        self.db_manager = DatabaseManager()
        self.config = load_config()
        self.announcer = AudioAnnouncer(self.config)
        self.reporter = AttendanceReporter(self.db_manager)

        # Camera streaming state & thread-safe synchronization
        self.is_running: bool = False
        self.video_thread: Optional[threading.Thread] = None
        self.frame_lock: threading.Lock = threading.Lock()
        self.latest_display_frame: Optional[np.ndarray] = None
        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_telemetry: Dict[str, Any] = {}
        self.current_photo: Optional[ImageTk.PhotoImage] = None

        # Recognition tracking & cooldown management
        self.recognition_history: List[Dict[str, str]] = []
        self.last_recognized: Dict[str, datetime] = {}
        # Cooldown prevents repeatedly logging the same person within N seconds
        self.recognition_cooldown: int = int(
            self.config.get('ui', {}).get('cooldown_seconds', 5)
        )

        # Local history file persistence
        self.auto_save_enabled: bool = True
        self.history_file: str = self.config.get('storage', {}).get(
            'history_file', str(paths.HISTORY_FILE)
        )

        # Setup user interface layout and menus
        self.setup_gui()

        # Load enrolled identities from disk
        self.load_faces()

        # Load previous recognition history records
        self.load_history()


    def on_closing(self):
        """Gracefully release camera and close application window."""
        if messagebox.askyesno("Quit Application", "Are you sure you want to quit?"):
            if self.recognition_history and self.auto_save_enabled:
                self.save_history()
            self.stop_camera()
            if self.video_thread and self.video_thread.is_alive():
                self.video_thread.join(timeout=1.0)
            self.logger.info("Application terminated cleanly")
            self.root.destroy()

    def run(self):
        """Launch the Tkinter main event loop."""
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.root.mainloop()

def main():
    """Main function entry point for GUI."""
    app = FaceRecognitionGUI()
    app.run()

if __name__ == "__main__":
    main()
