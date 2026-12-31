"""Recognition history recording, persistence and history viewers."""

import tkinter as tk
from tkinter import ttk
import os
import time
from pathlib import Path
import csv
from src.utils import get_ist_now, format_ist_timestamp, get_ist_date_string


class HistoryMixin:
    """Recognition history recording, persistence and history viewers."""

    # --------------------------------------------------------------------------
    # 5. RECOGNITION HISTORY & REPORTING (IST)
    # --------------------------------------------------------------------------
    def add_recognition_to_history(self, name: str, confidence: float):
        """
        Record a recognition event with cooldown deduplication in IST.
        """
        now_ist = get_ist_now()

        # Cooldown check: prevent duplicate logs for same person within cooldown window
        if name in self.last_recognized:
            elapsed = (now_ist - self.last_recognized[name]).total_seconds()
            if elapsed < self.recognition_cooldown:
                return

        self.last_recognized[name] = now_ist

        record = {
            'name': name,
            'date': get_ist_date_string(now_ist),
            'time': now_ist.strftime("%H:%M:%S IST"),
            'timestamp': format_ist_timestamp(now_ist),
            'confidence': f"{confidence:.1f}%"
        }
        self.recognition_history.append(record)

        if self.auto_save_enabled:
            self.save_history()

    def save_history(self):
        """Persist recognition history records to CSV."""
        try:
            Path(self.history_file).parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, 'w', newline='', encoding='utf-8') as f:
                if self.recognition_history:
                    fieldnames = ['name', 'date', 'time', 'timestamp', 'confidence']
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.recognition_history)
        except Exception as err:
            self.logger.error(f"Error saving history: {err}")

    def load_history(self):
        """Load historical records from CSV."""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    self.recognition_history = list(reader)
            except Exception as err:
                self.logger.error(f"Error loading history: {err}")

    def show_history(self):
        """Display recognition history modal dialog."""
        window = tk.Toplevel(self.root)
        window.title("Recognition History (IST)")
        window.geometry("900x550")
        window.configure(bg="#2b2b2b")

        title = tk.Label(
            window,
            text="Recognition History Records (IST)",
            font=("Arial", 16, "bold"),
            bg="#2b2b2b",
            fg="#00ff00"
        )
        title.pack(pady=10)

        # Telemetry Summary
        stats_frame = tk.Frame(window, bg="#1e1e1e")
        stats_frame.pack(fill="x", padx=10, pady=5)
        total = len(self.recognition_history)
        unique = len(set(r['name'] for r in self.recognition_history)) if self.recognition_history else 0

        tk.Label(
            stats_frame,
            text=f"Total Sightings: {total} | Unique Identities: {unique}",
            bg="#1e1e1e",
            fg="white",
            font=("Arial", 10)
        ).pack(pady=6)

        # Table View
        tree_frame = tk.Frame(window, bg="#2b2b2b")
        tree_frame.pack(fill="both", expand=True, padx=10, pady=10)

        vsb = tk.Scrollbar(tree_frame, orient="vertical")
        vsb.pack(side="right", fill="y")
        hsb = tk.Scrollbar(tree_frame, orient="horizontal")
        hsb.pack(side="bottom", fill="x")

        tree = ttk.Treeview(
            tree_frame,
            columns=("Name", "Date", "Time", "Confidence"),
            show="headings",
            yscrollcommand=vsb.set,
            xscrollcommand=hsb.set
        )
        tree.heading("Name", text="Identity Name")
        tree.heading("Date", text="Date (IST)")
        tree.heading("Time", text="Time (IST)")
        tree.heading("Confidence", text="Match Confidence")

        tree.column("Name", width=220)
        tree.column("Date", width=140)
        tree.column("Time", width=140)
        tree.column("Confidence", width=120)

        for record in reversed(self.recognition_history):
            tree.insert("", tk.END, values=(
                record.get('name', ''),
                record.get('date', ''),
                record.get('time', ''),
                record.get('confidence', '')
            ))

        tree.pack(fill="both", expand=True, side="left")
        vsb.config(command=tree.yview)
        hsb.config(command=tree.xview)

        # Action Buttons
        btn_frame = tk.Frame(window, bg="#2b2b2b")
        btn_frame.pack(pady=10)

        tk.Button(
            btn_frame,
            text="Export CSV",
            command=self.export_recognition_history,
            bg="#0066cc",
            fg="white",
            font=("Arial", 10, "bold"),
            width=12
        ).pack(side="left", padx=5)

        tk.Button(
            btn_frame,
            text="Clear All",
            command=self.clear_history,
            bg="#aa0000",
            fg="white",
            font=("Arial", 10, "bold"),
            width=12
        ).pack(side="left", padx=5)

    def show_today_history(self):
        """Display recognitions recorded today in Indian Standard Time."""
        today = get_ist_date_string()
        today_records = [r for r in self.recognition_history if r.get('date') == today]

        window = tk.Toplevel(self.root)
        window.title(f"Today's Recognitions - {today} IST")
        window.geometry("800x480")
        window.configure(bg="#2b2b2b")

        tk.Label(
            window,
            text=f"Today's Recognition Events (IST: {today})",
            font=("Arial", 15, "bold"),
            bg="#2b2b2b",
            fg="#00ff00"
        ).pack(pady=10)

        tk.Label(
            window,
            text=f"Total sightings today: {len(today_records)}",
            font=("Arial", 10),
            bg="#2b2b2b",
            fg="white"
        ).pack(pady=(0, 10))

        tree_frame = tk.Frame(window, bg="#2b2b2b")
        tree_frame.pack(fill="both", expand=True, padx=10, pady=5)

        scrollbar = tk.Scrollbar(tree_frame)
        scrollbar.pack(side="right", fill="y")

        tree = ttk.Treeview(
            tree_frame,
            columns=("Name", "Time", "Confidence"),
            show="headings",
            yscrollcommand=scrollbar.set
        )
        tree.heading("Name", text="Identity Name")
        tree.heading("Time", text="Time (IST)")
        tree.heading("Confidence", text="Confidence")

        tree.column("Name", width=250)
        tree.column("Time", width=200)
        tree.column("Confidence", width=150)

        for record in reversed(today_records):
            tree.insert("", tk.END, values=(
                record.get('name', ''),
                record.get('time', ''),
                record.get('confidence', '')
            ))

        tree.pack(fill="both", expand=True, side="left")
        scrollbar.config(command=tree.yview)

    def show_db_history(self):
        """Query and display attendance logs stored in SQLite."""
        window = tk.Toplevel(self.root)
        window.title("Database Attendance History")
        window.geometry("820x480")
        window.configure(bg="#2b2b2b")

        tk.Label(
            window,
            text="Relational Database Attendance Logs (SQLite)",
            font=("Arial", 15, "bold"),
            bg="#2b2b2b",
            fg="#00ff00"
        ).pack(pady=10)

        tree_frame = tk.Frame(window, bg="#2b2b2b")
        tree_frame.pack(fill="both", expand=True, padx=10, pady=5)

        scrollbar = tk.Scrollbar(tree_frame)
        scrollbar.pack(side="right", fill="y")

        tree = ttk.Treeview(
            tree_frame,
            columns=("Name", "Timestamp", "Confidence"),
            show="headings",
            yscrollcommand=scrollbar.set
        )
        tree.heading("Name", text="Identity Name")
        tree.heading("Timestamp", text="Timestamp (IST)")
        tree.heading("Confidence", text="Confidence Score")

        tree.column("Name", width=220)
        tree.column("Timestamp", width=300)
        tree.column("Confidence", width=120)

        history = self.db_manager.get_recognition_history(limit=100)
        for _, row in history.iterrows():
            try:
                conf_val = float(row['confidence']) * 100.0
                conf_str = f"{conf_val:.1f}%"
            except Exception:
                conf_str = str(row['confidence'])

            tree.insert("", tk.END, values=(
                row['name'],
                row['timestamp'],
                conf_str
            ))

        tree.pack(fill="both", expand=True, side="left")
        scrollbar.config(command=tree.yview)
