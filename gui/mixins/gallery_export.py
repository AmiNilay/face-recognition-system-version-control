"""Identity gallery window and history/log export and clearing."""

import tkinter as tk
from tkinter import messagebox, filedialog
from PIL import Image, ImageTk
import os
import time
import csv
from src import paths
from src.utils import get_ist_filename_timestamp


class GalleryExportMixin:
    """Identity gallery window and history/log export and clearing."""

    def show_gallery(self):
        """Display enrolled identity portraits in a scrollable card grid."""
        window = tk.Toplevel(self.root)
        window.title("Enrolled Identities Gallery")
        window.geometry("720x500")
        window.configure(bg="#2b2b2b")

        canvas = tk.Canvas(window, bg="#2b2b2b", highlightthickness=0)
        scrollbar = tk.Scrollbar(window, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#2b2b2b")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        persons = self.db_manager.get_all_persons()
        if not persons:
            tk.Label(
                scrollable_frame,
                text="No enrolled identities in database.",
                bg="#2b2b2b",
                fg="gray",
                font=("Arial", 12)
            ).pack(pady=40, padx=40)

        # Store photo references to prevent garbage collection
        self._gallery_photos = []

        for i, person in enumerate(persons):
            row = i // 3
            col = i % 3

            card = tk.Frame(scrollable_frame, bg="#1e1e1e", relief="raised", bd=2)
            card.grid(row=row, column=col, padx=12, pady=12)

            img_path = person.get('image_path')
            if img_path:
                img_path = str(paths.resolve(img_path))
            if img_path and os.path.exists(img_path):
                try:
                    with Image.open(img_path) as img:
                        img.thumbnail((140, 140))
                        photo = ImageTk.PhotoImage(img)
                        self._gallery_photos.append(photo)

                    img_lbl = tk.Label(card, image=photo, bg="#1e1e1e")
                    img_lbl.pack(pady=5, padx=5)
                except Exception:
                    pass

            tk.Label(
                card,
                text=person['name'],
                font=("Arial", 10, "bold"),
                bg="#1e1e1e",
                fg="white"
            ).pack()

            date_str = person.get('added_date', '')[:10]
            tk.Label(
                card,
                text=f"Enrolled: {date_str}",
                font=("Arial", 8),
                bg="#1e1e1e",
                fg="#aaaaaa"
            ).pack(pady=(0, 5))

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def export_recognition_history(self):
        """Export session recognition history to CSV with an IST timestamp."""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"recognition_history_{get_ist_filename_timestamp()}.csv"
        )
        if file_path:
            try:
                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    if self.recognition_history:
                        fieldnames = ['name', 'date', 'time', 'timestamp', 'confidence']
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(self.recognition_history)

                messagebox.showinfo("Export Successful", f"Records exported to:\n{file_path}")
                self.logger.info(f"Exported recognition history to {file_path}")
            except Exception as err:
                messagebox.showerror("Export Error", f"Failed to export history: {err}")

    def export_logs(self):
        """Export SQLite database logs to CSV."""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"database_logs_{get_ist_filename_timestamp()}.csv"
        )
        if file_path:
            try:
                self.db_manager.export_to_csv(file_path)
                messagebox.showinfo("Export Successful", f"Database logs exported to:\n{file_path}")
                self.logger.info(f"Exported database logs to {file_path}")
            except Exception as err:
                messagebox.showerror("Export Error", f"Failed to export database logs: {err}")

    def clear_history(self):
        """Clear memory and on-disk recognition history."""
        if messagebox.askyesno("Confirm Clear", "Are you sure you want to clear all recognition history?"):
            self.recognition_history.clear()
            self.last_recognized.clear()
            self.save_history()
            messagebox.showinfo("Success", "Recognition history cleared.")
            self.logger.info("Recognition history cleared")
