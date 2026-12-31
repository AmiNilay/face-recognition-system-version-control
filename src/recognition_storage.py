"""
Encoding storage mixin for FaceRecognitionSystem.

Covers reference-image loading, spatial index refresh, and encrypted
encoding persistence (including automatic legacy .pkl migration).
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Optional

from src import paths


class EncodingStorageMixin:
    """Known-face loading and encrypted encoding persistence."""

    def load_known_faces(self, images_folder: str = str(paths.KNOWN_FACES_DIR)) -> bool:
        """
        Load reference portrait images from a directory and compute their 128-d embeddings.
        Supports standard formats: JPEG, PNG, WEBP, BMP, TIFF, GIF.

        Args:
            images_folder (str): Directory containing labeled reference photos.

        Returns:
            bool: True if one or more valid face encodings were loaded; False otherwise.
        """
        folder_path = Path(images_folder)
        if not folder_path.exists():
            folder_path.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Created directory: {images_folder}")
            print("[INFO] Add images in format: Person_Name.jpg")
            return False

        valid_exts = ('.png', '.jpg', '.jpeg', '.gif', '.tiff', '.webp', '.bmp')
        image_files = [f for f in os.listdir(images_folder) if f.lower().endswith(valid_exts)]

        if not image_files:
            print(f"[WARNING] No reference images found in: {images_folder}")
            return False

        print("[INFO] Loading enrolled face images...")
        self.known_face_encodings.clear()
        self.known_face_names.clear()

        for filename in image_files:
            try:
                filepath = os.path.join(images_folder, filename)
                # Load image via PIL to safely handle various color formats and alpha channels
                with Image.open(filepath) as pil_image:
                    rgb_image = pil_image.convert('RGB')
                    image_array = np.array(rgb_image, dtype=np.uint8)

                # Compute 128-d feature encoding
                face_encoding = self.encoder.encode_face(image_array)

                if face_encoding is not None:
                    # Derive clean display name from filename (e.g. 'John_Doe.jpg' -> 'John Doe')
                    raw_stem = os.path.splitext(filename)[0]
                    name = raw_stem.replace('_', ' ').strip()
                    
                    self.known_face_encodings.append(face_encoding)
                    self.known_face_names.append(name)
                    print(f"[OK] Enrolled: {name}")
                else:
                    print(f"[WARNING] No face detected in: {filename}")
            except Exception as err:
                print(f"[ERROR] Failed to load {filename}: {err}")

        self.refresh_index()

        print(f"\n[INFO] Total enrolled identities: {len(self.known_face_names)}")
        return len(self.known_face_names) > 0

    def refresh_index(self):
        """Sync the modular encoder and spatial vector index with the enrolled identity lists."""
        self.encoder.known_encodings = list(self.known_face_encodings)
        self.encoder.known_names = list(self.known_face_names)
        self.vector_index.build(self.known_face_encodings, self.known_face_names)

    def save_encodings(self, filename: Optional[str] = None):
        """
        Serialize enrolled identities and embeddings using AES-authenticated
        encrypted storage without pickle vulnerabilities (SEC-01).

        Args:
            filename (str, optional): Destination cache file path.
        """
        enc_file = filename or self.config.get('storage', {}).get('encodings_file', str(paths.ENCODINGS_FILE))
        # Migrate .pkl extension to safe .dat
        if enc_file.endswith('.pkl'):
            enc_file = enc_file[:-4] + '.dat'

        success = self.sec.save_encrypted_encodings(
            enc_file, self.known_face_names, self.known_face_encodings
        )
        if success:
            print(f"[INFO] Face encodings safely encrypted and saved to: {enc_file}")
        else:
            print(f"[ERROR] Failed to save encrypted face encodings to: {enc_file}")

    def load_encodings(self, filename: Optional[str] = None) -> bool:
        """
        Load pre-computed face embeddings from encrypted vector storage.
        Provides safe, automatic migration if legacy .pkl file is detected.

        Args:
            filename (str, optional): Path to stored encodings file.

        Returns:
            bool: True if loaded successfully; False otherwise.
        """
        enc_file = filename or self.config.get('storage', {}).get('encodings_file', str(paths.ENCODINGS_FILE))
        dat_file = enc_file[:-4] + '.dat' if enc_file.endswith('.pkl') else enc_file

        # 1. Primary path: Load from secure encrypted archive (.dat)
        if os.path.exists(dat_file):
            names, encodings = self.sec.load_encrypted_encodings(dat_file)
            if names and encodings:
                self.known_face_names = names
                self.known_face_encodings = encodings
                self.encoder.known_names = list(self.known_face_names)
                self.encoder.known_encodings = list(self.known_face_encodings)
                self.vector_index.build(self.known_face_encodings, self.known_face_names)
                print(f"[INFO] Loaded {len(self.known_face_names)} identities from encrypted archive: {dat_file}")
                return True

        # 2. Migration fallback: If legacy .pkl exists, load once and auto-migrate to .dat
        legacy_pkl = str(paths.LEGACY_ENCODINGS_PKL)
        if os.path.exists(legacy_pkl):
            try:
                import pickle
                with open(legacy_pkl, 'rb') as f:
                    data = pickle.load(f)
                self.known_face_names = data.get("names", [])
                self.known_face_encodings = data.get("encodings", [])
                self.encoder.known_names = list(self.known_face_names)
                self.encoder.known_encodings = list(self.known_face_encodings)
                self.vector_index.build(self.known_face_encodings, self.known_face_names)
                print(f"[SECURITY MIGRATION] Migrating {len(self.known_face_names)} identities from legacy pickle to encrypted storage...")
                self.save_encodings(dat_file)
                # Safely archive legacy .pkl
                try:
                    os.rename(legacy_pkl, legacy_pkl + ".migrated.bak")
                except Exception:
                    pass
                return True
            except Exception as err:
                print(f"[WARNING] Could not migrate legacy encodings: {err}")
                return False

        return False
