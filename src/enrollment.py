"""
Enrollment Service

Single implementation of "add an identity": validate/sanitize the name, enforce
exactly one face, compute the embedding, persist the reference portrait, update the
in-memory encodings and spatial index, save encrypted encodings and (optionally)
register the person in the relational database.

Used by the REST API, the desktop GUI (live capture, file import and the Face ID
wizard), the CLI wizard and the FaceRecognitionSystem convenience methods, so the
rules (SEC-02 name sanitization, one face per portrait, upsert semantics, project
relative portrait references) live in exactly one place.
"""

from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from src import paths
from src.security import SecurityManager

if TYPE_CHECKING:  # pragma: no cover
    from src.database_manager import DatabaseManager
    from src.face_recognition_system import FaceRecognitionSystem

# Error codes carried by EnrollmentError.code
INVALID_NAME = "invalid_name"
NO_FACE = "no_face"
MULTIPLE_FACES = "multiple_faces"
ENCODING_FAILED = "encoding_failed"
INVALID_EMBEDDING = "invalid_embedding"
SAVE_FAILED = "save_failed"


class EnrollmentError(Exception):
    """Raised when an enrollment cannot be completed. `code` is one of the constants above."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class EnrollmentResult:
    name: str
    safe_name: str
    portrait_ref: str
    replaced: bool
    total_enrolled: int


class EnrollmentService:
    """Enroll identities into a FaceRecognitionSystem and, optionally, the database."""

    def __init__(self, system: "FaceRecognitionSystem", db: Optional["DatabaseManager"] = None):
        self.system = system
        self.db = db

    # ------------------------------------------------------------------ names
    @staticmethod
    def clean_name(name: str) -> str:
        """Sanitize a raw name; reject empty/invalid names and the reserved 'Unknown'."""
        clean = SecurityManager.sanitize_identity_name(name or "")
        if not clean or clean == "Unknown":
            raise EnrollmentError(
                INVALID_NAME,
                "Invalid identity name. Only alphanumeric characters, spaces, and hyphens "
                "are permitted. Cannot enroll 'Unknown'."
            )
        return clean

    # --------------------------------------------------------- public entry points
    def enroll_from_rgb(self, name: str, rgb_image: np.ndarray) -> EnrollmentResult:
        """Enroll from an RGB image that must contain exactly one face."""
        clean = self.clean_name(name)
        locations = self.system.detector.detect_faces(rgb_image)
        if not locations:
            raise EnrollmentError(
                NO_FACE,
                "No human face detected in provided image. Please provide a clear frontal portrait."
            )
        if len(locations) > 1:
            raise EnrollmentError(
                MULTIPLE_FACES,
                f"Multiple faces ({len(locations)}) detected. Enrollment image must contain exactly one face."
            )
        encodings = self.system.encoder.encode_faces(rgb_image, locations)
        if not encodings:
            raise EnrollmentError(ENCODING_FAILED, "Failed to generate 128-dimensional biometric embedding.")
        return self._register(clean, encodings[0], rgb_image)

    def enroll_from_bgr(self, name: str, bgr_image: np.ndarray) -> EnrollmentResult:
        """Enroll from an OpenCV BGR frame that must contain exactly one face."""
        return self.enroll_from_rgb(name, cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))

    def enroll_from_image_file(self, name: str, image_path: str) -> EnrollmentResult:
        """Enroll from a portrait file on disk (first detected face is used)."""
        clean = self.clean_name(name)
        try:
            with Image.open(image_path) as pil_img:
                rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        except Exception as err:
            raise EnrollmentError(NO_FACE, f"Failed to read image '{image_path}': {err}")
        encoding = self.system.encoder.encode_face(rgb)
        if encoding is None:
            raise EnrollmentError(NO_FACE, "No recognizable face found in selected image.")
        return self._register(clean, encoding, rgb)

    def enroll_composite(
        self,
        name: str,
        composite_embedding: np.ndarray,
        reference_portrait: Optional[np.ndarray] = None,
    ) -> EnrollmentResult:
        """Enroll a multi-angle composite embedding; the optional portrait is BGR (OpenCV)."""
        clean = self.clean_name(name)
        if composite_embedding is None or len(composite_embedding) != 128:
            raise EnrollmentError(INVALID_EMBEDDING, "Composite embedding must be a 128-dimensional vector.")
        portrait_rgb = None
        if reference_portrait is not None and getattr(reference_portrait, "size", 0) > 0:
            if reference_portrait.ndim == 3 and reference_portrait.shape[2] == 3:
                portrait_rgb = cv2.cvtColor(reference_portrait, cv2.COLOR_BGR2RGB)
            else:
                portrait_rgb = reference_portrait
        return self._register(clean, np.asarray(composite_embedding, dtype=np.float64), portrait_rgb)

    def record_in_database(self, clean_name: str) -> None:
        """Register an already-enrolled identity in the relational database (best effort)."""
        if self.db is None:
            return
        safe_name = clean_name.replace(" ", "_")
        try:
            self.db.add_person(clean_name, paths.known_face_ref(safe_name))
        except Exception as err:
            print(f"[WARNING] Could not record '{clean_name}' in database: {err}")

    # ------------------------------------------------------------------ core
    def _register(self, clean: str, encoding: Any, portrait_rgb: Optional[np.ndarray]) -> EnrollmentResult:
        system = self.system
        safe_name = clean.replace(" ", "_")

        # 1. Persist the reference portrait first so a disk failure leaves state untouched.
        if portrait_rgb is not None:
            try:
                target = SecurityManager.get_safe_portrait_path(str(paths.KNOWN_FACES_DIR), clean)
                paths.KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.asarray(portrait_rgb).astype(np.uint8)).save(str(target), "JPEG", quality=95)
            except Exception as err:
                raise EnrollmentError(SAVE_FAILED, f"Failed to save reference portrait: {err}")

        # 2. Upsert into the engine's in-memory identity lists.
        names, encodings = system.known_face_names, system.known_face_encodings
        vector = np.array(encoding, dtype=np.float64)
        replaced = clean in names
        if replaced:
            encodings[names.index(clean)] = vector
        else:
            names.append(clean)
            encodings.append(vector)

        # 3. Rebuild encoder/index views and persist encrypted encodings.
        system.refresh_index()
        system.save_encodings()

        # 4. Relational record.
        self.record_in_database(clean)

        return EnrollmentResult(
            name=clean,
            safe_name=safe_name,
            portrait_ref=paths.known_face_ref(safe_name),
            replaced=replaced,
            total_enrolled=len(names),
        )
