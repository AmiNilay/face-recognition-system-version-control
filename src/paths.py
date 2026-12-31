"""
Central path registry (single source of truth for every on-disk location).

All runtime locations (data, known_faces, captured_images, logs, models, config) are
anchored to PROJECT_ROOT instead of the process working directory, so the application
behaves identically no matter where it is launched from, including a PyInstaller build.

Override the anchor with the FRS_HOME environment variable (e.g. to keep runtime data
outside the source tree).
"""

import os
import sys
from pathlib import Path
from typing import Union


def _find_project_root() -> Path:
    override = os.environ.get("FRS_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):
        # PyInstaller: runtime folders live next to the executable.
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT: Path = _find_project_root()

CONFIG_DIR: Path = PROJECT_ROOT / "config"
DATA_DIR: Path = PROJECT_ROOT / "data"
KNOWN_FACES_DIR: Path = PROJECT_ROOT / "known_faces"
CAPTURED_IMAGES_DIR: Path = PROJECT_ROOT / "captured_images"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
MODELS_DIR: Path = PROJECT_ROOT / "models"

CONFIG_FILE: Path = CONFIG_DIR / "config.yaml"
ENCODINGS_FILE: Path = DATA_DIR / "face_encodings.dat"
LEGACY_ENCODINGS_PKL: Path = DATA_DIR / "face_encodings.pkl"
DATABASE_FILE: Path = DATA_DIR / "database.db"
HISTORY_FILE: Path = DATA_DIR / "recognition_history.csv"
SECRET_KEY_FILE: Path = DATA_DIR / ".secret.key"
APP_LOG_FILE: Path = LOGS_DIR / "app.log"
YUNET_MODEL_FILE: Path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

# Portable reference stored in the database (kept project-relative on purpose).
KNOWN_FACES_REF: str = "known_faces"


def resolve(path: Union[str, os.PathLike]) -> Path:
    """Return an absolute Path; relative inputs are anchored at PROJECT_ROOT."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def known_face_ref(safe_name: str) -> str:
    """Project-relative portrait reference (e.g. 'known_faces/Jane_Doe.jpg') for DB storage."""
    return f"{KNOWN_FACES_REF}/{safe_name}.jpg"


def known_face_file(safe_name: str) -> Path:
    """Absolute portrait file path inside KNOWN_FACES_DIR."""
    return KNOWN_FACES_DIR / f"{safe_name}.jpg"
