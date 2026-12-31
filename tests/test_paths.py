"""Tests for the central path registry (src/paths.py)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src import paths
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPaths(unittest.TestCase):
    def test_registry_is_absolute_and_anchored(self):
        for p in (paths.DATA_DIR, paths.KNOWN_FACES_DIR, paths.CAPTURED_IMAGES_DIR,
                  paths.LOGS_DIR, paths.MODELS_DIR, paths.CONFIG_FILE, paths.ENCODINGS_FILE,
                  paths.DATABASE_FILE, paths.SECRET_KEY_FILE, paths.YUNET_MODEL_FILE):
            self.assertTrue(p.is_absolute(), p)
            self.assertTrue(str(p).startswith(str(paths.PROJECT_ROOT)), p)

    def test_encodings_default_is_dat(self):
        self.assertEqual(paths.ENCODINGS_FILE.suffix, ".dat")

    def test_resolve(self):
        self.assertEqual(paths.resolve("data/x.db"), paths.PROJECT_ROOT / "data" / "x.db")
        absolute = Path(tempfile.gettempdir()) / "x.db"
        self.assertEqual(paths.resolve(absolute), absolute)

    def test_known_face_helpers(self):
        self.assertEqual(paths.known_face_ref("Jane_Doe"), "known_faces/Jane_Doe.jpg")
        self.assertEqual(paths.known_face_file("Jane_Doe"), paths.KNOWN_FACES_DIR / "Jane_Doe.jpg")

    def test_load_config_anchors_storage_paths(self):
        cfg = load_config()
        for key, value in cfg["storage"].items():
            self.assertTrue(Path(value).is_absolute(), (key, value))
        self.assertTrue(cfg["storage"]["encodings_file"].endswith(".dat"))

    def test_project_root_independent_of_cwd(self):
        code = "from src import paths; print(paths.PROJECT_ROOT)"
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        env.pop("FRS_HOME", None)
        with tempfile.TemporaryDirectory() as other_cwd:
            out = subprocess.run([sys.executable, "-c", code], cwd=other_cwd, env=env,
                                 capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(Path(out), REPO_ROOT)


if __name__ == "__main__":
    unittest.main()
