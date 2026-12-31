"""Tests for the shared enrollment service (src/enrollment.py)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from src import paths
from src.enrollment import (
    EnrollmentService, EnrollmentError,
    INVALID_NAME, NO_FACE, MULTIPLE_FACES, ENCODING_FAILED, INVALID_EMBEDDING,
)


def make_system():
    system = MagicMock()
    system.known_face_names = []
    system.known_face_encodings = []
    system.detector.detect_faces.return_value = [(10, 80, 80, 10)]
    system.encoder.encode_faces.return_value = [np.ones(128)]
    system.encoder.encode_face.return_value = np.ones(128)
    return system


class TestEnrollmentService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.faces_dir = Path(self.tmp.name) / "known_faces"
        patcher = patch.object(paths, "KNOWN_FACES_DIR", self.faces_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.system = make_system()
        self.db = MagicMock()
        self.service = EnrollmentService(self.system, self.db)
        self.rgb = np.zeros((100, 100, 3), dtype=np.uint8)

    def test_success_updates_state_portrait_and_db(self):
        result = self.service.enroll_from_rgb("Jane Doe", self.rgb)
        self.assertEqual(result.name, "Jane Doe")
        self.assertFalse(result.replaced)
        self.assertEqual(result.total_enrolled, 1)
        self.assertEqual(self.system.known_face_names, ["Jane Doe"])
        self.assertTrue((self.faces_dir / "Jane_Doe.jpg").is_file())
        self.system.refresh_index.assert_called_once()
        self.system.save_encodings.assert_called_once()
        self.db.add_person.assert_called_once_with("Jane Doe", "known_faces/Jane_Doe.jpg")

    def test_reenrolling_same_name_replaces_instead_of_duplicating(self):
        self.service.enroll_from_rgb("Jane Doe", self.rgb)
        self.system.encoder.encode_faces.return_value = [np.full(128, 2.0)]
        result = self.service.enroll_from_rgb("Jane Doe", self.rgb)
        self.assertTrue(result.replaced)
        self.assertEqual(len(self.system.known_face_names), 1)
        self.assertEqual(float(self.system.known_face_encodings[0][0]), 2.0)

    def test_invalid_names_rejected_without_side_effects(self):
        for bad in ("", "   ", "Unknown", "!!!", None):
            with self.assertRaises(EnrollmentError) as ctx:
                self.service.enroll_from_rgb(bad, self.rgb)
            self.assertEqual(ctx.exception.code, INVALID_NAME)
        self.assertEqual(self.system.known_face_names, [])
        self.system.save_encodings.assert_not_called()

    def test_path_traversal_name_stays_inside_known_faces(self):
        result = self.service.enroll_from_rgb("../../evil", self.rgb)
        self.assertEqual(result.name, "evil")
        files = [p for p in Path(self.tmp.name).rglob("*.jpg")]
        self.assertEqual([p.parent for p in files], [self.faces_dir])

    def test_no_face_and_multiple_faces(self):
        self.system.detector.detect_faces.return_value = []
        with self.assertRaises(EnrollmentError) as ctx:
            self.service.enroll_from_rgb("Jane", self.rgb)
        self.assertEqual(ctx.exception.code, NO_FACE)

        self.system.detector.detect_faces.return_value = [(1, 2, 3, 4), (5, 6, 7, 8)]
        with self.assertRaises(EnrollmentError) as ctx:
            self.service.enroll_from_rgb("Jane", self.rgb)
        self.assertEqual(ctx.exception.code, MULTIPLE_FACES)
        self.assertEqual(self.system.known_face_names, [])

    def test_encoding_failure(self):
        self.system.encoder.encode_faces.return_value = []
        with self.assertRaises(EnrollmentError) as ctx:
            self.service.enroll_from_rgb("Jane", self.rgb)
        self.assertEqual(ctx.exception.code, ENCODING_FAILED)

    def test_enroll_from_image_file(self):
        img_path = Path(self.tmp.name) / "src.png"
        Image.fromarray(self.rgb).save(img_path)
        result = self.service.enroll_from_image_file("File Person", str(img_path))
        self.assertEqual(result.name, "File Person")
        self.assertTrue((self.faces_dir / "File_Person.jpg").is_file())

        self.system.encoder.encode_face.return_value = None
        with self.assertRaises(EnrollmentError) as ctx:
            self.service.enroll_from_image_file("Other", str(img_path))
        self.assertEqual(ctx.exception.code, NO_FACE)

    def test_composite_validation_and_portrait(self):
        with self.assertRaises(EnrollmentError) as ctx:
            self.service.enroll_composite("Jane", np.ones(64))
        self.assertEqual(ctx.exception.code, INVALID_EMBEDDING)

        portrait = np.zeros((50, 50, 3), dtype=np.uint8)
        portrait[..., 0] = 255  # pure blue in BGR
        self.service.enroll_composite("Jane", np.ones(128) / np.sqrt(128), portrait)
        saved = np.array(Image.open(self.faces_dir / "Jane.jpg"))
        self.assertGreater(int(saved[..., 2].mean()), 200)  # blue channel after BGR->RGB

    def test_composite_without_portrait(self):
        self.service.enroll_composite("Jane", np.ones(128))
        self.assertEqual(self.system.known_face_names, ["Jane"])
        self.assertFalse((self.faces_dir / "Jane.jpg").exists())

    def test_database_failure_does_not_undo_enrollment(self):
        self.db.add_person.side_effect = RuntimeError("db down")
        result = self.service.enroll_from_rgb("Jane", self.rgb)
        self.assertEqual(result.total_enrolled, 1)

    def test_works_without_database(self):
        result = EnrollmentService(self.system).enroll_from_rgb("Jane", self.rgb)
        self.assertEqual(result.name, "Jane")


if __name__ == "__main__":
    unittest.main()
