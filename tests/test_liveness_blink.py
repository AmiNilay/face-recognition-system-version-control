"""Blink liveness must not be vouched for by an old blink or a previous visit."""

import unittest

from src.anti_spoofing import AntiSpoofEngine


def eye(h):
    return [(0, 0), (10, -h), (20, -h), (30, 0), (20, h), (10, h)]


def eyes(h):
    return {"left_eye": eye(h), "right_eye": eye(h)}


class TestBlinkFreshness(unittest.TestCase):
    def setUp(self):
        self.engine = AntiSpoofEngine({"anti_spoofing": {"texture_analysis": False, "head_pose": False}})

    def blink(self, subject, t):
        self.engine.verify_liveness(subject, None, eyes(5), current_time=t)
        self.engine.verify_liveness(subject, None, eyes(1), current_time=t + 0.03)
        self.engine.verify_liveness(subject, None, eyes(1), current_time=t + 0.06)
        return self.engine.verify_liveness(subject, None, eyes(5), current_time=t + 0.09)

    def open_eyes(self, subject, t):
        return self.engine.verify_liveness(subject, None, eyes(5), current_time=t)

    def test_fresh_blink_is_live(self):
        self.assertTrue(self.blink("Rahul", 100.0).is_live)

    def test_old_blink_expires_while_face_stays_in_view(self):
        self.blink("Rahul", 100.0)
        t = 100.1
        while t < 125:  # face never leaves view, never blinks again
            res = self.open_eyes("Rahul", t)
            t += 1.0
        self.assertFalse(res.is_live)

    def test_blink_forgotten_after_face_leaves_and_returns(self):
        self.assertTrue(self.blink("Rahul", 100.0).is_live)
        self.assertFalse(self.open_eyes("Rahul", 105.0).is_live)  # 5s gap > absence reset

    def test_photo_after_real_visit_does_not_inherit_blink(self):
        self.blink("Rahul", 100.0)
        self.assertFalse(self.open_eyes("Rahul", 160.0).is_live)

    def test_subjects_are_independent(self):
        self.blink("Rahul", 100.0)
        self.assertFalse(self.open_eyes("Asha", 100.5).is_live)


if __name__ == "__main__":
    unittest.main()
