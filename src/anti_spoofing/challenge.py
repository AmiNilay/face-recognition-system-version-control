"""
Interactive challenge-response state machine.
Module: src/anti_spoofing/challenge.py
"""

import time
from typing import Optional

from .models import (
    CHALLENGE_PROMPTS,
    STATUS_PASSED,
    STATUS_PENDING,
    STATUS_TIMEOUT,
    ChallengeType,
)


class ChallengeResponseTracker:
    """
    State machine managing interactive anti-spoofing challenge-response challenges.
    Defeats video replay attacks by demanding dynamic head movement within a timeout.
    """
    def __init__(
        self,
        challenge_timeout: float = 5.0,
        initial_challenge: Optional[str] = None,
        current_time: Optional[float] = None
    ):
        """
        Initialize the challenge-response state machine.

        Args:
            challenge_timeout (float): Maximum seconds before challenge times out.
            initial_challenge (str, optional): Specific challenge type to begin with.
            current_time (float, optional): Custom timestamp for deterministic testing.
        """
        self.timeout = float(challenge_timeout)
        self.active_challenge: str = initial_challenge or ChallengeType.TURN_LEFT
        self.status: str = STATUS_PENDING
        self.issued_at: float = current_time if current_time is not None else time.time()
        self.base_blinks: int = 0
        self.passed_at: Optional[float] = None
        self.challenge_sequence = [
            ChallengeType.TURN_LEFT,
            ChallengeType.TURN_RIGHT,
            ChallengeType.NOD_DOWN
        ]
        self.seq_index: int = 0

    def reset(
        self,
        challenge: Optional[str] = None,
        current_blinks: int = 0,
        current_time: Optional[float] = None
    ):
        """
        Reset tracker with a new challenge or next challenge in rotation.

        Args:
            challenge (str, optional): Specific challenge type to assign.
            current_blinks (int): Current blink count to set as baseline.
            current_time (float, optional): Custom timestamp for deterministic testing.
        """
        if challenge is not None:
            self.active_challenge = challenge
        else:
            self.seq_index = (self.seq_index + 1) % len(self.challenge_sequence)
            self.active_challenge = self.challenge_sequence[self.seq_index]

        self.status = STATUS_PENDING
        self.issued_at = current_time if current_time is not None else time.time()
        self.base_blinks = current_blinks
        self.passed_at = None

    def update(
        self,
        yaw: float,
        pitch: float,
        roll: float,
        current_blinks: int,
        current_time: Optional[float] = None
    ) -> str:
        """
        Evaluate subject head angles and blinks against the active challenge criteria.

        Args:
            yaw (float): Head yaw angle in degrees (negative = left, positive = right).
            pitch (float): Head pitch angle in degrees (positive = down, negative = up).
            roll (float): Head roll angle in degrees.
            current_blinks (int): Current cumulative blink count.
            current_time (float, optional): Custom timestamp for testing.

        Returns:
            str: Updated status (PENDING, PASSED, or TIMEOUT).
        """
        if self.status == STATUS_PASSED:
            return STATUS_PASSED

        now = current_time if current_time is not None else time.time()
        elapsed = now - self.issued_at

        # Check for timeout expiration
        if elapsed > self.timeout:
            self.status = STATUS_TIMEOUT
            return self.status

        # Evaluate target movement criteria
        passed = False
        if self.active_challenge == ChallengeType.TURN_LEFT and yaw < -12.0:
            passed = True
        elif self.active_challenge == ChallengeType.TURN_RIGHT and yaw > 12.0:
            passed = True
        elif self.active_challenge == ChallengeType.NOD_DOWN and pitch > 10.0:
            passed = True
        elif self.active_challenge == ChallengeType.TILT_UP and pitch < -10.0:
            passed = True
        elif self.active_challenge == ChallengeType.BLINK and current_blinks > self.base_blinks:
            passed = True

        if passed:
            self.status = STATUS_PASSED
            self.passed_at = now

        return self.status

    def get_prompt(self, current_time: Optional[float] = None) -> str:
        """
        Get human-readable prompt string with countdown time.

        Args:
            current_time (float, optional): Custom timestamp for testing.

        Returns:
            str: Formatted instruction text.
        """
        if self.status == STATUS_PASSED:
            return f"{CHALLENGE_PROMPTS.get(self.active_challenge, self.active_challenge)} [PASSED]"
        if self.status == STATUS_TIMEOUT:
            return "[CHALLENGE TIMED OUT]"

        now = current_time if current_time is not None else time.time()
        remaining = max(0.0, self.timeout - (now - self.issued_at))
        prompt_base = CHALLENGE_PROMPTS.get(self.active_challenge, self.active_challenge)
        return f"{prompt_base} ({remaining:.1f}s)"

    def is_verified(self) -> bool:
        """Check if challenge has been successfully passed."""
        return self.status == STATUS_PASSED
