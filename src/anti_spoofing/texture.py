"""
Screen texture and moire frequency analysis (2D FFT).
Module: src/anti_spoofing/texture.py
"""

import cv2
import numpy as np


def analyze_texture_frequency(face_crop: np.ndarray) -> float:
    """
    Analyze spatial frequency distribution using 2D Fast Fourier Transform (FFT).

    Digital screens emit high-frequency periodic interference (moiré pattern)
    caused by sub-pixel lattice matrices. Natural skin has diffuse reflection
    with lower high-frequency concentration.

    Args:
        face_crop (np.ndarray): Cropped BGR face image.

    Returns:
        float: Natural skin score between 0.0 (likely digital screen / print)
               and 1.0 (natural physical skin reflection).
    """
    if face_crop is None or face_crop.size == 0:
        return 0.5

    try:
        # Downscale for consistent frequency normalization
        resized = cv2.resize(face_crop, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if len(resized.shape) == 3 else resized

        # 1. Laplacian sharpness check (detects flat low-res prints or extreme blur)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # 2. 2D Fast Fourier Transform
        f_transform = np.fft.fft2(gray.astype(np.float32))
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = 20.0 * np.log(np.abs(f_shift) + 1.0)

        # Center coordinates (DC component)
        h, w = magnitude_spectrum.shape
        cy, cx = h // 2, w // 2

        # Define high-frequency mask: outer periphery where screen moire artifacts appear
        y, x = np.ogrid[:h, :w]
        dist_from_center = np.sqrt((x - cx)**2 + (y - cy)**2)
        mask_high = dist_from_center > 48

        # Calculate energy ratio: high frequency vs total frequency
        total_energy = float(np.sum(magnitude_spectrum))
        high_energy = float(np.sum(magnitude_spectrum[mask_high]))

        if total_energy <= 1e-6:
            return 0.5

        high_freq_ratio = high_energy / total_energy

        if laplacian_var < 15.0:
            # Flat paper or blurred image attack
            score = 0.20
        elif high_freq_ratio > 0.72:
            # High-frequency screen lattice pattern detected
            score = 0.30
        else:
            # Natural continuous spectrum with healthy texture variance
            score = 0.55 + min(0.40, (laplacian_var / 500.0) * 0.40)

        return float(np.clip(score, 0.0, 1.0))

    except Exception:
        return 0.5
