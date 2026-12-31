"""
Image decoding helpers and enrollment error-to-HTTP status map.
Module: src/api/helpers.py
"""

import base64

import cv2
import numpy as np
from fastapi import HTTPException, status

from src.enrollment import (
    INVALID_NAME, NO_FACE, MULTIPLE_FACES, ENCODING_FAILED, INVALID_EMBEDDING, SAVE_FAILED,
)


# ---------------------------------------------------------------------------
# Helper Utility Functions for Image Conversion
# ---------------------------------------------------------------------------

def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Decode raw byte array into an OpenCV BGR numpy image array.
    
    Args:
        image_bytes: Raw bytes representing JPEG, PNG, or WEBP image.
        
    Returns:
        np.ndarray: Decoded image in OpenCV BGR format.
        
    Raises:
        HTTPException: If the image cannot be decoded.
    """
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty image data provided."
        )

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img_bgr is None or img_bgr.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format. Ensure image is a valid JPEG, PNG, or WEBP file."
        )

    return img_bgr


def decode_base64_image(base64_string: str) -> np.ndarray:
    """
    Decode a base64 string (with or without data URI prefix) into an OpenCV BGR image.
    
    Args:
        base64_string: Base64 image string.
        
    Returns:
        np.ndarray: Decoded BGR numpy array.
    """
    cleaned = base64_string.strip()
    # Strip data URL header if present (e.g., 'data:image/jpeg;base64,...')
    if "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(cleaned)
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Malformed base64 string: {str(err)}"
        )

    return decode_image_bytes(raw_bytes)


# ---------------------------------------------------------------------------
# Core FastAPI Application Factory
# ---------------------------------------------------------------------------

# HTTP status for each enrollment failure code (shared by single and composite enrollment)
_ENROLL_STATUS = {
    INVALID_NAME: 400,
    NO_FACE: 422,
    MULTIPLE_FACES: 422,
    INVALID_EMBEDDING: 422,
    ENCODING_FAILED: 500,
    SAVE_FAILED: 500,
}
