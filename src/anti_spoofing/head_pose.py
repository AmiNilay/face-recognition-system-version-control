"""
3D head pose estimation (Perspective-n-Point / solvePnP).
Module: src/anti_spoofing/head_pose.py
"""

from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

# Canonical 3D anthropometric face model coordinates in millimeters (OpenCV camera coords: +X right, +Y down, +Z forward)
MODEL_POINTS_6 = np.array([
    (0.0, 0.0, 0.0),             # Nose tip
    (0.0, 330.0, -65.0),         # Chin
    (-225.0, -170.0, -135.0),    # Left eye outer corner (viewer's left)
    (225.0, -170.0, -135.0),     # Right eye outer corner (viewer's right)
    (-150.0, 150.0, -125.0),     # Left mouth corner
    (150.0, 150.0, -125.0)       # Right mouth corner
], dtype=np.float64)


def extract_6_landmarks(
    landmarks: Union[Dict[str, List[Tuple[int, int]]], List[Tuple[int, int]], np.ndarray],
    scale: float = 1.0
) -> Optional[np.ndarray]:
    """
    Extract the 6 canonical 2D landmark coordinates required for solvePnP:
    [Nose tip, Chin, Left eye corner, Right eye corner, Left mouth corner, Right mouth corner].

    Args:
        landmarks: Either a dictionary from face_recognition.face_landmarks,
                   a list of 6 points, or a 68-point list.
        scale (float): Coordinate scaling factor (e.g. 4.0 for upscaling from downscaled frames).

    Returns:
        np.ndarray: (6, 2) float64 array of image coordinates, or None if points are missing.
    """
    if landmarks is None:
        return None

    try:
        if isinstance(landmarks, dict):
            # Standard face_recognition.face_landmarks dict
            nose_bridge = landmarks.get('nose_bridge', [])
            chin = landmarks.get('chin', [])
            left_eye = landmarks.get('left_eye', [])
            right_eye = landmarks.get('right_eye', [])
            top_lip = landmarks.get('top_lip', [])

            if not (nose_bridge and chin and left_eye and right_eye and top_lip):
                return None

            # Nose tip: last point of nose bridge (point 30 in 68-pt model)
            p_nose = nose_bridge[-1]
            # Chin: middle point (point 8 in 68-pt model)
            p_chin = chin[len(chin) // 2] if len(chin) > 8 else chin[-1]
            # Left eye outer corner (point 36)
            p_left_eye = left_eye[0]
            # Right eye outer corner (point 45)
            p_right_eye = right_eye[3] if len(right_eye) > 3 else right_eye[-1]
            # Mouth corners: left (point 48) and right (point 54)
            p_left_mouth = top_lip[0]
            p_right_mouth = top_lip[6] if len(top_lip) > 6 else top_lip[-1]

            pts_6 = [p_nose, p_chin, p_left_eye, p_right_eye, p_left_mouth, p_right_mouth]

        elif isinstance(landmarks, (list, np.ndarray)):
            raw_list = list(landmarks)
            if len(raw_list) == 6:
                pts_6 = raw_list
            elif len(raw_list) >= 68:
                # Map from standard 68-point facial landmarks
                pts_6 = [
                    raw_list[30],  # Nose tip
                    raw_list[8],   # Chin bottom
                    raw_list[36],  # Left eye outer
                    raw_list[45],  # Right eye outer
                    raw_list[48],  # Left mouth corner
                    raw_list[54]   # Right mouth corner
                ]
            else:
                return None
        else:
            return None

        pts_array = np.array(pts_6, dtype=np.float64)
        if scale != 1.0:
            pts_array *= float(scale)

        return pts_array

    except Exception:
        return None

def estimate_head_pose(
    landmarks: Union[Dict[str, List[Tuple[int, int]]], List[Tuple[int, int]], np.ndarray],
    frame_shape: Tuple[int, int],
    scale: float = 1.0
) -> Tuple[Optional[Tuple[float, float, float]], Optional[Tuple[Tuple[int, int], Tuple[int, int]]]]:
    """
    Estimate 3D head pose Euler angles (Yaw, Pitch, Roll) and 3D nose projection vector
    using Perspective-n-Point (cv2.solvePnP).

    Args:
        landmarks: Facial landmarks dict or coordinate points array.
        frame_shape (tuple): (height, width) of the video frame.
        scale (float): Scale factor to map coordinates to full frame dimensions.

    Returns:
        tuple: ((yaw, pitch, roll) in degrees, ((x1, y1), (x2, y2)) nose ray endpoints)
               or (None, None) if estimation fails.
    """
    image_points = extract_6_landmarks(landmarks, scale=scale)
    if image_points is None or len(image_points) < 6:
        return None, None

    h, w = frame_shape[:2]
    focal_length = float(w)
    center = (float(w) / 2.0, float(h) / 2.0)

    # Standard pinhole camera matrix:
    # | f   0   cx |
    # | 0   f   cy |
    # | 0   0   1  |
    camera_matrix = np.array([
        [focal_length, 0.0, center[0]],
        [0.0, focal_length, center[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    # Assuming no lens distortion
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_6,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None, None

        # Convert rotation vector to 3x3 rotation matrix
        rmat, _ = cv2.Rodrigues(rvec)

        # Decompose rotation matrix into Euler angles
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])
        pose = (round(yaw, 1), round(pitch, 1), round(roll, 1))

        # Project 3D vector forward from nose tip along the Z axis (500mm ahead)
        nose_end_3d = np.array([[0.0, 0.0, 500.0]], dtype=np.float64)
        nose_end_2d, _ = cv2.projectPoints(nose_end_3d, rvec, tvec, camera_matrix, dist_coeffs)

        p1 = (int(image_points[0][0]), int(image_points[0][1]))
        p2 = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))
        nose_ray = (p1, p2)

        return pose, nose_ray

    except Exception:
        return None, None
