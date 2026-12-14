"""Pixel -> viewing angle for the Reachy Mini Wireless camera at 1280x720.

The daemon's calibration (GET /api/camera/specs, "wireless") is for the full 3840x2592 sensor
with OpenCV's 12-coefficient rational model (strong wide-angle distortion). The 1280x720 mode
scales by 1/3 and crops 864 -> 720 rows (72 px top and bottom), so K is scaled and cy shifted.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_K_FULL = np.array(
    [
        [2001.8076426486707, 0.0, 1905.876059826701],
        [0.0, 2003.0778885944105, 1328.3239717935594],
        [0.0, 0.0, 1.0],
    ]
)
_D = np.array(
    [
        -1.4652320301298614,
        0.6542714131667414,
        0.012147809271745049,
        -0.002677286460143648,
        0.3035939941825349,
        -1.4300809080461876,
        0.570024082887235,
        0.3567299243352951,
        0.003057363348400015,
        0.0003357614008682464,
        -0.009897126394310923,
        -0.002050919484589521,
    ]
)


def intrinsics(width: int = 1280, height: int = 720) -> np.ndarray:
    """K for a frame of this size, derived from the full-sensor calibration (3840 wide)."""
    s = width / 3840.0
    k = _K_FULL.copy()
    k[0, 0] *= s
    k[1, 1] *= s
    k[0, 2] *= s
    full_h_scaled = 2592.0 * s
    k[1, 2] = k[1, 2] * s - (full_h_scaled - height) / 2.0
    return k


def pixel_to_angles(u: float, v: float, width: int = 1280, height: int = 720) -> tuple[float, float]:
    """Angles (degrees) of a pixel relative to the optical axis.

    Returns (yaw, pitch) in the ROBOT convention: yaw + = robot's LEFT (image left),
    pitch + = DOWN (image down)."""
    k = intrinsics(width, height)
    pts = np.array([[[u, v]]], dtype=np.float64)
    x, y = cv2.undistortPoints(pts, k, _D)[0, 0]  # normalized camera coords (x right, y down)
    yaw = -math.degrees(math.atan(x))
    pitch = math.degrees(math.atan2(y, math.hypot(1.0, x)))
    return yaw, pitch


def eye_line_roll(landmarks: list[float], width: int, height: int) -> float | None:
    """Eye-line angle in the image; positive clockwise. Reject missing/tiny detections."""
    if len(landmarks) != 10 or not np.isfinite(landmarks).all():
        return None
    eyes = np.asarray(landmarks[:4], dtype=np.float64).reshape(2, 1, 2)
    if np.linalg.norm(eyes[1] - eyes[0]) < 8:
        return None
    points = cv2.undistortPoints(eyes, intrinsics(width, height), _D).reshape(2, 2)
    left, right = sorted(points, key=lambda p: p[0])
    dx, dy = right - left
    angle = math.degrees(math.atan2(float(dy), float(dx)))
    return angle if abs(angle) <= 50 else None
