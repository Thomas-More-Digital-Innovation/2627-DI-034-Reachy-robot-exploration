from reachy_assistant.vision.camera import intrinsics, pixel_to_angles


def test_center_is_straight_ahead() -> None:
    k = intrinsics()
    yaw, pitch = pixel_to_angles(k[0, 2], k[1, 2])
    assert abs(yaw) < 0.01 and abs(pitch) < 0.01


def test_signs_follow_robot_convention() -> None:
    left_yaw, _ = pixel_to_angles(200, 360)  # image left -> robot's left -> + yaw
    right_yaw, _ = pixel_to_angles(1080, 360)
    _, down_pitch = pixel_to_angles(640, 650)  # image bottom -> look down -> + pitch
    assert left_yaw > 10 and right_yaw < -10 and down_pitch > 5


def test_angles_are_plausible_for_a_wide_lens() -> None:
    yaw_edge, _ = pixel_to_angles(0, 370)
    assert 40 < yaw_edge < 80  # roughly half of a ~100-150 deg wide-angle field of view


def test_half_resolution_preserves_viewing_angles() -> None:
    for u, v in ((200, 300), (640, 360), (1080, 650)):
        full = pixel_to_angles(u, v, 1280, 720)
        half = pixel_to_angles(u / 2, v / 2, 640, 360)
        assert abs(full[0] - half[0]) < 1e-6
        assert abs(full[1] - half[1]) < 1e-6


def test_eye_tilt_removes_lens_distortion_and_ignores_eye_order() -> None:
    import math

    import cv2
    import numpy as np

    from reachy_assistant.vision.camera import _D, eye_line_roll

    for angle in (-25, 0, 25):
        a = math.radians(angle)
        center = np.array([0.3, -0.1, 1.0])
        offset = np.array([0.07 * math.cos(a), 0.07 * math.sin(a), 0])
        points, _ = cv2.projectPoints(
            np.array([center - offset, center + offset]), np.zeros(3), np.zeros(3), intrinsics(640, 360), _D
        )
        eyes = points.reshape(-1).tolist()
        for ordered in (eyes, eyes[2:] + eyes[:2]):
            tilt = eye_line_roll(ordered + [0.0] * 6, 640, 360)
            assert tilt is not None and abs(tilt - angle) < 0.05
    assert eye_line_roll([], 640, 360) is None
    assert eye_line_roll([0.0] * 10, 640, 360) is None
    assert eye_line_roll([float("nan")] * 10, 640, 360) is None
