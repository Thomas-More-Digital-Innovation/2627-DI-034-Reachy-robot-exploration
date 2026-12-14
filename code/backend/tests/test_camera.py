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
