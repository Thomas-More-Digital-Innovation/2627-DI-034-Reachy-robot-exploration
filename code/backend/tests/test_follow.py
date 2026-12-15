"""Following: dead zone, latency compensation, body/head split, rate limiting."""

import pytest

from reachy_assistant.robot.types import LookRequest, Pose, RobotState
from reachy_assistant.vision.camera import intrinsics
from reachy_assistant.vision.follow import FollowConfig, FollowController
from reachy_assistant.vision.types import Target, VisionStatus

K = intrinsics()
CX, CY = float(K[0, 2]), float(K[1, 2])
FRAME = (1280, 720)


@pytest.fixture(autouse=True)
def follow_clock(monkeypatch):
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.3)


class StubController:
    def __init__(self, target: Pose | None = None) -> None:
        self._state = RobotState(target=target or Pose(), awake=True)
        self.looks: list[LookRequest] = []
        self.stops = 0

    def state(self) -> RobotState:
        return self._state

    def look(self, req: LookRequest) -> None:
        self.looks.append(req)

    def stop(self) -> None:
        self.stops += 1


def _locked(u: float, v: float, ts: float) -> tuple[Target, VisionStatus]:
    t = Target(u=u, v=v, frame_ts=ts, track_id=1, name="David")
    return t, VisionStatus(mode="teacher", state="locked", target=t, frame_size=FRAME)


def _fc(ctrl: StubController, **kw: float) -> FollowController:
    fc = FollowController(ctrl, FollowConfig(**kw))  # type: ignore[arg-type]
    return fc


def test_centered_face_is_inside_dead_zone() -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    fc.record_pose(100.0, Pose())
    fc.on_target(*_locked(CX + 5, CY - 5, 100.3))
    assert ctrl.looks == []


def test_small_offset_moves_head_only() -> None:
    ctrl = StubController()
    fc = _fc(ctrl, gain=1.0)
    fc.record_pose(100.0, Pose())
    fc.on_target(*_locked(CX - 120, CY, 100.3))  # face left of centre -> + yaw
    (req,) = ctrl.looks
    assert req.body_yaw_deg == 0.0 and 5 < (req.head_yaw_deg or 0) < 15


def test_large_offset_aims_head_while_body_catches_up() -> None:
    ctrl = StubController()
    fc = _fc(ctrl, gain=1.0)
    fc.record_pose(100.0, Pose())
    fc.on_target(*_locked(60, CY, 100.3))  # far left
    (req,) = ctrl.looks
    assert (req.body_yaw_deg or 0) > 0
    assert (req.head_yaw_deg or 0) > 0
    assert (req.body_yaw_deg or 0) + (req.head_yaw_deg or 0) <= fc._yaw_pid.output_limit
    assert req.head_yaw_deg != req.body_yaw_deg


def test_uses_pose_at_capture_time_not_present() -> None:
    ctrl = StubController(target=Pose(body_yaw_deg=0.0))
    fc = _fc(ctrl, gain=1.0, video_latency_s=0.25)
    fc.record_pose(99.0, Pose(head_yaw_deg=0.0))  # where the head was when the frame was taken
    fc.record_pose(100.0, Pose(head_yaw_deg=10.0))  # it has moved on since
    t, st = _locked(CX - 120, CY, 99.25)  # frame grabbed at 99.25 -> seen from pose at 99.0
    req = fc.plan(t, FRAME, 99.3)
    assert req is not None
    d_yaw = req.head_yaw_deg or 0.0
    assert 5 < d_yaw < 15  # based on head 0 at capture time, not head 10 now


def test_holds_when_not_locked_and_rate_limits() -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    fc.record_pose(100.0, Pose())
    t, _ = _locked(CX - 200, CY, 100.3)
    fc.on_target(t, VisionStatus(mode="teacher", state="lost", target=t, frame_size=FRAME))
    assert ctrl.looks == []
    fc.on_target(*_locked(CX - 200, CY, 100.3))
    fc.on_target(*_locked(CX - 260, CY, 100.31))  # immediately again: rate limited
    assert len(ctrl.looks) == 1


def test_pose_interpolation() -> None:
    fc = _fc(StubController())
    fc.record_pose(0.0, Pose(body_yaw_deg=0.0))
    fc.record_pose(1.0, Pose(body_yaw_deg=10.0))
    p = fc.pose_at(0.25)
    assert p is not None and abs(p.body_yaw_deg - 2.5) < 1e-9


def test_follow_accepts_each_12_hz_frame(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    fc.record_pose(100.0, Pose())
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.3)
    fc.on_target(*_locked(CX - 120, CY, 100.3))
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.3 + 1 / 12)
    fc.on_target(*_locked(CX - 150, CY, 100.3 + 1 / 12))
    assert len(ctrl.looks) == 2


def test_head_compensates_for_body_when_face_centered() -> None:
    ctrl = StubController(target=Pose(body_yaw_deg=30))
    ctrl._state.present = Pose(body_yaw_deg=15, head_yaw_deg=15)
    fc = _fc(ctrl)
    fc.record_pose(100.0, ctrl._state.present)
    req = fc.plan(_locked(CX, CY, 100.25)[0], FRAME, 100.3)
    assert req is not None
    assert abs((req.head_yaw_deg or 0) - 15) < 0.1


def test_sentry_waits_for_brief_loss_then_sweeps_both_sides(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    status = VisionStatus(mode="teacher", state="lost", frame_size=FRAME)
    for i in range(250):
        now = 100.0 + i / 10
        monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda now=now: now)
        fc.on_target(None, status)
        if i < 6:
            assert not ctrl.looks
        if ctrl.looks:
            ctrl._state.present = Pose(**ctrl.looks[-1].model_dump())
    assert max(r.body_yaw_deg or 0 for r in ctrl.looks) >= 89
    assert min(r.body_yaw_deg or 0 for r in ctrl.looks) <= -89
    assert any((r.head_pitch_deg or 0) < -10 for r in ctrl.looks)
    assert all(abs(r.head_yaw_deg or 0) <= 45 for r in ctrl.looks)
    # No large target jumps, including when reversing at an endpoint.
    assert all(
        abs((b.body_yaw_deg or 0) - (a.body_yaw_deg or 0)) <= 2.51
        for a, b in zip(ctrl.looks, ctrl.looks[1:], strict=False)
    )


def test_sentry_reacquires_centered_face_immediately(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl, sentry_delay_s=0)
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.0)
    fc.on_target(None, VisionStatus(mode="any_face", state="searching"))
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.1)
    fc.on_target(None, VisionStatus(mode="any_face", state="searching"))
    assert (ctrl.looks[-1].body_yaw_deg or 0) > 0
    fc.record_pose(99.9, Pose())
    monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.2)
    fc.on_target(*_locked(CX, CY, 100.2))
    assert abs(ctrl.looks[-1].body_yaw_deg or 0) < 0.1
    assert fc._scan_goal is None


def test_sentry_stops_on_off_enrollment_sleep_and_busy(monkeypatch) -> None:
    for condition in ("off", "enroll", "sleep", "busy", "disabled"):
        ctrl = StubController()
        fc = _fc(ctrl, sentry_delay_s=0)
        monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda: 100.0)
        status = VisionStatus(mode="teacher", state="searching")
        fc.on_target(None, status)
        if condition == "off":
            status.mode = "off"
        elif condition == "enroll":
            status.enrolling = "David"
        elif condition == "sleep":
            ctrl._state.awake = False
        elif condition == "busy":
            ctrl._state.busy = True
        else:
            fc.enabled = False
        fc.on_target(None, status)
        assert ctrl.stops == 1
        assert fc._scan_goal is None
        assert len(ctrl.looks) == 1


def test_sentry_waypoints_respect_configured_limits() -> None:
    from reachy_assistant.config import Limits

    limits = Limits(body_yaw_deg=(-40, 50), head_yaw_deg=(-20, 25), head_pitch_deg=(-5, 10))
    fc = FollowController(StubController(), limits=limits)
    for i in range(4):
        goal = fc._sentry_waypoint(i)
        assert -40 <= goal.body_yaw_deg <= 50
        assert -20 <= goal.head_yaw_deg <= 25
        assert -5 <= goal.head_pitch_deg <= 0


@pytest.mark.parametrize("delay", [0.15, 0.25, 0.35])
def test_delayed_closed_loop_settles_without_large_overshoot(monkeypatch, delay) -> None:
    from reachy_assistant.config import load_settings
    from reachy_assistant.robot.motion import PoseLimiter

    monkeypatch.setattr("reachy_assistant.vision.follow.pixel_to_angles", lambda u, v, w, h: (u, v))
    cfg = load_settings().robot
    ctrl = StubController()
    fc = FollowController(ctrl, limits=cfg.limits)
    limiter = PoseLimiter(cfg)
    history = [(100.0, Pose())]
    world_angles = []
    for i in range(600):
        now = 100.0 + i * 0.02
        pose = limiter.step(0.02)
        ctrl._state.present = pose
        fc.record_pose(now, pose)
        history.append((now, pose))
        if i % 2 == 0:
            captured = next(p for ts, p in reversed(history) if ts <= max(100.0, now - delay))
            target = Target(
                u=35 - captured.body_yaw_deg - captured.head_yaw_deg,
                v=-5 - captured.head_pitch_deg,
                frame_ts=now,
                track_id=1,
            )
            req = fc.plan(target, FRAME, now)
            if req is not None:
                limiter.set_target(req)
                ctrl._state.target = limiter.target()
        world_angles.append(pose.body_yaw_deg + pose.head_yaw_deg)
    assert max(world_angles) < 40
    assert max(abs(35 - yaw) for yaw in world_angles[-100:]) < 3.5


def test_stale_observation_brakes_instead_of_correcting(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    fc.record_pose(99.0, Pose())
    fc.on_target(*_locked(CX - 200, CY, 99.0))
    assert not ctrl.looks and ctrl.stops == 1
    assert fc._pid_ts is None


def test_sentry_repeats_despite_joint_position_dead_zone(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl, sentry_delay_s=0)
    status = VisionStatus(mode="teacher", state="searching")
    body_targets = []
    pitches = []
    for i in range(700):
        now = 100.0 + i / 10
        monkeypatch.setattr("reachy_assistant.vision.follow.time.time", lambda now=now: now)
        fc.on_target(None, status)
        req = ctrl.looks[-1]
        # Simulate the real head stopping 5 degrees from its target: the old
        # arrival-only logic would remain at the first endpoint forever.
        ctrl._state.present = Pose(
            body_yaw_deg=req.body_yaw_deg or 0,
            head_yaw_deg=(req.head_yaw_deg or 0) - 5,
            head_pitch_deg=(req.head_pitch_deg or 0) - 5,
        )
        body_targets.append(req.body_yaw_deg or 0)
        pitches.append(req.head_pitch_deg or 0)
    # Count completed left/right endpoints; floating point may land exactly at zero.
    endpoints = []
    for body in body_targets:
        side = 1 if body >= 89 else -1 if body <= -89 else 0
        if side and (not endpoints or endpoints[-1] != side):
            endpoints.append(side)
    assert len(endpoints) >= 6
    assert min(pitches) <= -12
    assert fc._scan_goal is not None


def test_roll_only_motion_is_sent_when_gaze_is_centered(monkeypatch) -> None:
    ctrl = StubController()
    fc = _fc(ctrl)
    fc.record_pose(100.0, Pose())
    t, st = _locked(CX, CY, 100.3)
    t.image_roll_deg = 20
    fc.on_target(t, st)
    assert len(ctrl.looks) == 1
    assert 0 < (ctrl.looks[-1].head_roll_deg or 0) <= 10
    ctrl._state.target.head_roll_deg = 5
    fc.on_target(None, VisionStatus(mode="off", state="idle"))
    assert ctrl.looks[-1].head_roll_deg == 0


def test_tilt_compensates_camera_rotation_and_returns_upright() -> None:
    from reachy_assistant.config import load_settings
    from reachy_assistant.robot.motion import PoseLimiter

    cfg = load_settings().robot
    ctrl = StubController()
    fc = FollowController(ctrl, limits=cfg.limits)
    limiter = PoseLimiter(cfg)
    history = [(100.0, Pose())]
    rolls = []
    for i in range(400):
        now = 100.0 + i * 0.02
        pose = limiter.step(0.02)
        ctrl._state.present = pose
        fc.record_pose(now, pose)
        history.append((now, pose))
        if i % 2 == 0:
            captured = next(p for ts, p in reversed(history) if ts <= max(100.0, now - 0.25))
            human_roll = 20 if i < 150 else 0
            t, _ = _locked(CX, CY, now)
            t.image_roll_deg = human_roll - captured.head_roll_deg
            req = fc.plan(t, FRAME, now)
            if req is not None:
                limiter.set_target(req)
                ctrl._state.target = limiter.target()
        rolls.append(pose.head_roll_deg)
    assert max(rolls) <= 10.001
    assert rolls[149] > 9
    assert abs(rolls[-1]) < 0.1
