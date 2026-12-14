"""Following: dead zone, latency compensation, body/head split, rate limiting."""

from reachy_assistant.robot.types import LookRequest, Pose, RobotState
from reachy_assistant.vision.camera import intrinsics
from reachy_assistant.vision.follow import FollowConfig, FollowController
from reachy_assistant.vision.types import Target, VisionStatus

K = intrinsics()
CX, CY = float(K[0, 2]), float(K[1, 2])
FRAME = (1280, 720)


class StubController:
    def __init__(self, target: Pose | None = None) -> None:
        self._state = RobotState(target=target or Pose(), awake=True)
        self.looks: list[LookRequest] = []

    def state(self) -> RobotState:
        return self._state

    def look(self, req: LookRequest) -> None:
        self.looks.append(req)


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
    assert (req.body_yaw_deg or 0) > 15
    assert req.head_yaw_deg == req.body_yaw_deg
    ctrl._state.target = Pose(body_yaw_deg=req.body_yaw_deg or 0)
    ctrl._state.present = Pose(body_yaw_deg=req.body_yaw_deg or 0)
    next_req = fc.plan(_locked(60, CY, 100.3)[0], FRAME, 100.4)
    assert next_req is not None
    assert abs(next_req.head_yaw_deg or 0) < 1e-6


def test_uses_pose_at_capture_time_not_present() -> None:
    ctrl = StubController(target=Pose(body_yaw_deg=0.0))
    fc = _fc(ctrl, gain=1.0, video_latency_s=0.25)
    fc.record_pose(99.0, Pose(head_yaw_deg=0.0))  # where the head was when the frame was taken
    fc.record_pose(100.0, Pose(head_yaw_deg=10.0))  # it has moved on since
    t, st = _locked(CX - 120, CY, 99.25)  # frame grabbed at 99.25 -> seen from pose at 99.0
    fc.on_target(t, st)
    (req,) = ctrl.looks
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
