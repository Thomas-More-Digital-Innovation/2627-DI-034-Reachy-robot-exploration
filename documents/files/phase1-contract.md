# Phase 1 contract: backend ↔ frontend ↔ robot controller

## Layout

```text
code/backend/                      # uv project, Python 3.12 (requires-python ">=3.12,<3.13")
  pyproject.toml                   # name "reachy-assistant"
  reachy_assistant/
    __init__.py
    config.py                      # Settings loaded from config/*.yaml + env
    robot/types.py                 # EXACT content below (shared)
    robot/fake.py                  # FakeRobotController (simulated, for dev/tests)
    robot/reachy.py                # ReachyRobotController (real robot)
    api/app.py                     # FastAPI app factory: create_app(controller) + main()
    api/routes.py
  tests/
code/frontend/                     # Vite + React + TypeScript
config/endpoints.yaml              # model endpoints (used from phase 2)
config/robot.yaml                  # robot host + motion limits
```

Backend port: **8100**. The frontend dev server (Vite, port 5173) proxies `/api` and `/ws` to `http://localhost:8100`. In production the backend serves `code/frontend/dist` at `/`.

## `reachy_assistant/robot/types.py` (shared, exact)

```python
"""Shared robot types used by the API and all RobotController implementations."""

from __future__ import annotations

from typing import Literal, Optional, Protocol

import numpy as np
from pydantic import BaseModel, Field


class Pose(BaseModel):
    """Robot aim. head_yaw_deg is RELATIVE to the body; positive = robot's left."""

    body_yaw_deg: float = 0.0
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0  # positive = look down (SDK convention)


class Doa(BaseModel):
    angle_deg: float  # 0 = left, 90 = front, 180 = right (daemon convention)
    speech: bool


class RobotState(BaseModel):
    connected: bool = False
    motors: Literal["enabled", "disabled", "unknown"] = "unknown"
    awake: bool = False            # True after wake() completed, False after sleep()
    busy: bool = False             # a wake/sleep sequence is running
    conflict: Optional[str] = None # e.g. another app holds the robot ("reachy_mini_conversation_app")
    present: Pose = Field(default_factory=Pose)
    target: Pose = Field(default_factory=Pose)
    doa: Optional[Doa] = None
    message: Optional[str] = None  # last notable event, human readable
    ts: float = 0.0                # unix time of this state


class LookRequest(BaseModel):
    """Absolute target; None = keep current target for that axis."""

    body_yaw_deg: Optional[float] = None
    head_yaw_deg: Optional[float] = None
    head_pitch_deg: Optional[float] = None


class NudgeRequest(BaseModel):
    """Relative change added to the current target."""

    d_body_yaw_deg: float = 0.0
    d_head_yaw_deg: float = 0.0
    d_head_pitch_deg: float = 0.0


class RobotController(Protocol):
    """Single owner of robot motion. All motion is ramped/rate-limited inside the controller.

    Implementations clamp targets to configured limits. look/nudge are ignored (with a message
    in state) while not awake or busy. Methods must not block longer than ~50 ms except
    wake()/sleep(), which may block until the sequence finishes.
    """

    def start(self) -> None: ...
    def shutdown(self) -> None: ...          # MUST end in sleep pose before motors off
    def state(self) -> RobotState: ...
    def latest_frame(self) -> Optional[np.ndarray]: ...  # BGR uint8 HxWx3, or None
    def wake(self) -> None: ...
    def sleep(self) -> None: ...
    def look(self, req: LookRequest) -> None: ...
    def nudge(self, req: NudgeRequest) -> None: ...
    def stop(self) -> None: ...              # freeze target at present pose, motors stay on
```

## HTTP / WebSocket API

All JSON. Errors: HTTP 4xx/5xx with `{"detail": "..."}`.

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/api/health` | – | `{"status":"ok","robot":{"connected":bool},"version":"0.1.0"}` |
| GET | `/api/robot/state` | – | `RobotState` |
| POST | `/api/robot/wake` | – | `RobotState` (after the sequence completes) |
| POST | `/api/robot/sleep` | – | `RobotState` (after the sequence completes) |
| POST | `/api/robot/look` | `LookRequest` | `RobotState` (immediately; motion continues) |
| POST | `/api/robot/nudge` | `NudgeRequest` | `RobotState` |
| POST | `/api/robot/stop` | – | `RobotState` |
| GET | `/api/video/mjpeg` | – | `multipart/x-mixed-replace; boundary=frame` JPEG stream, ≤15 fps, frames resized to max width 960, quality 75 |
| GET | `/api/video/snapshot.jpg` | – | single JPEG, 503 if no frame |
| WS | `/ws/state` | – | server pushes `{"type":"robot_state","state":RobotState}` at 10 Hz |

wake/sleep run in a worker thread (`run_in_threadpool`) so the event loop isn't blocked.

## Motion limits (config/robot.yaml defaults)

```yaml
host: 10.42.0.1
stop_conflicting_apps: true      # stop the conversation app if it holds the robot
limits:
  body_yaw_deg: [-90, 90]
  head_yaw_deg: [-12, 12]        # relative to body; head is imprecise (Phase 0)
  head_pitch_deg: [-15, 15]
speed:
  body_deg_s: 15
  body_deg_s2: 30
  head_deg_s: 10
  head_deg_s2: 20
control_hz: 50
```
