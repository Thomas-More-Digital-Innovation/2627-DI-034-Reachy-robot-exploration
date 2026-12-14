"""Phase 0 probe: SLOW body rotation, and body + small head correction.

Head yaw in create_head_pose is in the world frame (head yaw ±180, body ±160, head-body
difference max 65 deg), so for a pure body turn the head yaw is commanded equal to the body
yaw (head turns along, no relative motion).

1. Pre-checks (no app, no running move) else abort without motion.
2. Enable motors (targets pinned to present: no snap); head + body to neutral over 4 s.
3. Body +20 over 5 s, hold 3 s; -20 over 8 s, hold 3 s; 0 over 5 s, hold 3 s (peak ~6-8 deg/s).
4. Body +15 over 5 s, then head +5 relative (world yaw 20) over 3 s, hold; back to 0 over 5 s.
5. safe_shutdown: sleep pose, wait until finished, then motors off.
"""

import json
import math
import time

import numpy as np
import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"
BASE = f"http://{HOST}:8000"


def get(path: str):
    return requests.get(f"{BASE}{path}", timeout=3).json()


def measure(label: str, m: ReachyMini, cmd_body: float, cmd_head: float, secs: float = 1.0) -> None:
    body, head = [], []
    end = time.time() + secs
    while time.time() < end:
        body.append(math.degrees(m.get_current_joint_positions()[0][0]))
        p = m.get_current_head_pose()
        head.append(math.degrees(math.atan2(p[1, 0], p[0, 0])))
        time.sleep(0.05)
    b, h = float(np.mean(body)), float(np.mean(head))
    print(json.dumps({"step": label, "cmd_body": cmd_body, "body": round(b, 2), "body_err": round(cmd_body - b, 2),
                      "cmd_head_world": cmd_head, "head_world": round(h, 2), "head_err": round(cmd_head - h, 2),
                      "head_rel_body": round(h - b, 2)}), flush=True)


def move(m: ReachyMini, body_deg: float, head_world_deg: float, dur: float) -> None:
    m.goto_target(head=create_head_pose(yaw=head_world_deg, degrees=True),
                  body_yaw=math.radians(body_deg), duration=dur)


app, running = get("/api/apps/current-app-status"), get("/api/move/running")
if app is not None or running:
    raise SystemExit(f"ABORT, robot busy: app={app} running={running}")

try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15,
                    automatic_body_yaw=False) as m:
        m.stop_head_tracking()
        m.enable_motors()
        move(m, 0, 0, 4.0); time.sleep(1.0); measure("neutral", m, 0, 0)

        for body, dur in ((20, 5.0), (-20, 8.0), (0, 5.0)):
            move(m, body, body, dur)
            time.sleep(2.0)
            measure(f"body {body:+d}", m, body, body)

        move(m, 15, 15, 5.0); time.sleep(2.0); measure("body +15", m, 15, 15)
        move(m, 15, 20, 3.0); time.sleep(2.0); measure("body +15, head +5 rel", m, 15, 20)
        move(m, 0, 0, 5.0); time.sleep(1.0); measure("back to 0", m, 0, 0)
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("safe shutdown done", flush=True)
