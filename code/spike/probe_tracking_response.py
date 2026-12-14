"""Phase 0 probe: how faithfully the head follows a streamed yaw sine.

Compares automatic_body_yaw on/off and two frequencies; records head yaw (world)
and body yaw. Moves the head! Ends with goto_sleep + disable_motors.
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


def yaw_deg(pose):
    return math.degrees(math.atan2(pose[1, 0], pose[0, 0]))


def run(m, freq, amp=10.0, dur=6.0, rate=50.0):
    cmd, head, body, ts = [], [], [], []
    t0 = time.perf_counter()
    nxt = t0
    while (now := time.perf_counter()) - t0 < dur:
        y = amp * math.sin(2 * math.pi * freq * (now - t0))
        m.set_target(head=create_head_pose(yaw=y, degrees=True))
        head.append(yaw_deg(m.get_current_head_pose()))
        body.append(math.degrees(m.get_current_joint_positions()[0][0]))
        cmd.append(y)
        ts.append(now - t0)
        nxt += 1 / rate
        time.sleep(max(0.0, nxt - time.perf_counter()))
    grid = np.arange(0, ts[-1], 0.005)
    c = np.interp(grid, ts, cmd); c -= c.mean()
    h = np.interp(grid, ts, head); h -= h.mean()
    lag = max(range(0, 200), key=lambda k: float(np.dot(c[: len(c) - k], h[k:]))) * 5
    k = len(head) // 3
    return {"freq_hz": freq, "head_amp_deg": round(float(np.ptp(head[k:]) / 2), 2),
            "body_amp_deg": round(float(np.ptp(body[k:]) / 2), 2), "lag_ms": lag}


out = []
try:
    for auto in (True, False):
        with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media",
                        timeout=15, automatic_body_yaw=auto) as m:
            m.enable_motors(); m.stop_head_tracking(); m.wake_up(); time.sleep(0.5)
            for f in (0.2, 0.5):
                r = run(m, f); r["automatic_body_yaw"] = auto; out.append(r)
                print(json.dumps(r), flush=True)
                m.goto_target(head=create_head_pose(), duration=0.8)
finally:
    # Always leave the robot limp, even if the SDK connection dropped.
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("motors disabled", flush=True)
