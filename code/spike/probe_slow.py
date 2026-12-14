"""Phase 0 probe: SLOW motion. Find what overrides head targets, and check a slow yaw.

1. Enable motors (daemon pins targets to the present pose: no snap) and rise to neutral
   over 4 s. Wake_up is NOT used (its 0.2 s roll is too fast).
2. Send NOTHING for 10 s; poll move/running and target vs present joints every 0.5 s.
3. One slow min-jerk turn to yaw 10 deg over 4 s (peak ~4.7 deg/s), hold 3 s without sending,
   then back to 0 over 4 s.
4. safe_shutdown: sleep pose, wait until finished, then motors off.
"""

import json
import math
import time

import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"
BASE = f"http://{HOST}:8000"
Q = ("with_head_joints=true&with_target_head_joints=true&with_head_pose=true"
     "&with_target_head_pose=true&with_control_mode=true")


def state(label: str) -> dict:
    st = requests.get(f"{BASE}/api/state/full?{Q}", timeout=2).json()
    running = requests.get(f"{BASE}/api/move/running", timeout=2).json()
    tj, pj = st.get("target_head_joints"), st.get("head_joints")
    row = {
        "t": label,
        "move_running": running,
        "target_yaw": st.get("target_head_pose") and round(math.degrees(st["target_head_pose"]["yaw"]), 1),
        "present_yaw": round(math.degrees(st["head_pose"]["yaw"]), 1),
        "target_joints": tj and [round(math.degrees(v), 1) for v in tj],
        "max_joint_err": tj and pj and round(max(abs(math.degrees(a - b)) for a, b in zip(tj, pj)), 1),
    }
    print(json.dumps(row), flush=True)
    return row


try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15,
                    automatic_body_yaw=False) as m:
        m.stop_head_tracking()
        m.enable_motors()
        state("after enable")
        m.goto_target(head=create_head_pose(), body_yaw=None, duration=4.0)
        state("neutral reached")

        t0 = time.time()
        while time.time() - t0 < 10:
            time.sleep(0.5)
            state(f"idle +{time.time() - t0:.1f}s")

        m.goto_target(head=create_head_pose(yaw=10, degrees=True), body_yaw=None, duration=4.0)
        state("after slow turn to 10")
        for i in range(3):
            time.sleep(1.0)
            state(f"hold 10 +{i + 1}s")
        m.goto_target(head=create_head_pose(), body_yaw=None, duration=4.0)
        state("back at 0")
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("safe shutdown done", flush=True)
