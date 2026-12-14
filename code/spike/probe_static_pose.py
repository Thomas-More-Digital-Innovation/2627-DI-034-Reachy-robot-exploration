"""Phase 0 probe: static head yaw accuracy. Commands fixed yaws, compares target vs measured
(SDK pose and REST /api/state/full). Moves the head! Always ends with motors disabled."""

import json
import math
import time

import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"
BASE = f"http://{HOST}:8000"

try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15,
                    automatic_body_yaw=False) as m:
        m.enable_motors(); m.stop_head_tracking(); m.wake_up(); time.sleep(0.5)
        for y in (0, 10, 20, -20, 0):
            m.goto_target(head=create_head_pose(yaw=y, degrees=True), body_yaw=None, duration=1.0)
            time.sleep(1.0)
            p = m.get_current_head_pose()
            st = requests.get(f"{BASE}/api/state/full", timeout=2).json()
            j = m.get_current_joint_positions()
            print(json.dumps({
                "cmd_yaw": y,
                "sdk_pose_yaw": round(math.degrees(math.atan2(p[1, 0], p[0, 0])), 2),
                "rest_head_yaw": round(math.degrees(st["head_pose"]["yaw"]), 2),
                "rest_target_yaw": st["target_head_pose"] and round(math.degrees(st["target_head_pose"]["yaw"]), 2),
                "body_yaw": round(math.degrees(j[0][0]), 2),
            }), flush=True)
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("motors disabled", flush=True)
