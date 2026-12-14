"""Phase 0 probe: hold a head yaw via set_target (50 Hz) and via goto_target; report pose and
joint positions to see whether the Stewart platform actually moves. Ends with motors disabled."""

import json
import math
import time

import numpy as np
import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"


def snap(m, label):
    p = m.get_current_head_pose()
    head_j, ant = m.get_current_joint_positions()
    print(json.dumps({"label": label,
                      "pose_yaw": round(math.degrees(math.atan2(p[1, 0], p[0, 0])), 2),
                      "pose_xyz_mm": [round(v * 1000, 1) for v in p[:3, 3]],
                      "joints_deg": [round(math.degrees(v), 1) for v in head_j]}), flush=True)


try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15,
                    automatic_body_yaw=False) as m:
        m.enable_motors(); m.stop_head_tracking(); m.wake_up(); time.sleep(0.5)
        snap(m, "after wake_up")
        target = create_head_pose(yaw=20, degrees=True)
        print("target matrix yaw:", round(math.degrees(math.atan2(target[1, 0], target[0, 0])), 2))
        t0 = time.time()
        while time.time() - t0 < 2.0:
            m.set_target(head=target); time.sleep(0.02)
        snap(m, "set_target yaw=20 held 2s")
        m.goto_target(head=create_head_pose(), body_yaw=0.0, duration=1.0); time.sleep(0.5)
        snap(m, "goto neutral")
        m.goto_target(head=create_head_pose(yaw=20, degrees=True), body_yaw=0.0, duration=1.0); time.sleep(0.5)
        snap(m, "goto yaw=20 body_yaw=0")
        m.goto_target(head=create_head_pose(), body_yaw=math.radians(20), duration=1.0); time.sleep(0.5)
        snap(m, "goto neutral head, body_yaw=20")
        m.goto_target(head=create_head_pose(), body_yaw=0.0, duration=1.0)
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("motors disabled", flush=True)
