"""Phase 0 probe: do all Stewart motors follow their targets? Holds head yaw 0/+15/-15 via
set_target and compares target vs present joint angles from /api/state/full.
MOVES THE HEAD. Starts with wake_up, always ends via safe_shutdown."""

import json
import math
import time

import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"
Q = ("with_head_joints=true&with_target_head_joints=true&with_head_pose=true"
     "&with_target_head_pose=true&with_body_yaw=true&with_target_body_yaw=true&with_control_mode=true")


def deg(v):
    return None if v is None else [round(math.degrees(x), 1) for x in v]


try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15,
                    automatic_body_yaw=False) as m:
        m.enable_motors(); m.stop_head_tracking(); m.wake_up(); time.sleep(0.5)
        for yaw in (0, 15, -15, 0):
            pose = create_head_pose(yaw=yaw, degrees=True)
            end = time.time() + 2.0
            while time.time() < end:
                m.set_target(head=pose); time.sleep(0.02)
            st = requests.get(f"http://{HOST}:8000/api/state/full?{Q}", timeout=2).json()
            tj, pj = st.get("target_head_joints"), st.get("head_joints")
            print(json.dumps({
                "cmd_yaw": yaw, "mode": st.get("control_mode"),
                "target_joints": deg(tj), "present_joints": deg(pj),
                "error_deg": tj and pj and [round(math.degrees(a - b), 1) for a, b in zip(tj, pj)],
                "target_pose_yaw": st.get("target_head_pose") and round(math.degrees(st["target_head_pose"]["yaw"]), 1),
                "present_pose_yaw": round(math.degrees(st["head_pose"]["yaw"]), 1),
            }), flush=True)
finally:
    safe_shutdown(HOST)
    print("safe shutdown done", flush=True)
