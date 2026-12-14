"""Phase 0 probe: head yaw accuracy and video latency, verified with the camera.

1. Accuracy: command yaws with set_target (streamed) and goto_target; compare commanded yaw,
   reported yaw (SDK pose) and the real rotation measured from the image shift
   (phase correlation against the yaw=0 frame).
2. Latency: small yaw steps; time from command until the reported pose moves and until the
   video image moves.

MOVES THE HEAD. Starts with wake_up, always ends via safety.safe_shutdown (sleep pose first,
then motors off). Needs GST_PLUGIN_PATH=<repo>/code/.gst-plugins.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

from safety import safe_shutdown

HOST = "10.42.0.1"
FX_720P = 550.36  # from the SDK's wireless 720p calibration (camera_constants.py)
DS = 4  # downsample factor for image registration
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out_dir.mkdir(parents=True, exist_ok=True)


def gray(frame: np.ndarray) -> np.ndarray:
    g = frame[::DS, ::DS].astype(np.float32).mean(axis=2)
    return g - g.mean()


_WIN = None


def shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Horizontal shift (px, full resolution) of b relative to a, and peak sharpness."""
    global _WIN
    if _WIN is None or _WIN.shape != a.shape:
        _WIN = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2(a * _WIN), np.fft.fft2(b * _WIN)
    r = fa * np.conj(fb)
    c = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    if ix > a.shape[1] // 2:
        ix -= a.shape[1]
    return float(ix * DS), float(c.max() / (c.std() + 1e-9))


def px_to_deg(px: float) -> float:
    return math.degrees(math.atan2(px, FX_720P))


def reported_yaw(m: ReachyMini) -> float:
    p = m.get_current_head_pose()
    return math.degrees(math.atan2(p[1, 0], p[0, 0]))


def fresh_frame(m: ReachyMini, settle: float = 0.15) -> np.ndarray:
    time.sleep(settle)
    f = None
    while f is None:
        f = m.media.get_frame()
    return f


def hold(m: ReachyMini, yaw: float, secs: float) -> None:
    pose = create_head_pose(yaw=yaw, degrees=True)
    end = time.time() + secs
    while time.time() < end:
        m.set_target(head=pose)
        time.sleep(0.02)


res: dict[str, object] = {"accuracy": [], "latency": []}
try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="webrtc", timeout=20,
                    automatic_body_yaw=False) as m:
        m.enable_motors()
        m.stop_head_tracking()
        m.wake_up()
        time.sleep(0.5)

        # ---------- 1. accuracy ----------
        for method in ("set_target", "goto_target"):
            hold(m, 0, 1.5) if method == "set_target" else m.goto_target(
                head=create_head_pose(), body_yaw=None, duration=1.0)
            ref = gray(fresh_frame(m, 0.5))
            from PIL import Image

            Image.fromarray(np.ascontiguousarray(fresh_frame(m, 0)[:, :, ::-1])).save(out_dir / "upright.jpg")
            for yaw in (10, 20, -10, -20, 0):
                if method == "set_target":
                    hold(m, yaw, 1.5)
                else:
                    m.goto_target(head=create_head_pose(yaw=yaw, degrees=True), body_yaw=None, duration=1.0)
                    time.sleep(0.5)
                f = gray(fresh_frame(m, 0.3))
                px, sharp = shift_px(ref, f)
                row = {"method": method, "cmd_yaw": yaw, "reported_yaw": round(reported_yaw(m), 2),
                       "camera_yaw": round(px_to_deg(px), 2), "match_quality": round(sharp, 1)}
                res["accuracy"].append(row)
                print(json.dumps(row), flush=True)

        # ---------- 2. latency (5 small steps, 0 <-> 8 deg) ----------
        hold(m, 0, 1.0)
        for i in range(5):
            a, b = (0, 8) if i % 2 == 0 else (8, 0)
            hold(m, a, 1.0)
            ref = gray(fresh_frame(m, 0.2))
            y0 = reported_yaw(m)
            pose = create_head_pose(yaw=b, degrees=True)
            t_cmd = time.time()
            t_pose = t_video = None
            last = None
            while time.time() - t_cmd < 2.0 and (t_pose is None or t_video is None):
                m.set_target(head=pose)
                if t_pose is None and abs(reported_yaw(m) - y0) > 1.0:
                    t_pose = time.time()
                f = m.media.get_frame()
                if f is not None and t_video is None and (last is None or not np.shares_memory(f, last)):
                    last = f
                    if abs(px_to_deg(shift_px(ref, gray(f))[0])) > 1.0:
                        t_video = time.time()
                time.sleep(0.005)
            row = {"step": f"{a}->{b}",
                   "cmd_to_reported_ms": t_pose and round((t_pose - t_cmd) * 1000),
                   "cmd_to_video_ms": t_video and round((t_video - t_cmd) * 1000)}
            res["latency"].append(row)
            print(json.dumps(row), flush=True)
        hold(m, 0, 1.0)
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("safe shutdown done", flush=True)
