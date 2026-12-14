"""Phase 0 probe: per-motor check + latency, SLOW.

1. Pre-checks: no app running, robot lock free, no move running (else abort, no motion).
2. Rise to neutral over 4 s. For a set of small poses (each reached with a 4 s min-jerk
   goto, then 2 s settle) average target vs present per joint for 1 s.
3. Settling / dead zone: approach yaw 0 from +8 and -8 deg, read yaw after 0.5 s and 3 s.
4. Latency: smooth streamed yaw sine (5 deg, 0.2 Hz, faded in/out over 2 s; peak ~6 deg/s);
   lag of reported yaw and of camera-measured yaw vs command (cross-correlation).
5. safe_shutdown: sleep pose, wait until finished, then motors off.

Needs GST_PLUGIN_PATH=<repo>/code/.gst-plugins for step 4 (camera).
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
NAMES = ["body_yaw", "stewart_1", "stewart_2", "stewart_3", "stewart_4", "stewart_5", "stewart_6"]
FX_720P = 550.36
DS = 4


def get(path: str):
    return requests.get(f"{BASE}{path}", timeout=3).json()


def joint_errors(secs: float = 1.0) -> dict:
    tgt, pre = [], []
    end = time.time() + secs
    while time.time() < end:
        st = get("/api/state/full?with_head_joints=true&with_target_head_joints=true")
        tgt.append(st["target_head_joints"]); pre.append(st["head_joints"])
        time.sleep(0.1)
    t, p = np.degrees(np.mean(tgt, axis=0)), np.degrees(np.mean(pre, axis=0))
    return {n: {"target": round(a, 1), "present": round(b, 1), "err": round(a - b, 1)}
            for n, a, b in zip(NAMES, t, p)}


def yaw_now(m: ReachyMini) -> float:
    p = m.get_current_head_pose()
    return math.degrees(math.atan2(p[1, 0], p[0, 0]))


def gray(f):
    g = f[::DS, ::DS].astype(np.float32).mean(axis=2)
    return g - g.mean()


def shift_deg(a, b, win):
    fa, fb = np.fft.fft2(a * win), np.fft.fft2(b * win)
    r = fa * np.conj(fb)
    c = np.fft.ifft2(r / (np.abs(r) + 1e-9)).real
    _, ix = np.unravel_index(np.argmax(c), c.shape)
    if ix > a.shape[1] // 2:
        ix -= a.shape[1]
    return math.degrees(math.atan2(ix * DS, FX_720P))


def lag_ms(ts, cmd, meas) -> int:
    grid = np.arange(ts[0], ts[-1], 0.005)
    c = np.interp(grid, ts, cmd); c -= c.mean()
    m = np.interp(grid, ts, meas); m -= m.mean()
    return 5 * max(range(0, 200), key=lambda k: float(np.dot(c[: len(c) - k], m[k:])))


# ---- 1. pre-checks (no motion) ----
app, lock, running = get("/api/apps/current-app-status"), get("/api/daemon/robot-app-lock-status"), get("/api/move/running")
if app is not None or lock.get("state") != "free" or running:
    raise SystemExit(f"ABORT, robot busy: app={app} lock={lock} running={running}")

res: dict = {"poses": []}
try:
    with ReachyMini(host=HOST, connection_mode="network", media_backend="webrtc", timeout=20,
                    automatic_body_yaw=False) as m:
        m.stop_head_tracking()
        m.enable_motors()

        # ---- 2. per-joint errors over small poses ----
        poses = [("neutral", {}), ("yaw +10", {"yaw": 10}), ("yaw -10", {"yaw": -10}),
                 ("pitch +8", {"pitch": 8}), ("pitch -8", {"pitch": -8}),
                 ("roll +8", {"roll": 8}), ("roll -8", {"roll": -8}), ("neutral", {})]
        for label, kw in poses:
            m.goto_target(head=create_head_pose(degrees=True, **kw), body_yaw=None, duration=4.0)
            time.sleep(2.0)
            errs = joint_errors()
            worst = max(errs, key=lambda n: abs(errs[n]["err"]))
            row = {"pose": label, "worst_joint": worst, "worst_err": errs[worst]["err"],
                   "errs": {n: e["err"] for n, e in errs.items()}}
            res["poses"].append(row)
            print(json.dumps(row), flush=True)

        # ---- 3. settling / dead zone around yaw 0 ----
        res["settling"] = []
        for start in (8, -8):
            m.goto_target(head=create_head_pose(yaw=start, degrees=True), body_yaw=None, duration=3.0)
            time.sleep(1.0)
            m.goto_target(head=create_head_pose(), body_yaw=None, duration=3.0)
            time.sleep(0.5); y05 = yaw_now(m)
            time.sleep(2.5); y3 = yaw_now(m)
            row = {"from": start, "yaw_after_0.5s": round(y05, 2), "yaw_after_3s": round(y3, 2)}
            res["settling"].append(row)
            print(json.dumps(row), flush=True)

        # ---- 4. latency with a smooth sine ----
        ref = None
        while ref is None:
            ref = m.media.get_frame()
        ref = gray(ref)
        win = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
        ts, cmd, rep, cts, cam = [], [], [], [], []
        last_frame = None
        t0 = time.perf_counter()
        dur, amp, freq = 12.0, 5.0, 0.2
        while (now := time.perf_counter() - t0) < dur:
            env = min(1.0, now / 2.0, (dur - now) / 2.0)  # 2 s fade in/out: no velocity steps
            y = env * amp * math.sin(2 * math.pi * freq * now)
            m.set_target(head=create_head_pose(yaw=y, degrees=True))
            ts.append(now); cmd.append(y); rep.append(yaw_now(m))
            f = m.media.get_frame()
            if f is not None and (last_frame is None or not np.shares_memory(f, last_frame)):
                last_frame = f
                cts.append(now); cam.append(-shift_deg(ref, gray(f), win))
            time.sleep(0.02)
        res["lag_reported_ms"] = lag_ms(ts, cmd, rep)
        cmd_at_cam = np.interp(cts, ts, cmd)
        res["lag_camera_ms"] = lag_ms(cts, list(cmd_at_cam), cam) if len(cts) > 50 else None
        res["camera_amp_deg"] = round(float(np.ptp(cam) / 2), 2) if cam else None
        res["reported_amp_deg"] = round(float(np.ptp(rep) / 2), 2)
        print(json.dumps({k: res[k] for k in ("lag_reported_ms", "lag_camera_ms", "camera_amp_deg", "reported_amp_deg")}), flush=True)

        m.goto_target(head=create_head_pose(), body_yaw=None, duration=3.0)
finally:
    safe_shutdown(HOST)  # sleep pose first, then torque off
    print("safe shutdown done", flush=True)
