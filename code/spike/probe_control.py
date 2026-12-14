"""Phase 0 probe: control-path latency.

Measures REST round-trip, SDK state reads, set_target streaming rate and the lag
between commanded and measured head yaw (small +-10 deg sine). Moves the head!
Ends with goto_sleep + disable_motors.

Usage: uv run python probe_control.py [--no-motion]
"""

import json
import math
import statistics
import sys
import time

import numpy as np
import requests
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

HOST = "10.42.0.1"
BASE = f"http://{HOST}:8000"


def ms(xs: list[float]) -> str:
    xs = sorted(xs)
    return f"p50={statistics.median(xs) * 1e3:.1f}ms p95={xs[int(len(xs) * 0.95) - 1] * 1e3:.1f}ms max={xs[-1] * 1e3:.1f}ms"


def yaw_deg(pose: np.ndarray) -> float:
    return math.degrees(math.atan2(pose[1, 0], pose[0, 0]))


results: dict[str, object] = {}

# 1. REST round trip
s = requests.Session()
rtt = []
for _ in range(50):
    t = time.perf_counter()
    s.get(f"{BASE}/api/state/full", timeout=2).raise_for_status()
    rtt.append(time.perf_counter() - t)
results["rest_state_full_rtt"] = ms(rtt)

doa = []
for _ in range(20):
    t = time.perf_counter()
    doa.append(s.get(f"{BASE}/api/state/doa", timeout=2).json())
results["doa_samples"] = doa[:3]

with ReachyMini(host=HOST, connection_mode="network", media_backend="no_media", timeout=15) as m:
    # 2. SDK state read
    lat = []
    for _ in range(50):
        t = time.perf_counter()
        m.get_current_head_pose()
        lat.append(time.perf_counter() - t)
    results["sdk_get_head_pose"] = ms(lat)

    if "--no-motion" not in sys.argv:
        m.enable_motors()
        m.stop_head_tracking()
        m.wake_up()
        time.sleep(0.5)

        # 3. Stream a sine on head yaw at 50 Hz, record commanded vs measured
        amp, freq, rate, dur = 10.0, 0.5, 50.0, 6.0
        cmd, meas, ts, send = [], [], [], []
        t0 = time.perf_counter()
        nxt = t0
        while (now := time.perf_counter()) - t0 < dur:
            y = amp * math.sin(2 * math.pi * freq * (now - t0))
            ts0 = time.perf_counter()
            m.set_target(head=create_head_pose(yaw=y, degrees=True))
            send.append(time.perf_counter() - ts0)
            cmd.append(y)
            meas.append(yaw_deg(m.get_current_head_pose()))
            ts.append(now - t0)
            nxt += 1 / rate
            time.sleep(max(0.0, nxt - time.perf_counter()))
        n = len(ts)
        results["stream_achieved_hz"] = round(n / (ts[-1] - ts[0]), 1)
        results["set_target_call"] = ms(send)
        # lag via cross-correlation on a uniform grid
        grid = np.arange(0, ts[-1], 0.005)
        c = np.interp(grid, ts, cmd)
        me = np.interp(grid, ts, meas)
        c -= c.mean()
        me -= me.mean()
        best = max(range(0, 200), key=lambda k: float(np.dot(c[: len(c) - k], me[k:])))
        results["cmd_to_measured_lag_ms"] = best * 5
        results["measured_amplitude_deg"] = round(float(np.ptp(meas[n // 3 :]) / 2), 2)

        m.goto_target(head=create_head_pose(), duration=1.0)
        m.goto_sleep()
        m.disable_motors()

print(json.dumps(results, indent=2))
