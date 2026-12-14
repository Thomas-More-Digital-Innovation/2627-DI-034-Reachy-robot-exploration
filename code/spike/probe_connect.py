"""Phase 0 probe: connect to the robot with the SDK and (optionally) grab a camera frame.

Usage: uv run python probe_connect.py [no_media|webrtc|default]
"""

import sys
import time

from reachy_mini import ReachyMini

HOST = "10.42.0.1"

backend = sys.argv[1] if len(sys.argv) > 1 else "webrtc"
t = time.time()
print("connecting with media_backend =", backend, flush=True)
with ReachyMini(host=HOST, connection_mode="network", media_backend=backend, timeout=15, log_level="INFO") as m:
    print(f"connected in {time.time() - t:.2f}s", flush=True)
    if backend != "no_media":
        t = time.time()
        f = None
        while f is None and time.time() - t < 20:
            f = m.media.get_frame()
            time.sleep(0.05)
        print(f"first frame after {time.time() - t:.2f}s", None if f is None else f.shape, flush=True)
print("closed", flush=True)
