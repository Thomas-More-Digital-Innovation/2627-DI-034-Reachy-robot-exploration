"""Safe shutdown for probes. NEVER disable the motors without first going to the sleep pose:
a limp head drops onto the body."""

import time

import requests


def safe_shutdown(host: str) -> None:
    base = f"http://{host}:8000"
    try:
        requests.post(f"{base}/api/move/play/goto_sleep", timeout=5)
        t0 = time.time()
        # wait until the sleep move has finished before cutting torque
        while time.time() - t0 < 6:
            if not requests.get(f"{base}/api/move/running", timeout=2).json():
                break
            time.sleep(0.2)
        time.sleep(0.5)
    finally:
        requests.post(f"{base}/api/motors/set_mode/disabled", timeout=5)
