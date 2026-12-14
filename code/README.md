# Reachy classroom assistant: code

## Run

```bash
# one-time: GStreamer WebRTC plugin for robot video (Docker)
./scripts/build-gst-webrtc.sh

# build the web GUI (served by the backend)
cd frontend && npm ci && npm run build && cd ..

# backend + GUI on http://localhost:8100
cd backend
REACHY_FAKE=1 uv run reachy-assistant   # simulated robot, no hardware
uv run reachy-assistant                 # real robot (config/robot.yaml: host 10.42.0.1)
```

For GUI development, run `npm run dev` in `frontend/` (port 5173, proxies `/api` and `/ws` to 8100).

## Checks

```bash
cd backend && uv run ruff check . && uv run ruff format --check . && uv run mypy reachy_assistant && uv run pytest -q
cd frontend && npm run lint && npm test && npm run build
```

## Robot safety (see documents/files/phase0-results.md)

- The controller is the **only** motion owner. On start it stops a conflicting daemon app (e.g. the conversation app) if `stop_conflicting_apps: true`.
- Starting the backend does **not** move the robot. Motion begins only after **Wake** (one slow 4 s move).
- Live aiming is rate-limited (body 15°/s, head 10°/s) with acceleration limits. **Stop** brakes smoothly.
- **Sleep** and backend shutdown always go to the sleep pose first, then switch the motors off.
- The body does the coarse aiming; the head stays within ±12° (yaw) and ±15° (pitch).
