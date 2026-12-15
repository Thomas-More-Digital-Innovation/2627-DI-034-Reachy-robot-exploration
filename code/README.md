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

## Speech pipeline

```text
mic 16 kHz ─► DeepFilterNet3 ─► Silero VAD ─► Smart Turn v3.2 ─► Whisper large-v3 ─► LLM ─► TTS ─► speaker
              (native libdf)    (onnxruntime, CPU)                (Speaches, GPU, nl/en)

TTS: Dutch answer  ─► Supertonic 3 (Dutch + the English terms, same voice; code/services/supertonic, GPU)
     English answer ─► Kokoro (Speaches)      the reply language follows the language the user spoke
```

```bash
# one-time: Speaches server (STT + TTS) on the laptop GPU, models download on first start
docker compose -f services/speaches/docker-compose.yml up -d
# Supertonic 3 TTS on the GPU (127.0.0.1:8001); keep it running next to the backend
uv run --project services/supertonic python services/supertonic/serve.py
# one-time: DeepFilterNet3 native library + model (needs cargo); without it the mic audio is not denoised
./scripts/build-deepfilter.sh
```

Silero VAD and Smart Turn download themselves to `code/.models/` on first use. Settings live in
`config/voice.yaml` (`stt`, `tts`, `listen`) and the Speaches URL in `config/endpoints.yaml`.
Hands-free mode is a toggle in the GUI; push-to-talk keeps working. Dutch-conjugated English verbs
("merget", "gecommit") are spoken in English ("merged", "committed").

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
