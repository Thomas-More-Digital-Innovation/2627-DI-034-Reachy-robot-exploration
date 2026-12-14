# Phase 0: spike results

Date: 2026-12-14. Branch `phase0-spike`. Laptop on the robot's hotspot (`reachy-mini-ap`), robot at `10.42.0.1`, daemon and SDK version 1.14.0. Probe scripts are in `code/spike/`.

## Setup notes

- **Python version:** use Python **3.12** (`uv python pin 3.12`). On 3.14 `reachy-mini` falls back to building `rustypot` from source, which fails with Debian's rustc 1.85.
- **Media plugin:** the `webrtc` media backend needs the GStreamer **Rust webrtc plugin** (`webrtcsrc`). Debian 13 doesn't ship it, so build it with `code/scripts/build-gst-webrtc.sh` (Docker, gst-plugins-rs 0.14.5) and set `GST_PLUGIN_PATH=code/.gst-plugins`.
- **Robot clock:** the robot's clock is wrong (it showed 2026-11-09). The hotspot has no time sync, so robot and laptop timestamps can't be compared.

## Results

| Item | Result |
|---|---|
| SDK control connection (WebSocket :8000) | ✅ 0.26 s |
| REST round trip (`/api/state/full`) | 8.8 ms typical, 15.6 ms worst 5%, 24 ms max |
| `set_target` streaming | ✅ 50 Hz sustained, about 0.1 ms per call |
| Sound direction (`/api/state/doa`) | ✅ responds; the SDK's `media.get_DoA()` does not work remotely (it looks for a USB mic on the laptop) |
| WebRTC media connection | ✅ 0.09 s, first frame after 1.6 s |
| Camera | ✅ 1280×720, 30 fps |
| Microphone | ✅ 16 kHz, 2 channels, 20 ms chunks (320 samples). Background level about −24 dBFS. |
| Speaker (`push_audio_sample`) | ✅ beeps heard in the room. The hardware echo cancellation removes them from the mic, so the speaker-to-mic delay can't be measured that way. |
| Command → reported head motion | about 130–220 ms *(noisy: measured while the conversation app was still running)* |
| Command → visible on camera | about 200–420 ms *(same caveat; to measure again)* |
| Slow `goto_target` yaw 10° (4 s, min-jerk) | ✅ 10.6° reached and held without drift *(with the conversation app stopped)* |

## Key findings

1. **Pollen's conversation app is set as the robot's startup app** (`/api/apps/startup-app`). When it runs it holds the robot lock and streams a breathing animation. That overrides every `set_target` and `goto_target`, so the head barely moved and shook.
   - Our software must stop it (`POST /api/apps/stop-current-app`) or change the startup app.
   - Our controller must be the **only** motion owner.
2. **Safe motion rules:**
   - **Never cut torque outside the sleep pose:** the head drops onto the body. Always go to sleep first, wait until `/api/move/running` is empty, then disable (`code/spike/safety.py`).
   - Moves must be slow and smooth. No step targets; ramp everything (min-jerk / rate limits). The `wake_up()` animation includes a fast 0.2 s roll.
   - Enabling the motors is safe: the daemon first sets every target to the present position.
   - The daemon **ignores `set_target` while a move is running**, so don't mix `goto_target` and streaming.
   - Losing the WebRTC session frees the lock, and the daemon then does an "idle reset" (sleep, then motors off) after 1.5 s.
3. **Motor check (2026-12-14, slow, app stopped, autostart disabled):**
   - **stewart_2** sits a constant **−10 to −13°** from its target (present beyond target) in every pose. The exception is roll −8°, where it improves to −3.5°.
   - **stewart_5** is off by **+3 to +10°** in the opposite direction, and stewart_4 by up to −6°. All other joints are within 2.5°.
   - The errors don't settle out over time. Two motors with steady errors of opposite sign suggests they are fighting each other through the closed Stewart linkage, i.e. a calibration offset or a mechanical bind (rod, ball joint, cable) on 2 or 5.
   - **Dead zone:** returning to yaw 0 stops at **+4.0°** coming from +8 and **+0.7°** coming from −8, and stays there after 3 s. That is about 3–4° of hysteresis.
   - **Small smooth motion:** a 5° / 0.2 Hz sine reached only 2.0° (reported) or 3.1° (camera), with a lag of **440 ms (reported)** and **675 ms (camera)**. Small, slow following moves are currently poor.
   - Not known whether this existed before the three accidental head drops earlier that day.
4. **Body rotation (slow, 5–8 s moves):**
   - The body is **accurate within 0.3°** at 0, ±15 and ±20°, and the head turns along with it.
   - The head keeps a constant offset of about **−1.5 to −2°** relative to the body.
   - A +5° head correction on top of the body reached about **+3.1°** (dead zone again).
   - Design consequence: let the **body do the aiming** and use the head only for small corrections (plus about 2° offset compensation).
5. **Open issues:**
   - One Stewart joint has a constant error of about 10–11° between target and present, even at rest. Find out which joint and whether it is calibration or mechanical.
   - Returning to yaw 0° read 5° (and 2.6° after rising to neutral). Check whether this is settling time or a dead zone.
   - Measure the video and control latency again with the app stopped.

## GPU servers (2026-12-14, read-only checks)

| Server | Endpoint | Reachable | Ollama | Models |
|---|---|---|---|---|
| RTX 3090 Ti | `http://10.19.10.231:11434` (via ethernet) | ✅ 9 ms | 0.35.1 | `qwen3.8:27b` (Q4_K_M, 17.7 GB, already loaded), `bge-m3`, `glm-5.3:cloud`. Shared with the IMODAR project. |
| V100 cluster, LLM (our part) | `http://172.16.41.11:11438`, OpenAI-style API (**VPN only**) | ✅ 14 ms | llama.cpp server | `qwen3.8:27b` (Q4_K_M, 27.3B, context 16384) |
| V100 cluster, Ollama (our part) | `http://172.16.41.11:11435` (VPN only) | ❌ no answer (8 s timeout) | – | – |

Notes:
- The laptop reaches both servers over ethernet/VPN while Wi-Fi stays on the robot's hotspot.
- Our part of the V100 cluster is `LLM_URL=http://172.16.41.11:11438` with `LLM_API_STYLE=openai` (llama.cpp, `/v1/...`) and `OLLAMA_URL=http://172.16.41.11:11435` (down at test time). Port 11434 on the cluster is someone else's Ollama: don't use it.
- The RTX already serves `qwen3.8:27b`, a good main-LLM candidate. It is shared with IMODAR, so watch VRAM: the 27B model plus STT/TTS may not fit together in 24 GB.

## LLM speed (V100 `:11438`, `qwen3.8:27b`, thinking off)

Three short Dutch classroom questions, streamed (`code/spike/probe_llm_speed.py`):

| Round | First answer token | Total | Prompt processing | Generation | Tokens |
|---|---|---|---|---|---|
| 1 | 1.35 s | 2.58 s | 862 ms | 57.8 tok/s | 72 |
| 2 | 0.89 s | 2.55 s | 685 ms | 60.4 tok/s | 101 |
| 3 | 1.05 s | 2.22 s | 699 ms | 60.0 tok/s | 71 |

- `chat_template_kwargs: {enable_thinking: false}` works: no reasoning output.
- The first token takes **0.9–1.35 s**, and **0.7–0.9 s of that is prompt processing**, even for a short prompt. Reusing a fixed system prompt (llama.cpp prompt cache, `cache_prompt`) should cut this. Measure it again with the real system prompt.
- **About 60 tok/s** is far faster than speech, so the TTS is the bottleneck, not the LLM.
- **Dutch quality is good,** and technical terms stay English (React, Vue, Proxmox, pull request, snapshots, codebase).
- **The model ignored the `<en>…</en>` tagging instruction completely.** The planned glossary-based splitter is therefore **required**, not a fallback. Alternatively, force tags via llama.cpp grammar/JSON-schema output.
- Answers ran a bit long for speech (3–4 sentences). Tighten the system prompt and `max_tokens`.

## Not done yet

- Speaker-to-mic acoustic delay: use an external sound source (e.g. a phone clap) instead of the robot's own speaker.
