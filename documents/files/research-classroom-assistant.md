# Reachy Mini classroom assistant: feasibility research

Date: 2026-12-14. Desk research plus read-only inspection of the robot. Nothing has been benchmarked or tested on the hardware yet; figures marked *(est.)* are estimates.

## Goal

A Reachy Mini Wireless that helps during class:

- recognises the teacher and keeps facing them;
- speaks Dutch, keeping technical terms (React, Vue, Proxmox…) in English;
- has a configurable personality;
- is controlled from a web GUI;
- runs its AI on the laptop (Ollama + qwen3.5:9b), with the option to offload to a server;
- is built on the `reachy_mini` SDK without being locked into it.

## Hardware and what's already there

| Item | Finding |
|---|---|
| Robot | Reachy Mini Wireless, daemon v1.14.0, Raspberry Pi CM4, hotspot `reachy-mini-ap`, robot at `10.42.0.1:8000` |
| Camera | 1280×720@60, 1920×1080@30, up to 3840×2592@10; calibration (K, D) exposed via `/api/camera/specs` |
| Audio | XMOS mic array with hardware echo cancellation and direction of arrival (`/api/state/doa`); speaker |
| Laptop | RTX 4080 Laptop 12 GB, i9-13980HX (32 threads), 30 GB RAM |
| LLM | Ollama in Docker (`localhost:11434`), `qwen3.5:9b` (6.6 GB download) |
| Installed on robot | `reachy_mini_conversation_app` (Pollen), web UI on port 7860 |

## 1. Robot platform and SDK

- **Split the work:** the robot's daemon handles motors, kinematics, camera, mics and speaker. The laptop runs everything else (AI, GUI, coordination). The SDK supports this setup directly.
- **Control connection:** the SDK sends commands over a WebSocket (`/ws/sdk`) on port 8000. REST is also available.
  - `goto_target()`: smooth, blocking move to a position.
  - `set_target()`: immediate target, meant for streaming.
  - `look_at_image(u, v, perform_movement=False)`: converts a pixel position into a head pose.
- **Motor loop:** runs at 50 Hz. Stream targets at 30–50 Hz.
- **Media:** WebRTC via GStreamer on port **8443**. Video is H.264, audio is Opus at 16 kHz.
  - `media.get_frame()`, `get_audio_sample()` and `push_audio_sample()` stream camera and audio.
  - `play_sound()` uploads a file and plays it on the robot.
  - The robot side has a fixed **300 ms jitter buffer** on incoming audio, so playback always starts with some delay.
- **Sound direction (DOA):** `media.get_DoA()` does **not** work remotely. Use REST `/api/state/doa` instead: 0 = left, π/2 = front, π = right, updated about 10 Hz.
- **Built-in face tracking:** YuNet on the robot's CPU. It locks onto the largest face and can't recognise who someone is, so it's not enough on its own. Call `stop_head_tracking()` before our own controller takes over (v1.14 has a bug where tracking keeps control of the head).
- **Head limits:**
  - head pitch and roll: ±40°
  - body yaw: ±160°
  - head yaw relative to the body: at most 65°
- **Motor modes:** gravity compensation isn't available on the stock Wireless.
- **v1.14 changes:** overlapping moves now raise `MoveBusyError`, so a single component has to own motion.
- **Known upstream issues** (reported by others, not reproduced here): off-centre tracking errors with the 720p calibration, and a large body turn when crossing ±180°.
- **Apps:** a `ReachyMiniApp` runs on the Pi when started from the dashboard, but the same code can run on the laptop. Plan: start as a laptop client and add a small on-robot app later if wanted.
- **Projects to reuse or learn from:**
  - `reachy_mini_conversation_app`: personality profiles, tools, speech-reactive motion, web UI.
  - `reachy-mini-desktop-app`: React dashboard.
  - Pollen's emotions and dances datasets: ready-made gestures.

## 2. Speech: Dutch with English technical terms

**Recommended baseline (cascade, all local):**

| Stage | Choice | Notes |
|---|---|---|
| Voice activity / end of turn | Silero VAD + Smart Turn (CPU) | Smart Turn supports Dutch |
| Speech-to-text | faster-whisper `large-v3-turbo`, int8_float16 (GPU, about 1.5–3 GB *(est.)*) | `language="nl"`, `initial_prompt` / `hotwords` with the course vocabulary |
| LLM | Ollama, streamed, `think:false` | |
| Pronunciation | Our own dictionary between the LLM and TTS | English terms keep their spelling on screen and get English phonemes for speech |
| Text-to-speech | Piper (CPU, 0 GB VRAM), `nl_NL` or `nl_BE` voice | Phoneme overrides for English terms |
| Glue | Pipecat (has an Ollama service, interruption handling) | Alternatives: LiveKit Agents, RealtimeSTT/TTS |

- **Speech-to-text challenger:** Parakeet TDT 0.6B v3 (Dutch WER 7.5% on FLEURS). On the server: Voxtral Realtime, Qwen3-ASR.
- **More natural voice (better on the server):**
  - Chatterbox Multilingual (MIT, but no longer maintained)
  - Parler-TTS Multilingual (Apache-2.0)
  - Audio8-TTS (Apache-2.0, new)
  - XTTS-v2, Voxtral TTS, Fish S1-mini: **non-commercial licences**
- **No Dutch support:** Qwen3-TTS, Kokoro, Kyutai, Sesame. Qwen3-Omni doesn't produce Dutch speech.
- **Speech-to-speech models:** none is viable for Dutch, so we use the cascade.
- **Latency budget *(est.)*:** about 1–1.5 s from end of speech to start of reply when everything is warm. Add the robot's 300 ms audio buffer on top.
- **Licences:** "educational use" doesn't exempt you from non-commercial licence terms. Check each model and voice.

## 3. LLM, personality and classroom features

- **Model:**
  - Start with `qwen3.5:9b`, non-thinking mode, 4K context.
  - Challengers: Ministral 3 8B (lists Dutch explicitly), Gemma 4 E4B, EuroLLM-9B, GEITje-7B-ultra (CC-BY-NC).
  - Fallback on the laptop: `qwen3.5:4b`.
  - Server: Qwen3.5 27B (24 GB GPU) or 35B-A3B (32–48 GB).
  - Start with Ollama; move to vLLM when concurrency matters.
- **VRAM is tight:** qwen 9b plus speech plus vision on 12 GB leaves little headroom. Offloading the LLM to the server is the comfortable setup.
- **Dutch prompt rules:**
  - answer in Dutch; never translate product names or terms from the glossary;
  - short sentences, no markdown, URLs or code in spoken text (code goes to the screen);
  - one small glossary per lesson.
  - Optionally use JSON output with language-tagged segments and a `gesture` field.
- **Personality profile:**
  - name, role, teaching style, response length;
  - warmth, humour and movement-intensity sliders, compiled into concrete instructions;
  - example dialogues, voice, allowed tools and gestures;
  - a format compatible with the conversation app's `profile.md`.
- **Body language:** the LLM can only request named actions (`nod`, `celebrate`, `look_at`, `start_timer`). A deterministic motion controller enforces limits.
- **Classroom features, in order:**
  1. Teacher push-to-talk, mute, cancel, manual control.
  2. Explanations, including "explain it differently".
  3. Timers and quizzes, with answers held in app state rather than by the LLM.
  4. Answers based on course material with sources shown on screen.
  5. A wake phrase, only after acoustic tests.
- **Noise:** classroom noise is the biggest practical risk. openWakeWord only supports English, so a Dutch wake phrase needs custom training and hasn't been proven.

## 4. Teacher face recognition and following

- **Pipeline:**
  - YOLO11n person detector (GPU, about 15–25 Hz).
  - BoT-SORT tracker with camera-motion compensation.
  - YuNet face detection on full-resolution head crops (CPU).
  - SFace recognition of the teacher (CPU, Apache-2.0) at 1–3 Hz to confirm identity.
  - Est. 20–30 fps output, 0.5–1.5 GB VRAM.
- **Follow the person, not only the face:** while the teacher faces the whiteboard, the tracker keeps following that person. DOA serves as a weak hint for finding them again.
- **States:** SEARCH → LOCKED → COAST (0.3–0.7 s prediction) → REACQUIRE. Never switch to a larger face just because it's larger.
- **Distance limit:** the teacher's face is about 86 px wide at 1 m but only about 14–21 px at 6 m *(calculated)*. Recognition needs about 60–80 px or more *(est.)*, so at distance we rely on tracking the person already locked onto.
- **Licences:** InsightFace (`buffalo_l`, `antelopev2`) and AdaFace pretrained weights are **non-commercial research only**. YuNet (MIT) and SFace (Apache) are safe.
- **Control:**
  - pixel → camera ray via K⁻¹ → yaw/pitch error;
  - exponential smoothing (τ 0.1–0.25 s) with a 1–2° deadband;
  - velocity and acceleration limits;
  - the head does small corrections and the body turns slowly with hysteresis;
  - latency compensation of 100–200 ms.

### Legal (GDPR / EU AI Act): this decides the design

- Face embeddings used for identification are **special-category data** (GDPR Art. 9).
  - The teacher's consent covers only the teacher, and consent from an employee may not count as freely given.
  - Comparing every student's face with the teacher's template still processes **students' biometric data** (mostly minors), even if nothing is stored.
- The Dutch privacy regulator (AP) requires a **DPIA** (data protection impact assessment) before using biometric identification.
- The **AI Act bans emotion recognition in education**. Remote biometric identification is listed in Annex III. High-risk obligations now apply from 2 December 2027 (after the AI Omnibus).
- **Designs that are easier to justify:**
  - the teacher selects themselves in the GUI, steps into an enrollment zone, or wears a badge or marker;
  - the robot then follows that person track with no face identification of anyone.
- **Optional mode:** face recognition of the teacher, only with the school's data protection officer, a DPIA, local processing, no logging, and only the teacher's template stored.
- **Never:** emotion or engagement scoring, attendance, persistent tracking of students.

## 5. Proposed architecture

```text
Teacher browser (React)
  ↕ REST + WebSocket (state, transcript), WebRTC (video with face boxes)
FastAPI orchestrator (laptop)
  ├─ personality / glossary / quiz / timer / course-material lookup
  ├─ voice worker: VAD → STT → LLM adapter → pronunciation → TTS
  ├─ vision worker: person + face detection, teacher lock state machine
  └─ robot controller: the only owner of motion, reachy_mini SDK
          ↕ WebSocket :8000, WebRTC :8443
     Reachy Mini daemon (Pi)

LLM / STT / TTS adapters: each points to a local or server endpoint
```

- Heavy and GPU work runs in separate processes. Each event carries session, turn and cancellation IDs, so barge-in can cancel the LLM, speech and gestures together.
- Every provider is configured as `{endpoint, model, timeouts, capabilities}`, so swapping local for server is a settings change.

## 6. Open questions and next steps

1. Which school, country and use context? This decides licences (non-commercial models) and the privacy design.
2. Server GPU specs, to decide where the LLM and higher-quality TTS run.
3. Teacher-follow mode: badge or GUI selection first, face recognition as an opt-in later?
4. Spike: connect the SDK from the laptop, get video, audio and DOA, and measure latency over the hotspot.
5. Record 100–200 Dutch/Flemish classroom utterances with tech terms; A/B test speech-to-text models and Dutch listeners rate the TTS.

## Sources (main)

- SDK v1.14.0: https://github.com/pollen-robotics/reachy_mini/tree/v1.14.0 (docs/source/SDK/core-concept.md, src/reachy_mini/media/*, vision/face_tracking.py)
- Conversation app: https://github.com/pollen-robotics/reachy_mini_conversation_app
- Desktop app: https://github.com/pollen-robotics/reachy-mini-desktop-app
- faster-whisper: https://github.com/SYSTRAN/faster-whisper · Parakeet v3: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- Piper: https://github.com/OHF-Voice/piper1-gpl · Chatterbox: https://github.com/resemble-ai/chatterbox · Parler multilingual: https://huggingface.co/parler-tts/parler-tts-mini-multilingual-v1.1
- Pipecat: https://github.com/pipecat-ai/pipecat · Smart Turn: https://github.com/pipecat-ai/smart-turn · Silero VAD: https://github.com/snakers4/silero-vad
- Qwen3.5: https://huggingface.co/Qwen/Qwen3.5-9B · Ministral 3: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512 · Ollama structured outputs / thinking / tools: https://docs.ollama.com
- YuNet / SFace: https://github.com/opencv/opencv_zoo · InsightFace licensing: https://www.insightface.ai/solutions/face-recognition-licensing · Ultralytics tracking: https://docs.ultralytics.com/modes/track
- GDPR: https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng · EDPB video guidelines 3/2019 · AP biometrics: https://autoriteitpersoonsgegevens.nl/themas/identificatie/biometrie/regels-voor-gebruik-biometrie · AI Act: https://eur-lex.europa.eu/eli/reg/2024/1689 · AI Act timeline: https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai
