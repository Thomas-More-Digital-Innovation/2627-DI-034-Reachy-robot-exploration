# Plan: Reachy Mini classroom assistant

Research project, Flanders (Kempen). Builds on [research-classroom-assistant.md](research-classroom-assistant.md).

## Decisions taken

- **Everything runs locally.** Faces are not stored. Teachers enroll their face in the web GUI. Only the enrolled teacher's embedding is kept, in memory or in the local config, and it can be deleted from the GUI. Student faces are compared in the frame and discarded immediately.
- **Speech is generated in two languages and blended.** The LLM generates Dutch text with English terms. The text is split into `nl` and `en` segments, each segment is synthesized by a different TTS model, and the audio is blended into one utterance.
- **Voice language:** Flemish (`nl_BE`).
- **Compute:**

| Machine | Role |
|---|---|
| Laptop (RTX 4080 12 GB) | Orchestrator, web GUI, robot controller, vision, VAD, fallback LLM (`qwen3.5:4b/9b`) |
| 3090 Ti server (24 GB, Ampere) | Speech: STT (Whisper large-v3) + both TTS models + voice conversion |
| V100 cluster (Volta) | Main LLM (Qwen3.5 27B / 35B-A3B class) via Ollama or llama.cpp server |

> V100 notes: Volta has no bf16 and no FlashAttention 2. Run models in fp16 or GGUF quantizations. Recent vLLM versions may no longer support Volta, so check this before choosing vLLM; llama.cpp and Ollama work.

## Architecture

```text
Browser (React + TS)
  ↕ REST + WebSocket (state, transcript, events)   ↕ WebRTC/MJPEG (annotated video)
Orchestrator  (FastAPI, laptop)
  ├─ session/turn manager (state machine, cancellation IDs)
  ├─ personality + glossary + prompt builder
  ├─ voice:  VAD/turn ─► STT client ─► LLM client ─► Splitter ─► TTS router ─► Blender ─► robot speaker
  ├─ vision worker (separate process): person detect + track + face ID ─► teacher target
  └─ robot controller (separate process, ONLY motion owner): follow loop 50 Hz + gestures
          ↕ reachy_mini SDK (ws :8000, WebRTC :8443) + REST for DOA
     Reachy Mini daemon (10.42.0.1)

Speech server (3090 Ti):  /stt   /tts/nl   /tts/en   /vc      (FastAPI, Docker)
LLM server (V100):        OpenAI-compatible /v1/chat/completions (Ollama / llama.cpp)
```

Every external model sits behind an adapter configured in `config/endpoints.yaml` as `{url, model, timeout, capabilities}`. Switching between laptop, 3090 Ti and V100 is a config change.

## The bilingual speech pipeline

### 1. Generation (LLM)

The system prompt asks for:

- spoken Flemish Dutch, short sentences, no markdown;
- every English term wrapped in `<en>…</en>`.

Example: `Een <en>React component</en> is een herbruikbaar stukje interface.`

Text is streamed and cut into sentences, so speech can start after the first sentence.

### 2. Splitter (deterministic, tested)

1. Parse the `<en>` tags into segments.
2. **Glossary pass** (`config/glossary.yaml`, longest match first) catches English terms the LLM forgot to tag and removes tags around words that are not English.
3. **Fallback language-ID** on remaining unknown tokens (e.g. `lingua`), but only for capitalized or technical-looking tokens. This avoids false positives on Dutch words.
4. **Hybrid words** (`deployen`, `gecommit`, `gepusht`): a glossary entry defines how each is spoken. It is either one `en` stem plus a Dutch suffix, or a Dutch segment with a phoneme override.
5. **Merge rules:**
   - adjacent segments of the same language are joined;
   - punctuation stays with the preceding segment;
   - an `en` segment carries the Dutch words around it as context, which TTS models that accept a context or prefix prompt can use.

Output: `[{lang, text, pause_after_ms}]` per sentence.

### 3. Synthesis (two models, same voice)

- The `nl` and `en` segments of one sentence are synthesized **in parallel** on the 3090 Ti.
- **Same speaker in both languages:** both models are conditioned on the same reference recording, from a consenting Flemish speaker who records about 30 s of Dutch and about 30 s of English.
- An optional voice-conversion pass (Seed-VC / OpenVoice tone-colour converter) makes the timbre uniform over the stitched result.
- **Candidates for a bake-off** (research project, so non-commercial licences are acceptable; verify each one):

| Role | Candidates |
|---|---|
| NL model | XTTS-v2 (`nl`), Chatterbox Multilingual (`nl`), Piper `nl_BE` (fast baseline), Fish S1-mini |
| EN model | Chatterbox (`en`, cloning), XTTS-v2 (`en`), Kokoro (very fast, fixed voices, then voice conversion), F5-TTS (EN) |
| Control | One multilingual model switching language per segment, as an A/B reference for "is splitting better?" |

### 4. Blender

1. Resample all segments to 24 kHz mono float32.
2. Trim leading and trailing silence (energy/VAD-based), keeping about 20 ms.
3. Normalize loudness per segment to the sentence target (pyloudnorm, about −20 LUFS).
4. Prosody match: estimate the median pitch of the `nl` segments (e.g. `pyworld`/`librosa.pyin`) and pitch-shift `en` segments towards it (≤ ±2 semitones). Optionally time-stretch to match the speaking rate.
5. Join with equal-power crossfades of 10–30 ms. Insert a pause only where `pause_after_ms` is set (punctuation), never inside a phrase.
6. Optionally run voice conversion over the whole utterance.
7. Resample to the robot's output rate and stream to `media.push_audio_sample()`. Mouth/antenna "speech wobble" is driven from the audio envelope.

### 5. Evaluation

A fixed test set of about 150 sentences full of IT terms.

| What | How |
|---|---|
| Naturalness | Flemish listeners score MOS |
| Split vs single model | A/B comparison |
| English-term pronunciation | Correct or incorrect per term |
| Speed | Synthesis real-time factor, time to first audio |

## Other components (short)

- **STT:**
  - Whisper large-v3 (or turbo) on the 3090 Ti, `language="nl"`.
  - `initial_prompt` and `hotwords` are built from the current lesson's glossary.
  - Fallback: turbo on the laptop.
  - Later A/B test: Parakeet v3.
- **Turn-taking:**
  - Silero VAD + Smart Turn on the laptop.
  - Push-to-talk first (GUI button, or keyboard or presenter clicker).
  - Barge-in cancels the LLM, TTS and gestures via a turn ID.
- **LLM:**
  - Qwen3.5 on the V100 cluster, non-thinking.
  - Laptop `qwen3.5:9b` as fallback.
  - Ministral 3 8B and Gemma 4 as A/B challengers.
- **Vision / follow the teacher:**
  - YOLO11n person detection and BoT-SORT run on the laptop GPU.
  - Faces: YuNet (or SCRFD) detects, ArcFace `buffalo_l` (fine for research) or SFace confirms identity at 1–3 Hz.
  - State machine: SEARCH → LOCKED → COAST → REACQUIRE.
  - Turning the teacher's position into movement:
    - convert the image position to yaw and pitch angles using the camera calibration;
    - smooth it (EMA) with a deadband;
    - rate-limit head moves;
    - turn the body slowly with hysteresis.
  - DOA from `/api/state/doa` is used as a search hint.
- **Enrollment in GUI:**
  - The teacher clicks "Scan my face" and turns their head (front, ±30°, ±60°) while the robot captures 10–20 good frames.
  - A per-teacher template is shown with a quality score; teachers can delete it.
  - "Follow me" / "Stop following" buttons.
- **Personality:**
  - `config/personalities/*.toml`: name, role, teaching style, sliders (warmth, humour, verbosity, movement), example dialogues, voice reference, gesture set.
  - The GUI editor previews a test answer.
- **Gestures:**
  - Named, bounded actions (`nod`, `tilt_curious`, `celebrate`, `think`, `look_at_teacher`) plus Pollen's emotion dataset.
  - The LLM requests them via a `gesture` tool or tag; the robot controller arbitrates.
- **Web GUI pages:**
  - Live (video with boxes, state, push-to-talk, transcript)
  - Teachers (enrollment)
  - Personality
  - Glossary
  - Endpoints / health
  - Manual control

## Repository layout

```text
code/
  backend/                 # uv project, Python 3.12
    reachy_assistant/
      api/                 # FastAPI routes + websocket
      orchestrator/        # session, turn state machine, events
      robot/               # controller process, follow loop, gestures
      vision/              # detector, tracker, face_id, enrollment
      voice/
        stt.py llm.py tts_router.py
        splitter.py        # text -> [Segment]
        blender.py         # [AudioSegment] -> audio
        pronunciation.py   # glossary handling
      personality/
      config.py
    tests/
  frontend/                # Vite + React + TS
  services/speech-server/  # Docker image for the 3090 Ti: /stt /tts/{lang} /vc
config/
  endpoints.yaml  glossary.yaml  personalities/
```

Shared interfaces:

```python
@dataclass
class Segment:
    lang: Literal["nl", "en"]
    text: str
    pause_after_ms: int = 0

def split(text: str, glossary: Glossary) -> list[Segment]: ...

@dataclass
class AudioSegment:
    lang: str
    pcm: np.ndarray  # float32 mono
    sr: int

class TTSEngine(Protocol):
    async def synth(self, seg: Segment, voice: VoiceRef) -> AudioSegment: ...

def blend(segs: list[AudioSegment], cfg: BlendConfig) -> AudioSegment: ...

class STTEngine(Protocol):
    async def transcribe(self, pcm, sr, prompt: str) -> Transcript: ...

class LLMClient(Protocol):
    def chat_stream(self, messages, tools=None) -> AsyncIterator[Delta]: ...

# Robot controller (IPC): set_follow_target(yaw, pitch, t), play_gesture(name), say(audio)
```

## Phases

| # | Phase | Deliverable | Done when |
|---|---|---|---|
| 0 | **Spike** (1–2 d) | Laptop connects via SDK; video, mic, speaker and DOA work; latency measured. Access confirmed to the 3090 Ti and V100 (Ollama up, model pulled). | Numbers in a short report |
| 1 | **Skeleton** | Repo layout, config, FastAPI and websocket, React shell with live video and manual head control, robot controller process | Move the head from the browser |
| 2 | **Voice v1** | Push-to-talk → STT → LLM → single Dutch TTS → robot speaker; transcript in the GUI; barge-in | Dutch Q&A round trip < 2.5 s |
| 3 | **Bilingual TTS** | Splitter and blender with unit tests, speech server on the 3090 Ti, TTS bake-off, listening test | Split version beats single-model in A/B; < 1.5 s to first audio |
| 4 | **Teacher following** | Enrollment UI, face ID, tracker, lock state machine, smooth follow controller | Follows the enrolled teacher across the room, survives whiteboard turns, no switches to students |
| 5 | **Personality & body language** | Persona editor, gesture tool, speech wobble, idle behaviour | Two clearly different personas from config only |
| 6 | **Classroom features & evaluation** | Timer, quiz, glossary per lesson, optional course material lookup, classroom pilot | Pilot lesson + evaluation notes |

Phases 3 and 4 depend only on phase 1, so they can run in parallel.

## How the work gets built

Following the subagent workflow:

- One coordinator per area after phase 1:
  - (A) robot + vision
  - (B) voice: STT/LLM/splitter/TTS/blender + speech server
  - (C) web GUI + API
- Each coordinator gets its own worktree, splits its area into small tasks for worker subagents against the interfaces above, and runs the checks: `uv run pytest`, `ruff`, `mypy`, `npm run lint && npm test`.
- I review and merge the results.

## Risks

| Risk | Mitigation |
|---|---|
| Audible seams between `nl` and `en` segments | Same reference voice for both models, pitch/loudness matching, crossfades, optional VC pass. A/B against a single multilingual model so the trade-off is measured. |
| Latency of 2 models + VC + 300 ms robot audio buffer | Sentence pipelining, parallel segment synthesis, keep models warm on the 3090 Ti, skip VC if it costs too much |
| Classroom noise / false triggers | Push-to-talk first, the robot's hardware echo cancellation, VAD tuning |
| Small faces at distance | Track the person, not only the face; reconfirm the face when close enough |
| V100 software support | Ollama/llama.cpp with fp16/GGUF |
| Robot software (daemon) stopped / version drift | Health check in the GUI, pin the SDK to the daemon version (1.14.0) |
