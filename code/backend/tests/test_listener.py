"""Unit tests for the hands-free TurnDetector state machine."""

from __future__ import annotations

import numpy as np

from reachy_assistant.voice.listener import (
    SAMPLE_RATE,
    ListenEvent,
    ListenParams,
    SpeechStarted,
    TurnDetector,
    TurnEnded,
)


class FakeVAD:
    """Energy-threshold VAD for deterministic testing."""

    frame_samples: int = 512

    def __init__(self, frame_samples: int = 512) -> None:
        self.frame_samples = frame_samples
        self.calls: list[np.ndarray] = []
        self.resets = 0

    def probability(self, frame: np.ndarray) -> float:
        assert frame.dtype == np.float32
        assert frame.shape == (self.frame_samples,)
        self.calls.append(frame.copy())
        return 1.0 if float(np.mean(np.abs(frame))) > 0.05 else 0.0

    def reset(self) -> None:
        self.resets += 1


class ScriptedVAD:
    """VAD returning scripted probabilities per frame (for hysteresis tests)."""

    frame_samples: int = 512

    def __init__(self, probs: list[float], frame_samples: int = 512) -> None:
        self.frame_samples = frame_samples
        self._probs = list(probs)
        self._idx = 0
        self.resets = 0

    def probability(self, frame: np.ndarray) -> float:
        assert frame.shape == (self.frame_samples,)
        val = self._probs[self._idx] if self._idx < len(self._probs) else 0.0
        self._idx += 1
        return val

    def reset(self) -> None:
        self.resets += 1


class FakeTurn:
    """Turn model returning scripted probabilities and recording input lengths."""

    def __init__(self, values: list[float] | None = None, default: float = 0.9) -> None:
        self._values = list(values) if values is not None else []
        self._default = default
        self.input_lengths: list[int] = []
        self.inputs: list[np.ndarray] = []

    def completion_probability(self, pcm: np.ndarray) -> float:
        assert pcm.dtype == np.float32
        assert pcm.ndim == 1
        self.input_lengths.append(int(pcm.size))
        self.inputs.append(pcm.copy())
        if self._values:
            return self._values.pop(0)
        return self._default


class FakeDenoiser:
    """Streaming denoiser fake that scales samples by 0.5."""

    def __init__(self, gain: float = 0.5) -> None:
        self._gain = np.float32(gain)
        self.calls = 0
        self.resets = 0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        assert chunk.dtype == np.float32
        assert chunk.ndim == 1
        self.calls += 1
        return (chunk * self._gain).astype(np.float32)

    def reset(self) -> None:
        self.resets += 1


def _silence_ms(ms: int) -> np.ndarray:
    return np.zeros(int(round(ms * SAMPLE_RATE / 1000)), dtype=np.float32)


def _tone_ms(ms: int, amplitude: float = 0.5, freq_hz: float = 440.0) -> np.ndarray:
    n = int(round(ms * SAMPLE_RATE / 1000))
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _feed_in_chunks(detector: TurnDetector, audio: np.ndarray, chunk_sizes: list[int]) -> list[ListenEvent]:
    events: list[ListenEvent] = []
    pos = 0
    idx = 0
    while pos < audio.size:
        size = chunk_sizes[idx % len(chunk_sizes)]
        events.extend(detector.feed(audio[pos : pos + size]))
        pos += size
        idx += 1
    return events


def test_no_event_on_silence() -> None:
    vad = FakeVAD()
    turn = FakeTurn()
    detector = TurnDetector(vad=vad, turn=turn)

    events = detector.feed(_silence_ms(2000))

    assert events == []
    assert not detector.in_speech
    assert len(vad.calls) == (2000 * SAMPLE_RATE // 1000) // vad.frame_samples
    assert turn.input_lengths == []


def test_short_blip_below_min_speech_ignored() -> None:
    vad = FakeVAD()
    turn = FakeTurn()
    params = ListenParams(min_speech_ms=200)
    detector = TurnDetector(vad=vad, turn=turn, params=params)

    # 128 ms (4 frames) < min_speech_ms (200 ms -> 7 frames)
    audio = np.concatenate([_silence_ms(320), _tone_ms(128), _silence_ms(500)])
    events = detector.feed(audio)

    assert events == []
    assert not detector.in_speech
    assert turn.input_lengths == []


def test_speech_started_then_smart_turn_with_pre_roll() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.85])
    params = ListenParams(pre_roll_ms=300, min_speech_ms=200, silence_ms=250, turn_threshold=0.5)
    detector = TurnDetector(vad=vad, turn=turn, params=params)

    speech_ms = 640  # 20 frames (exact multiple of 32 ms)
    audio = np.concatenate([_silence_ms(640), _tone_ms(speech_ms), _silence_ms(512)])

    events = detector.feed(audio)

    assert len(events) == 2
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    ended = events[1]
    assert ended.reason == "smart_turn"
    assert ended.probability == 0.85
    assert not detector.in_speech
    assert np.array_equal(ended.pcm, ended.raw)
    assert len(turn.input_lengths) == 1
    assert turn.input_lengths[0] == ended.pcm.size

    expected_samples = int((params.pre_roll_ms + speech_ms + params.silence_ms) * SAMPLE_RATE / 1000)
    assert abs(ended.pcm.size - expected_samples) <= vad.frame_samples
    # Pre-roll is 10 silent frames (320 ms) before the tone begins.
    pre_roll_samples = 10 * vad.frame_samples
    assert float(np.max(np.abs(ended.pcm[:pre_roll_samples]))) == 0.0
    assert float(np.mean(np.abs(ended.pcm[pre_roll_samples : pre_roll_samples + vad.frame_samples]))) > 0.05


def test_incomplete_turn_waits_for_max_silence() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.1])
    params = ListenParams(silence_ms=250, max_silence_ms=2000, turn_threshold=0.5)
    detector = TurnDetector(vad=vad, turn=turn, params=params)

    # Start speech, then stay silent past silence_ms (250 ms) but below max_silence_ms (2000 ms).
    events_start = detector.feed(np.concatenate([_silence_ms(320), _tone_ms(320)]))
    assert len(events_start) == 1
    assert isinstance(events_start[0], SpeechStarted)
    assert detector.in_speech

    events_mid = detector.feed(_silence_ms(1000))
    assert events_mid == []
    assert detector.in_speech
    assert len(turn.input_lengths) == 1  # asked once for this pause

    # Remaining silence crosses max_silence_ms (2000 ms -> 63 frames = 2016 ms).
    events_end = detector.feed(_silence_ms(1200))
    assert len(events_end) == 1
    assert isinstance(events_end[0], TurnEnded)
    ended = events_end[0]
    assert ended.reason == "silence"
    assert ended.probability == 0.1
    assert not detector.in_speech
    assert len(turn.input_lengths) == 1  # never asked a second time during the same pause


def test_speech_resumes_after_incomplete_pause_and_second_pause_asks_again() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.2, 0.75])
    params = ListenParams(silence_ms=250, max_silence_ms=2000, turn_threshold=0.5)
    detector = TurnDetector(vad=vad, turn=turn, params=params)

    audio = np.concatenate(
        [
            _silence_ms(320),
            _tone_ms(320),  # first utterance
            _silence_ms(512),  # pause 1 (> 250 ms, < 2000 ms) -> turn model returns 0.2
            _tone_ms(320),  # speech resumes
            _silence_ms(512),  # pause 2 (> 250 ms) -> turn model returns 0.75
        ]
    )
    events = detector.feed(audio)

    assert len(events) == 2
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    assert events[1].reason == "smart_turn"
    assert events[1].probability == 0.75
    assert len(turn.input_lengths) == 2
    assert turn.input_lengths[1] > turn.input_lengths[0]
    assert turn.input_lengths[1] == events[1].pcm.size


def test_max_length_ends_continuous_speech() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.9])
    params = ListenParams(pre_roll_ms=300, min_speech_ms=200, max_turn_s=1.0)
    detector = TurnDetector(vad=vad, turn=turn, params=params)

    # 320 ms pre-roll (10 frames) + 1280 ms speech (40 frames) exceeds max_turn_s=1.0 (32 frames).
    audio = np.concatenate([_silence_ms(320), _tone_ms(1280)])
    events = detector.feed(audio)

    assert len(events) >= 2
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    ended = events[1]
    assert ended.reason == "max_length"
    assert ended.probability is None
    assert turn.input_lengths == []
    # max_turn_s=1.0 -> ceil(16000 / 512) = 32 frames
    assert ended.pcm.size == 32 * vad.frame_samples


def test_odd_chunk_sizes_match_one_big_chunk() -> None:
    audio = np.concatenate(
        [
            _silence_ms(400),
            _tone_ms(450),
            _silence_ms(400),  # pause 1 (incomplete)
            _tone_ms(350),
            _silence_ms(600),  # pause 2 (complete)
        ]
    )

    for use_denoiser in (False, True):
        big_detector = TurnDetector(
            vad=FakeVAD(),
            turn=FakeTurn(values=[0.15, 0.88]),
            denoiser=FakeDenoiser() if use_denoiser else None,
        )
        chunked_detector = TurnDetector(
            vad=FakeVAD(),
            turn=FakeTurn(values=[0.15, 0.88]),
            denoiser=FakeDenoiser() if use_denoiser else None,
        )

        big_events = big_detector.feed(audio)
        chunked_events = _feed_in_chunks(chunked_detector, audio, [37, 1000, 160, 13, 511, 513])

        assert len(big_events) == 2
        assert len(chunked_events) == len(big_events)
        assert isinstance(big_events[0], SpeechStarted)
        assert isinstance(chunked_events[0], SpeechStarted)
        assert isinstance(big_events[1], TurnEnded)
        assert isinstance(chunked_events[1], TurnEnded)
        assert chunked_events[1].reason == big_events[1].reason == "smart_turn"
        assert chunked_events[1].probability == big_events[1].probability == 0.88
        assert np.array_equal(chunked_events[1].pcm, big_events[1].pcm)
        assert np.array_equal(chunked_events[1].raw, big_events[1].raw)


def test_denoiser_applied_and_vad_sees_denoised_frames() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.9])
    denoiser = FakeDenoiser(gain=0.5)
    detector = TurnDetector(vad=vad, turn=turn, denoiser=denoiser)

    audio = np.concatenate([_silence_ms(320), _tone_ms(480, amplitude=0.5), _silence_ms(480)])
    events = detector.feed(audio)

    assert len(events) == 2
    assert isinstance(events[1], TurnEnded)
    ended = events[1]
    assert np.array_equal(ended.pcm, ended.raw * np.float32(0.5))
    assert np.array_equal(turn.inputs[0], ended.pcm)
    # Every frame seen by VAD matches the denoised stream, not raw.
    expected_denoised = (audio * np.float32(0.5)).astype(np.float32)
    for idx, frame in enumerate(vad.calls):
        start = idx * vad.frame_samples
        assert np.array_equal(frame, expected_denoised[start : start + vad.frame_samples])

    # Direct behavioral proof: amplitude=0.12 has mean(abs) ~ 0.076 > 0.05 raw,
    # but ~ 0.038 < 0.05 after FakeDenoiser(0.5).
    quiet_audio = np.concatenate([_silence_ms(320), _tone_ms(480, amplitude=0.12), _silence_ms(480)])
    raw_detector = TurnDetector(vad=FakeVAD(), turn=FakeTurn(values=[0.9]))
    denoised_detector = TurnDetector(
        vad=FakeVAD(),
        turn=FakeTurn(values=[0.9]),
        denoiser=FakeDenoiser(gain=0.5),
    )
    assert len(raw_detector.feed(quiet_audio)) == 2
    assert denoised_detector.feed(quiet_audio) == []


def test_reset_clears_state_and_resets_models() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.9])
    denoiser = FakeDenoiser()
    detector = TurnDetector(vad=vad, turn=turn, denoiser=denoiser)

    # Start speech and leave an odd remainder in the buffer.
    events = detector.feed(np.concatenate([_silence_ms(320), _tone_ms(400), np.ones(123, dtype=np.float32)]))
    assert len(events) == 1
    assert isinstance(events[0], SpeechStarted)
    assert detector.in_speech
    assert vad.resets == 0
    assert denoiser.resets == 0

    detector.reset()

    assert not detector.in_speech
    assert vad.resets == 1
    assert denoiser.resets == 1

    # Feeding silence after reset must not end the abandoned turn.
    assert detector.feed(_silence_ms(2500)) == []
    assert turn.input_lengths == []

    # A clean new turn starts and ends normally with no leaked frames from before reset.
    new_events = detector.feed(np.concatenate([_tone_ms(320), _silence_ms(512)]))
    assert len(new_events) == 2
    assert isinstance(new_events[0], SpeechStarted)
    assert isinstance(new_events[1], TurnEnded)
    assert new_events[1].reason == "smart_turn"


def test_two_turns_back_to_back() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.8, 0.95])
    denoiser = FakeDenoiser()
    detector = TurnDetector(vad=vad, turn=turn, denoiser=denoiser)

    turn1 = np.concatenate([_silence_ms(320), _tone_ms(384, amplitude=0.4), _silence_ms(384)])
    turn2 = np.concatenate([_silence_ms(320), _tone_ms(512, amplitude=0.8), _silence_ms(384)])
    combined = np.concatenate([turn1, turn2])

    events = detector.feed(combined)

    assert len(events) == 4
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    assert isinstance(events[2], SpeechStarted)
    assert isinstance(events[3], TurnEnded)
    assert events[1].reason == "smart_turn"
    assert events[1].probability == 0.8
    assert events[3].reason == "smart_turn"
    assert events[3].probability == 0.95
    assert not detector.in_speech
    # TurnEnded must NOT reset VAD or denoiser state; only reset() does.
    assert vad.resets == 0
    assert denoiser.resets == 0
    # Second turn has higher peak amplitude (0.8 * 0.5 = 0.4) than first turn (0.4 * 0.5 = 0.2).
    assert float(np.max(np.abs(events[1].pcm))) < 0.25
    assert float(np.max(np.abs(events[3].pcm))) > 0.35


def test_vad_hysteresis_between_thresholds() -> None:
    # 7 frames min_speech_ms (200 ms), 8 frames silence_ms (250 ms)
    probs = (
        [0.4, 0.4]  # in IDLE, deadband stays silence
        + [0.6, 0.4, 0.4, 0.6, 0.4, 0.4, 0.4]  # 7 frames speech (deadband keeps speech) -> SpeechStarted
        + [0.4, 0.4]  # in SPEAKING, deadband keeps speech
        + [0.2]
        + [0.4] * 7  # 8 frames silence (deadband keeps silence) -> TurnEnded
    )
    vad = ScriptedVAD(probs=probs)
    turn = FakeTurn(values=[0.9])
    detector = TurnDetector(vad=vad, turn=turn)

    audio = np.zeros(len(probs) * vad.frame_samples, dtype=np.float32)
    events = detector.feed(audio)

    assert len(events) == 2
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    assert events[1].reason == "smart_turn"
    assert events[1].probability == 0.9


def test_empty_and_multidim_float64_chunks() -> None:
    vad = FakeVAD()
    turn = FakeTurn(values=[0.9])
    detector = TurnDetector(vad=vad, turn=turn)

    assert detector.feed(np.empty(0, dtype=np.float32)) == []

    audio = np.concatenate([_silence_ms(320), _tone_ms(384), _silence_ms(384)]).astype(np.float64)
    events = detector.feed(audio.reshape(-1, 1))

    assert len(events) == 2
    assert isinstance(events[0], SpeechStarted)
    assert isinstance(events[1], TurnEnded)
    assert events[1].pcm.dtype == np.float32
    assert events[1].raw.dtype == np.float32
