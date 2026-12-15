"""Unit tests for the Speaches HTTP STT/TTS voice clients."""

from __future__ import annotations

import io
import json
import logging
import wave
from email.parser import BytesParser
from email.policy import default as email_default_policy

import httpx
import numpy as np
import pytest
import respx
from scipy.io import wavfile

from reachy_assistant.voice.base import STTEngine, TTSEngine
from reachy_assistant.voice.speaches import SpeachesSTT, SpeachesTTS, ensure_model

BASE_URL = "http://speaches.local:8000"


def _parse_multipart(request: httpx.Request) -> tuple[dict[str, str], dict[str, tuple[str | None, bytes]]]:
    """Parse a multipart/form-data request into (text_fields, file_fields)."""
    content_type = request.headers["content-type"]
    raw_msg = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + request.content
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str | None, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_param("filename", header="content-disposition")
        payload = part.get_payload(decode=True)
        assert isinstance(name, str)
        assert isinstance(payload, bytes)
        if filename is not None:
            files[name] = (str(filename), payload)
        else:
            fields[name] = payload.decode("utf-8")
    return fields, files


def _make_pcm_wav(samples: np.ndarray, sample_rate: int, sampwidth: int = 2, channels: int = 1) -> bytes:
    """Encode an integer numpy array as a standard PCM WAV."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _make_float_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 numpy array as an IEEE float WAV (format tag 3)."""
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, samples.astype(np.float32))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# ensure_model tests
# ---------------------------------------------------------------------------


def test_ensure_model_unescaped_slash_and_200_and_409() -> None:
    model_id = "Systran/faster-whisper-large-v3-turbo"
    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{BASE_URL}/v1/models/{model_id}").mock(
            side_effect=[
                httpx.Response(200, json={"status": "downloaded"}),
                httpx.Response(409, text="already exists"),
            ]
        )
        with httpx.Client() as client:
            ensure_model(client, f"{BASE_URL}/", model_id)
            ensure_model(client, BASE_URL, model_id)

    assert len(route.calls) == 2
    raw_path = route.calls[0].request.url.raw_path.decode("ascii")
    assert raw_path == f"/v1/models/{model_id}"
    assert "%2F" not in raw_path
    assert "%2f" not in raw_path


def test_ensure_model_tolerates_500_and_connect_error(caplog: pytest.LogCaptureFixture) -> None:
    model_id = "speaches-ai/Kokoro-82M-v1.0-ONNX"
    with caplog.at_level(logging.WARNING, logger="reachy_assistant.voice.speaches"):
        with respx.mock(assert_all_called=True) as router:
            router.post(f"{BASE_URL}/v1/models/{model_id}").mock(
                side_effect=[
                    httpx.Response(500, text="internal failure"),
                    httpx.ConnectError("connection refused"),
                ]
            )
            with httpx.Client() as client:
                ensure_model(client, BASE_URL, model_id)
                ensure_model(client, BASE_URL, model_id)

    assert "500" in caplog.text
    assert "connection refused" in caplog.text


# ---------------------------------------------------------------------------
# SpeachesSTT tests
# ---------------------------------------------------------------------------


def test_stt_request_fields_with_and_without_prompt_and_wav_decode() -> None:
    model_id = "Systran/faster-whisper-small"
    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    pcm = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{BASE_URL}/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "  Hallo klas!  "})
        )
        with httpx.Client() as client:
            stt_no_prompt = SpeachesSTT(url=f"{BASE_URL}/", model=model_id, language="nl", client=client)
            # Protocol compatibility check
            engine: STTEngine = stt_no_prompt
            tr1 = engine.transcribe(pcm, sample_rate=16000)

            stt_with_prompt = SpeachesSTT(
                url=BASE_URL,
                model=model_id,
                language="nl",
                prompt="React, Docker, Kubernetes",
                client=client,
            )
            tr2 = stt_with_prompt.transcribe(pcm, sample_rate=16000)

    assert tr1.text == "Hallo klas!"
    assert tr1.language == "nl"
    assert tr1.audio_s == pytest.approx(0.5)
    assert tr1.elapsed_s >= 0.0
    assert tr2.text == "Hallo klas!"

    fields1, files1 = _parse_multipart(route.calls[0].request)
    assert fields1 == {
        "model": model_id,
        "language": "nl",
        "response_format": "json",
        "temperature": "0",
    }
    assert "prompt" not in fields1

    filename, wav_bytes = files1["file"]
    assert filename == "audio.wav"
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000

    fields2, _ = _parse_multipart(route.calls[1].request)
    assert fields2["prompt"] == "React, Docker, Kubernetes"


def test_stt_resamples_from_48khz_and_averages_stereo() -> None:
    # 1.0 s stereo at 48 kHz -> should become 1.0 s mono at 16 kHz (16000 frames)
    n_samples = 48000
    left = np.full(n_samples, 0.4, dtype=np.float32)
    right = np.full(n_samples, 0.2, dtype=np.float32)
    stereo = np.stack([left, right], axis=-1)

    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{BASE_URL}/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "test"})
        )
        with httpx.Client() as client:
            stt = SpeachesSTT(url=BASE_URL, model="whisper-test", language="nl", client=client)
            tr = stt.transcribe(stereo, sample_rate=48000)

    assert tr.audio_s == pytest.approx(1.0)
    _, files = _parse_multipart(route.calls.last.request)
    _, wav_bytes = files["file"]
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 16000
        decoded = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
    # Interior samples should be close to mean(0.4, 0.2) = 0.3
    assert float(np.mean(decoded[1000:-1000])) == pytest.approx(0.3, abs=0.01)


def test_stt_empty_input_makes_no_request() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(f"{BASE_URL}/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": "should not be called"})
        )
        with httpx.Client() as client:
            stt = SpeachesSTT(url=BASE_URL, model="whisper-test", language="en", client=client)
            tr = stt.transcribe(np.zeros(0, dtype=np.float32), sample_rate=16000)

    assert tr.text == ""
    assert tr.language == "en"
    assert not route.called


def test_stt_http_500_raises_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="reachy_assistant.voice.speaches"):
        with respx.mock(assert_all_called=True) as router:
            router.post(f"{BASE_URL}/v1/audio/transcriptions").mock(
                return_value=httpx.Response(500, text="whisper crashed")
            )
            with httpx.Client() as client:
                stt = SpeachesSTT(url=BASE_URL, model="whisper-test", client=client)
                with pytest.raises(httpx.HTTPStatusError):
                    stt.transcribe(np.zeros(1600, dtype=np.float32), sample_rate=16000)

    assert "500" in caplog.text
    assert "whisper crashed" in caplog.text


def test_stt_warmup_ensures_model_and_transcribes_silence() -> None:
    model_id = "Systran/faster-whisper-large-v3-turbo"
    with respx.mock(assert_all_called=True) as router:
        model_route = router.post(f"{BASE_URL}/v1/models/{model_id}").mock(
            return_value=httpx.Response(409, text="exists")
        )
        stt_route = router.post(f"{BASE_URL}/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": ""})
        )
        with httpx.Client() as client:
            stt = SpeachesSTT(url=BASE_URL, model=model_id, client=client)
            stt.warmup()

    assert model_route.called
    assert stt_route.called
    _, files = _parse_multipart(stt_route.calls.last.request)
    _, wav_bytes = files["file"]
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 8000


# ---------------------------------------------------------------------------
# SpeachesTTS tests
# ---------------------------------------------------------------------------


def test_tts_json_body_and_16bit_22050_resampled_to_24000() -> None:
    model_id = "speaches-ai/piper-nl_BE-nathalie-medium"
    # 1.0 s of 16-bit mono PCM at 22050 Hz
    t = np.linspace(0.0, 1.0, 22050, endpoint=False, dtype=np.float32)
    pcm16 = np.round(0.5 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2")
    wav_bytes = _make_pcm_wav(pcm16, sample_rate=22050, sampwidth=2, channels=1)

    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{BASE_URL}/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=wav_bytes, headers={"content-type": "audio/wav"})
        )
        with httpx.Client() as client:
            tts = SpeachesTTS(
                url=f"{BASE_URL}/",
                model=model_id,
                voice="nathalie",
                sample_rate=24000,
                speed=1.1,
                client=client,
            )
            # Protocol compatibility check
            engine: TTSEngine = tts
            audio = engine.synthesize("Hallo allemaal!")

    assert tts.sample_rate == 24000
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) == 24000
    assert float(np.max(np.abs(audio))) <= 1.0

    req_body = json.loads(route.calls.last.request.content)
    assert req_body == {
        "model": model_id,
        "voice": "nathalie",
        "input": "Hallo allemaal!",
        "response_format": "wav",
        "speed": 1.1,
    }


def test_tts_stereo_to_mono_and_extra_params_merged() -> None:
    n_frames = 2400
    left = np.full(n_frames, int(0.6 * 32768), dtype="<i2")
    right = np.full(n_frames, int(-0.2 * 32768), dtype="<i2")
    interleaved = np.empty(n_frames * 2, dtype="<i2")
    interleaved[0::2] = left
    interleaved[1::2] = right
    wav_bytes = _make_pcm_wav(interleaved, sample_rate=24000, sampwidth=2, channels=2)

    with respx.mock(assert_all_called=True) as router:
        route = router.post(f"{BASE_URL}/v1/audio/speech").mock(
            return_value=httpx.Response(200, content=wav_bytes)
        )
        with httpx.Client() as client:
            tts = SpeachesTTS(
                url=BASE_URL,
                model="speaches-ai/Kokoro-82M-v1.0-ONNX",
                voice="af_heart",
                sample_rate=24000,
                extra={"language": "nl", "volume": 0.9},
                client=client,
            )
            audio = tts.synthesize("Test stereo")

    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert len(audio) == n_frames
    # Mean of 0.6 and -0.2 is 0.2
    assert float(np.mean(audio)) == pytest.approx(0.2, abs=1e-3)

    req_body = json.loads(route.calls.last.request.content)
    assert req_body["language"] == "nl"
    assert req_body["volume"] == 0.9


def test_tts_decodes_8bit_32bit_and_ieee_float_wav() -> None:
    n_frames = 1200
    # 8-bit unsigned PCM: 192 -> (192 - 128) / 128 = +0.5
    wav_8bit = _make_pcm_wav(np.full(n_frames, 192, dtype=np.uint8), sample_rate=24000, sampwidth=1)
    # 32-bit signed PCM: -0.25 * 2^31
    wav_32bit = _make_pcm_wav(
        np.full(n_frames, int(-0.25 * 2147483648), dtype="<i4"), sample_rate=24000, sampwidth=4
    )
    # IEEE float32 WAV (wave module cannot read format tag 3 -> scipy fallback), plus clipping check
    wav_float = _make_float_wav(np.full(n_frames, 1.5, dtype=np.float32), sample_rate=24000)

    with respx.mock(assert_all_called=True) as router:
        router.post(f"{BASE_URL}/v1/audio/speech").mock(
            side_effect=[
                httpx.Response(200, content=wav_8bit),
                httpx.Response(200, content=wav_32bit),
                httpx.Response(200, content=wav_float),
            ]
        )
        with httpx.Client() as client:
            tts = SpeachesTTS(url=BASE_URL, model="tts-model", voice="v", sample_rate=24000, client=client)
            a8 = tts.synthesize("een")
            a32 = tts.synthesize("twee")
            af = tts.synthesize("drie")

    assert float(np.mean(a8)) == pytest.approx(0.5, abs=1e-3)
    assert float(np.mean(a32)) == pytest.approx(-0.25, abs=1e-5)
    assert float(np.mean(af)) == pytest.approx(1.0, abs=1e-5)


def test_tts_blank_text_makes_no_request() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(f"{BASE_URL}/v1/audio/speech").mock(return_value=httpx.Response(200, content=b""))
        with httpx.Client() as client:
            tts = SpeachesTTS(url=BASE_URL, model="tts-model", voice="v", client=client)
            out1 = tts.synthesize("")
            out2 = tts.synthesize("   \n\t ")

    assert out1.dtype == np.float32 and out1.size == 0
    assert out2.dtype == np.float32 and out2.size == 0
    assert not route.called


def test_tts_http_500_raises_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="reachy_assistant.voice.speaches"):
        with respx.mock(assert_all_called=True) as router:
            router.post(f"{BASE_URL}/v1/audio/speech").mock(
                return_value=httpx.Response(500, text="tts model missing")
            )
            with httpx.Client() as client:
                tts = SpeachesTTS(url=BASE_URL, model="tts-model", voice="v", client=client)
                with pytest.raises(httpx.HTTPStatusError):
                    tts.synthesize("Hallo")

    assert "500" in caplog.text
    assert "tts model missing" in caplog.text


def test_tts_warmup_swallows_exceptions(caplog: pytest.LogCaptureFixture) -> None:
    model_id = "speaches-ai/Kokoro-82M-v1.0-ONNX"
    with caplog.at_level(logging.WARNING, logger="reachy_assistant.voice.speaches"):
        with respx.mock(assert_all_called=True) as router:
            model_route = router.post(f"{BASE_URL}/v1/models/{model_id}").mock(
                return_value=httpx.Response(200)
            )
            speech_route = router.post(f"{BASE_URL}/v1/audio/speech").mock(
                return_value=httpx.Response(503, text="loading")
            )
            with httpx.Client() as client:
                tts = SpeachesTTS(url=BASE_URL, model=model_id, voice="v", client=client)
                tts.warmup()

    assert model_route.called
    assert speech_route.called
    assert json.loads(speech_route.calls.last.request.content)["input"] == "Hallo."
    assert "warmup failed" in caplog.text


def test_stt_auto_language_detects_english() -> None:
    with respx.mock(base_url=BASE_URL) as router:
        route = router.post("/v1/audio/transcriptions").mock(
            return_value=httpx.Response(200, json={"text": " What is React? ", "language": "en"})
        )
        stt = SpeachesSTT(BASE_URL, "whisper", language="auto", languages=["nl", "en"])
        tr = stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert tr.text == "What is React?"
    assert tr.language == "en"
    body = route.calls[0].request.content
    assert b'name="language"' not in body
    assert b"verbose_json" in body


def test_stt_auto_language_outside_allowed_is_redone_in_fallback() -> None:
    with respx.mock(base_url=BASE_URL) as router:
        route = router.post("/v1/audio/transcriptions").mock(
            side_effect=[
                httpx.Response(200, json={"text": "Wat is React", "language": "af"}),
                httpx.Response(200, json={"text": "Wat is React?"}),
            ]
        )
        stt = SpeachesSTT(BASE_URL, "whisper", language="auto", languages=["nl", "en"])
        tr = stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert route.call_count == 2
    assert b'name="language"\r\n\r\nnl' in route.calls[1].request.content
    assert tr.language == "nl"
    assert tr.text == "Wat is React?"
