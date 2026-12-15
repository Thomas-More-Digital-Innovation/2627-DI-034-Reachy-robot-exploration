"""Supertonic client, batched bilingual rendering, and Dutch-conjugated English verbs."""

from __future__ import annotations

import base64
import json

import httpx
import numpy as np
import pytest
import respx

from reachy_assistant.voice.bilingual import BilingualTTS, Glossary, split_languages
from reachy_assistant.voice.supertonic import SupertonicTTS

URL = "http://supertonic.local:8001"


def _b64(pcm: np.ndarray) -> str:
    return base64.b64encode(pcm.astype("<f4").tobytes()).decode()


@pytest.mark.parametrize(
    ("word", "spoken"),
    [
        ("merget", "merged"),
        ("gemerged", "merged"),
        ("mergede", "merged"),
        ("mergen", "merge"),
        ("committen", "commit"),
        ("deployen", "deploy"),
        ("gedeployd", "deployed"),
        ("deployt", "deployed"),
        ("pusht", "pushed"),
        ("gepusht", "pushed"),
        ("Pusht", "Pushed"),
        ("springen", None),  # real Dutch word
        ("testen", None),
        ("werkt", None),
        ("merge", None),  # already English
    ],
)
def test_english_verb_form(word: str, spoken: str | None) -> None:
    g = Glossary(["merge", "commit", "deploy", "push", "Spring Boot"])
    assert g.english_verb_form(word) == spoken


def test_split_speaks_conjugated_verb_in_english() -> None:
    g = Glossary(["main branch", "merge"], use_frequency=False)
    segs = split_languages("Je hem naar de main branch merget.", g)
    assert segs[-1].lang == "en"
    assert segs[-1].text == "main branch merged."


@respx.mock
def test_client_sends_pieces_and_resamples() -> None:
    route = respx.post(f"{URL}/v1/segments").mock(
        return_value=httpx.Response(
            200, json={"sample_rate": 44100, "audio": [_b64(np.full(4410, 0.1)), _b64(np.full(8820, 0.2))]}
        )
    )
    tts = SupertonicTTS(URL, "M1", "nl", sample_rate=24000)
    out = tts.synthesize_segments([("Met een", "nl"), ("   ", "nl"), ("pull request", "en")])
    body = json.loads(route.calls[0].request.content)
    assert body == {
        "voice": "M1",
        "segments": [{"text": "Met een", "lang": "nl"}, {"text": "pull request", "lang": "en"}],
    }
    assert [len(p) for p in out] == [2400, 0, 4800]
    assert tts.for_lang("en").batch_key == tts.batch_key


@respx.mock
def test_bilingual_uses_one_request_for_same_server() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        n = len(json.loads(request.content)["segments"])
        return httpx.Response(200, json={"sample_rate": 24000, "audio": [_b64(np.full(2400, 0.3))] * n})

    route = respx.post(f"{URL}/v1/segments").mock(side_effect=reply)
    nl = SupertonicTTS(URL, "M1", "nl")
    tts = BilingualTTS(nl, nl.for_lang("en"), Glossary(["pull request"], use_frequency=False))
    pcm = tts.synthesize("Met een pull request vraag je een review.")
    assert route.call_count == 1
    langs = [s["lang"] for s in json.loads(route.calls[0].request.content)["segments"]]
    assert langs == ["nl", "en", "nl"]
    assert pcm.size > 0
