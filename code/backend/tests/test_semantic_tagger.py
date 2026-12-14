"""Semantic nl/en decision: tagger output parsing, phrase placement and fallback."""

import httpx
import respx

from reachy_assistant.config import Endpoint
from reachy_assistant.voice.bilingual import BilingualTTS, Glossary, Segment, split_languages
from reachy_assistant.voice.tagger import SemanticTagger, parse_tagger_output


def test_parse_tagger_output() -> None:
    assert parse_tagger_output("Docker | pull request") == ["Docker", "pull request"]
    assert parse_tagger_output(" - ") == []
    assert parse_tagger_output('"XML" | `JSON`\n[REST API]') == ["XML", "JSON", "REST API"]


def test_split_uses_tagger_phrases_instead_of_rules() -> None:
    g = Glossary(["Docker"], dutch_words=["data"])
    text = "In Java maak je een class aan en bekijk je de data."
    # semantic: the tagger knows "class" is English here; "data" is overridden to Dutch
    assert split_languages(text, g, ["Java", "class", "data"]) == [
        Segment("nl", "In"),
        Segment("en", "Java"),
        Segment("nl", "maak je een"),
        Segment("en", "class"),
        Segment("nl", "aan en bekijk je de data."),
    ]
    # tagger said: nothing English -> all Dutch, even though rules would find Docker
    assert split_languages("Met Docker werken.", g, []) == [Segment("nl", "Met Docker werken.")]
    # tagger unavailable (None) -> rule-based fallback
    assert split_languages("Met Docker werken.", g, None)[1] == Segment("en", "Docker")


def test_phrases_not_in_sentence_are_ignored_and_repeats_found() -> None:
    g = Glossary([])
    segs = split_languages("Een class en nog een class.", g, ["class", "class", "object"])
    assert [s for s in segs if s.lang == "en"] == [Segment("en", "class"), Segment("en", "class.")]


@respx.mock
def test_tagger_ollama_request_and_timeout_fallback() -> None:
    ep = Endpoint(url="http://tagger.test", api_style="ollama", model="m")
    route = respx.post("http://tagger.test/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "Docker | container"}})
    )
    t = SemanticTagger(ep, timeout_s=0.5)
    assert t.tag("Met Docker draai je een container.") == ["Docker", "container"]
    body = route.calls.last.request.content.decode()
    assert '"think":false' in body.replace(" ", "") and '"keep_alive"' in body

    route.mock(side_effect=httpx.ReadTimeout("slow"))
    assert t.tag("Met Docker.") is None  # caller falls back to rules


class _Tone:
    def __init__(self) -> None:
        self.sample_rate, self.calls = 16000, []

    def synthesize(self, text: str):  # type: ignore[no-untyped-def]
        import numpy as np

        self.calls.append(text)
        return np.full(1600, 0.2, dtype=np.float32)


class _FixedTagger:
    def __init__(self, phrases: list[str] | None) -> None:
        self.phrases = phrases

    def tag(self, sentence: str) -> list[str] | None:
        return self.phrases


def test_bilingual_tts_follows_tagger() -> None:
    nl, en = _Tone(), _Tone()
    BilingualTTS(nl, en, Glossary(["Docker"]), _FixedTagger(["class"])).synthesize("Een class in Docker.")
    assert en.calls == ["class"] and nl.calls == ["Een", "in Docker."]
