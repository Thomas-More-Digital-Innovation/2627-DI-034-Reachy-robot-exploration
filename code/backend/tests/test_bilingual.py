"""Language splitting and bilingual blending."""

import numpy as np

from reachy_assistant.config import REPO_ROOT
from reachy_assistant.voice.bilingual import BilingualTTS, Glossary, Segment, split_languages

G = Glossary(["React", "Vue", "pull request", "pull", "Node.js", "Docker"])


def test_split_terms_and_longest_match() -> None:
    segs = split_languages("Met een pull request voeg je code toe in React.", G)
    assert segs == [
        Segment("nl", "Met een"),
        Segment("en", "pull request"),
        Segment("nl", "voeg je code toe in"),
        Segment("en", "React."),
    ]


def test_split_merges_terms_joined_by_punctuation_only() -> None:
    assert split_languages("React, Vue en Docker zijn populair.", G) == [
        Segment("en", "React, Vue"),
        Segment("nl", "en"),
        Segment("en", "Docker"),
        Segment("nl", "zijn populair."),
    ]


def test_split_is_case_insensitive_and_word_bounded() -> None:
    assert split_languages("docker en Node.js", G) == [
        Segment("en", "docker"),
        Segment("nl", "en"),
        Segment("en", "Node.js"),
    ]
    # no match inside other words
    assert split_languages("Reactie op de vraag.", G) == [Segment("nl", "Reactie op de vraag.")]


def test_no_terms_is_one_dutch_segment() -> None:
    assert split_languages("Goeiemorgen klas.", G) == [Segment("nl", "Goeiemorgen klas.")]


def test_real_glossary_loads() -> None:
    g = Glossary.load(REPO_ROOT / "config" / "glossary.yaml")
    assert "pull request" in [t.lower() for t in g.terms]
    assert split_languages("Een pull request.", g)[1] == Segment("en", "pull request.")


class _Tone:
    """Fake TTS: 0.1 s silence + tone + 0.1 s silence, amplitude per voice."""

    def __init__(self, sr: int, amp: float, freq: float) -> None:
        self.sample_rate, self.amp, self.freq, self.calls = sr, amp, freq, []

    def synthesize(self, text: str) -> np.ndarray:
        self.calls.append(text)
        t = np.arange(int(0.3 * self.sample_rate)) / self.sample_rate
        tone = (self.amp * np.sin(2 * np.pi * self.freq * t)).astype(np.float32)
        pad = np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        return np.concatenate([pad, tone, pad])


def test_bilingual_tts_routes_segments_and_matches_loudness() -> None:
    nl, en = _Tone(22050, 0.2, 200), _Tone(16000, 0.8, 300)
    tts = BilingualTTS(nl, en, G)
    out = tts.synthesize("Vandaag leren we React.")
    assert nl.calls == ["Vandaag leren we"] and en.calls == ["React."]
    assert out.dtype == np.float32 and np.max(np.abs(out)) <= 1.0
    # inner silences trimmed: much shorter than 3 x 0.5 s
    assert out.size < 0.8 * 22050
    # English part was scaled down towards the Dutch loudness (0.8 -> ~0.2)
    assert np.max(np.abs(out)) < 0.4


def test_bilingual_tts_all_dutch_uses_dutch_voice_untouched() -> None:
    nl, en = _Tone(22050, 0.2, 200), _Tone(22050, 0.8, 300)
    out = BilingualTTS(nl, en, G).synthesize("Goeiemorgen klas.")
    assert en.calls == [] and out.size == int(0.5 * 22050)
