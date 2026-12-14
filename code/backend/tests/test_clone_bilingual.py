"""Option 3: reviewed respellings -> one Dutch pass; otherwise split v2 in the same voice."""

import numpy as np

from reachy_assistant.voice.bilingual import Glossary, Segment
from reachy_assistant.voice.clone_bilingual import (
    ClonedBilingualTTS,
    Pronunciations,
    apply_reviewed,
    crossfade_join,
    envelope_trim,
)

SR = 24000


class FakeClone:
    sample_rate = SR

    def __init__(self, babble_first: bool = False) -> None:
        self.calls: list[tuple[str, str, float]] = []
        self.babble_first = babble_first

    def synthesize_lang(self, text: str, lang: str, temperature: float = 0.65) -> np.ndarray:
        self.calls.append((text, lang, temperature))
        speech = np.full(int(0.06 * len(text) * SR), 0.3, dtype=np.float32)
        pad = np.zeros(int(0.2 * SR), dtype=np.float32)
        if self.babble_first and len(self.calls) == 1:  # speech, long silence, run-on sound
            silence, run_on = np.zeros(SR, dtype=np.float32), np.full(3 * SR, 0.3, np.float32)
            return np.concatenate([pad, speech, silence, run_on])
        return np.concatenate([pad, speech, pad])


class FixedTagger:
    def __init__(self, phrases: list[str]) -> None:
        self.phrases = phrases

    def tag(self, sentence: str) -> list[str] | None:
        return self.phrases


def _pron(tmp_path, reviewed: dict[str, str]) -> Pronunciations:  # type: ignore[no-untyped-def]
    p = tmp_path / "pron.yaml"
    lines = ["reviewed:"] + [f"  {k}: {v}" for k, v in reviewed.items()] + ["suggested:", "  Java: djaa-va"]
    p.write_text("\n".join(lines) + "\n")
    return Pronunciations(p)


def test_reviewed_terms_become_dutch_and_merge(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pron = _pron(tmp_path, {"Docker": "dokker"})
    segs = [Segment("nl", "Met"), Segment("en", "Docker"), Segment("nl", "draai je dat.")]
    assert apply_reviewed(segs, pron) == [Segment("nl", "Met dokker draai je dat.")]
    # suggested spellings are NOT used
    assert apply_reviewed([Segment("en", "Java.")], pron) == [Segment("en", "Java.")]


def test_all_reviewed_sentence_is_one_dutch_pass(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clone = FakeClone()
    pron = _pron(tmp_path, {"Docker": "dokker"})
    tts = ClonedBilingualTTS(clone, Glossary([]), pron, FixedTagger(["Docker"]))
    tts.synthesize("Met Docker draai je een applicatie.")
    assert [(t, lang) for t, lang, _ in clone.calls] == [("Met dokker draai je een applicatie.", "nl")]


def test_unreviewed_term_uses_split_without_mid_sentence_full_stops(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clone = FakeClone()
    tts = ClonedBilingualTTS(clone, Glossary([]), _pron(tmp_path, {}), FixedTagger(["Java"]))
    out = tts.synthesize("In Java maak je een class.")
    calls = [(t, lang) for t, lang, _ in clone.calls]
    assert calls == [("In", "nl"), ("Java", "en"), ("maak je een class.", "nl")]
    # inner pads trimmed: much shorter than 3 x 0.4 s of padding + speech
    assert out.size < (0.06 * len("In Java maak je een class.") + 0.3) * SR


def test_babble_guard_retries_and_trim_drops_run_on(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pcm = FakeClone(babble_first=True).synthesize_lang("Java", "en")
    trimmed = envelope_trim(pcm, SR, expected_s=0.075 * len("Java") + 0.35)
    assert trimmed.size < 0.5 * SR  # the run-on after the long silence is gone


def test_crossfade_join_length() -> None:
    a, b = np.ones(SR, np.float32), np.ones(SR, np.float32)
    assert crossfade_join([a, b], SR, 0.03).size == 2 * SR - int(0.03 * SR)


def test_suggestions_are_appended_not_used(tmp_path) -> None:  # type: ignore[no-untyped-def]
    pron = _pron(tmp_path, {"Docker": "dokker"})
    pron.add_suggestion("Proxmox", "proks-moks")
    pron.reload()
    assert pron.suggested["Proxmox"] == "proks-moks" and pron.lookup("Proxmox") is None
    assert "Docker: dokker" in (tmp_path / "pron.yaml").read_text()  # human part untouched
