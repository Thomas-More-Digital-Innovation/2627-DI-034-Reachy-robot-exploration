"""Bilingual speech: Dutch sentences with English technical terms spoken in English.

1. `split_languages` finds glossary terms (config/glossary.yaml) in a Dutch sentence and cuts it
   into language segments. The LLM is NOT trusted to tag English (Phase 0: it ignored <en> tags).
2. `BilingualTTS` synthesizes Dutch segments with the Dutch voice and English segments with
   the English voice, then blends them into one utterance: trim inner silences, match
   loudness to the Dutch voice, short equal-power crossfades.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from scipy.signal import resample_poly

from reachy_assistant.voice.base import TTSEngine

log = logging.getLogger(__name__)

Lang = Literal["nl", "en"]


@dataclass(frozen=True)
class Segment:
    lang: Lang
    text: str


class Glossary:
    """English terms, matched case-insensitively on whole words, longest first."""

    def __init__(self, terms: Iterable[str]) -> None:
        uniq = sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True)
        self.terms = uniq
        if uniq:
            alt = "|".join(re.escape(t) for t in uniq)
            # word boundaries that also work for terms like "Node.js" / ".NET" / "C#"
            self._re: re.Pattern[str] | None = re.compile(rf"(?<![\w.])(?:{alt})(?![\w])", re.IGNORECASE)
        else:
            self._re = None

    @classmethod
    def load(cls, path: Path) -> Glossary:
        if not path.exists():
            log.warning("glossary %s not found; English terms will be spoken in Dutch", path)
            return cls([])
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(raw.get("terms", []))

    def finditer(self, text: str) -> Iterable[re.Match[str]]:
        return self._re.finditer(text) if self._re is not None else ()


_ONLY_GLUE = re.compile(r"^[\s,;:]*$")
_NO_WORDS = re.compile(r"^[^\w]*$")  # only punctuation/space: never a segment of its own


def split_languages(text: str, glossary: Glossary) -> list[Segment]:
    """Cut a sentence into nl/en segments.

    Joiners between two English terms ("React en Vue" stays 3 segments, but "React, Vue" with
    only punctuation between becomes one English segment). Punctuation and spaces stay with the
    preceding segment so the cut points fall on natural boundaries.
    """
    segs: list[Segment] = []
    pos = 0
    for m in glossary.finditer(text):
        before = text[pos : m.start()]
        if before:
            if segs and segs[-1].lang == "en" and _ONLY_GLUE.match(before):
                segs[-1] = Segment("en", segs[-1].text + before)
            elif segs and _NO_WORDS.match(before):
                segs[-1] = Segment(segs[-1].lang, segs[-1].text + before)
            else:
                segs.append(Segment("nl", before))
        if segs and segs[-1].lang == "en":
            segs[-1] = Segment("en", segs[-1].text + m.group(0))
        else:
            segs.append(Segment("en", m.group(0)))
        pos = m.end()
    if pos < len(text):
        rest = text[pos:]
        if segs and _NO_WORDS.match(rest):
            segs[-1] = Segment(segs[-1].lang, segs[-1].text + rest)
        else:
            segs.append(Segment("nl", rest))
    # drop empty, strip, keep order
    out = [Segment(s.lang, s.text.strip()) for s in segs if s.text.strip()]
    return out or [Segment("nl", text.strip())]


# ---------------------------------------------------------------- audio blending
def _resample(pcm: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return pcm
    g = math.gcd(src, dst)
    return np.asarray(resample_poly(pcm, dst // g, src // g), dtype=np.float32)


def _trim(pcm: np.ndarray, sr: int, threshold: float = 0.01, keep_s: float = 0.02) -> np.ndarray:
    """Trim leading/trailing near-silence, keeping a little padding."""
    if pcm.size == 0:
        return pcm
    loud = np.flatnonzero(np.abs(pcm) > threshold)
    if loud.size == 0:
        return pcm[:0]
    keep = int(keep_s * sr)
    return pcm[max(0, loud[0] - keep) : min(pcm.size, loud[-1] + keep)]


def _rms(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return 0.0
    voiced = pcm[np.abs(pcm) > 0.01]
    return float(np.sqrt(np.mean((voiced if voiced.size else pcm) ** 2)))


def _join(parts: list[np.ndarray], sr: int, fade_s: float = 0.015) -> np.ndarray:
    """Concatenate with equal-power crossfades."""
    parts = [p for p in parts if p.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    out = parts[0].astype(np.float32)
    n = int(fade_s * sr)
    for p in parts[1:]:
        k = min(n, out.size, p.size)
        if k > 1:
            t = np.linspace(0.0, math.pi / 2, k, dtype=np.float32)
            mixed = out[-k:] * np.cos(t) + p[:k] * np.sin(t)
            out = np.concatenate([out[:-k], mixed, p[k:]])
        else:
            out = np.concatenate([out, p])
    return out


class BilingualTTS:
    """TTSEngine that speaks glossary terms with an English voice inside Dutch speech."""

    def __init__(self, nl: TTSEngine, en: TTSEngine, glossary: Glossary) -> None:
        self.nl = nl
        self.en = en
        self.glossary = glossary
        self.sample_rate: int = nl.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        segs = split_languages(text, self.glossary)
        if all(s.lang == "nl" for s in segs):
            return self.nl.synthesize(text)
        sr = self.sample_rate
        rendered: list[tuple[Lang, np.ndarray]] = []
        for s in segs:
            eng = self.en if s.lang == "en" else self.nl
            pcm = _resample(np.asarray(eng.synthesize(s.text), dtype=np.float32), eng.sample_rate, sr)
            rendered.append((s.lang, _trim(pcm, sr)))
        # match English loudness to the Dutch voice so terms don't jump out
        nl_rms = [_rms(p) for lang, p in rendered if lang == "nl" and p.size]
        target = float(np.median(nl_rms)) if nl_rms else 0.0
        parts: list[np.ndarray] = []
        for i, (lang, p) in enumerate(rendered):
            if lang == "en" and target > 0:
                r = _rms(p)
                if r > 0:
                    p = p * min(4.0, target / r)
            parts.append(p)
            # a tiny gap after a segment that ends a clause keeps the rhythm natural
            if i < len(rendered) - 1 and segs[i].text[-1:] in ",;:":
                parts.append(np.zeros(int(0.12 * sr), dtype=np.float32))
        return np.clip(_join(parts, sr), -1.0, 1.0)
