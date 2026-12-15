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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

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


_WORD = re.compile(r"\.?[A-Za-z][\w.+#'-]*[\w+#]|[A-Za-z]")
_ACRONYM = re.compile(r"^[A-Z]{2,6}[0-9]*$")  # XML, JSON, HTML5, CSS3
_CAMEL = re.compile(r"[a-z][A-Z]")  # getElementById, JavaScript, iPhone
_MIXED = re.compile(r"(?=.*[A-Za-z])(?=.*[0-9])")  # IPv6, ES6, OAuth2
_DOTTED = re.compile(r"^\.?[A-Za-z]+(\.[A-Za-z0-9]+)+$")  # Node.js, index.html, .NET


def _past(verb: str) -> str:
    """Regular English past tense: merge -> merged, deploy -> deployed, copy -> copied."""
    if verb.endswith("e"):
        return verb + "d"
    if verb.endswith("y") and verb[-2:-1] not in "aeiou":
        return verb[:-1] + "ied"
    return verb + "ed"


class Glossary:
    """Decides which words of a Dutch sentence are English.

    English when (in this order):
    1. listed in `terms` (multi-word terms win, longest first),
    2. an acronym (XML, JSON, API) unless listed in `dutch_acronyms`,
    3. a tech-style token: CamelCase, letters+digits (IPv6), dotted (Node.js),
    4. word frequency: >= 4 letters, common in English and clearly rarer in Dutch (wordfreq).
    Words in `dutch_words` are always Dutch.
    """

    def __init__(
        self,
        terms: Iterable[str],
        dutch_acronyms: Iterable[str] = (),
        dutch_words: Iterable[str] = (),
        use_frequency: bool = True,
        english_verbs: Iterable[str] = (),
    ) -> None:
        uniq = sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True)
        self.terms = uniq
        self.dutch_acronyms = {a.strip().upper() for a in dutch_acronyms}
        self.dutch_words = {w.strip().lower() for w in dutch_words}
        self.use_frequency = use_frequency
        # English verb stems that Dutch conjugates ("merget", "gecommit", "deployen")
        self.verbs = {t.lower() for t in uniq if t.isalpha() and " " not in t and len(t) >= 3}
        self.verbs |= {v.strip().lower() for v in english_verbs if v and v.strip()}
        self.verb_forms = self.verbs | {_past(v) for v in self.verbs}
        if uniq:
            alt = "|".join(re.escape(t) for t in uniq)
            # word boundaries that also work for terms like "Node.js" / ".NET" / "C#"
            self._re: re.Pattern[str] | None = re.compile(rf"(?<![\w.])(?:{alt})(?![\w])", re.IGNORECASE)
        else:
            self._re = None

    @classmethod
    def load(cls, path: Path) -> Glossary:
        if not path.exists():
            log.warning("glossary %s not found; only heuristics decide English terms", path)
            return cls([])
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls(
            raw.get("terms", []),
            raw.get("dutch_acronyms", []),
            raw.get("dutch_words", []),
            bool(raw.get("use_frequency", True)),
            raw.get("english_verbs", []),
        )

    def english_verb_form(self, word: str) -> str | None:
        """English form to SPEAK for a Dutch conjugation of an English verb, else None.
        merget/gemerged/mergede -> merged, gecommit -> commited, deployen/committen -> deploy/commit.
        Real Dutch words (springen, wordfreq nl >= 3) are left alone."""
        w = word.lower()
        if not w.isalpha() or w in self.verbs or w in self.dutch_words or len(w) < 4:
            return None

        def stem_of(rest: str) -> str | None:
            for cand in (rest, rest + "e", rest[:-1] if len(rest) > 3 and rest[-1] == rest[-2] else ""):
                if cand and cand in self.verbs:
                    return cand
            return None

        stem: str | None = None
        past = True
        if w.startswith("ge"):  # gecommit, gemerged, gedeployd, gepusht
            rest = w[2:]
            stem = stem_of(rest)
            for suf in ("ed", "d", "t"):
                if stem is None and rest.endswith(suf):
                    stem = stem_of(rest[: -len(suf)])
        if stem is None and w.endswith("en"):  # mergen, deployen, committen: infinitive -> base form
            stem = stem_of(w[:-2])
            past = stem is None
        if stem is None:
            for suf in ("den", "ten", "de", "te"):  # mergede, pushte, deployden
                if w.endswith(suf) and (stem := stem_of(w[: -len(suf)])):
                    break
        if stem is None and w.endswith("t"):  # merget, deployt, pusht: sounds like the English past
            stem, past = stem_of(w[:-1]), True
        if stem is None:
            return None
        if self.use_frequency:
            from wordfreq import zipf_frequency

            if zipf_frequency(w, "nl") >= 3.0:
                return None
        form = _past(stem) if past else stem
        return form.capitalize() if word[:1].isupper() else form

    def speakable(self, text: str) -> str:
        """Replace Dutch-conjugated English verbs by their English form (for speech only)."""

        def sub(m: re.Match[str]) -> str:
            return self.english_verb_form(m.group(0)) or m.group(0)

        return _WORD.sub(sub, text)

    def is_english_word(self, word: str) -> bool:
        w = word.strip(".'-")
        if not w or w.lower() in self.dutch_words:
            return False
        if _ACRONYM.match(w):
            return w not in self.dutch_acronyms
        if _CAMEL.search(w) or _MIXED.match(w) or _DOTTED.match(word):
            return True
        if w.lower() in self.verb_forms:
            return True
        if self.use_frequency and len(w) >= 4 and w.isalpha():
            from wordfreq import zipf_frequency

            en, nl = zipf_frequency(w, "en"), zipf_frequency(w, "nl")
            return en >= 3.0 and en - nl >= 0.8
        return False

    def spans(self, text: str) -> list[tuple[int, int]]:
        """Sorted, non-overlapping (start, end) character spans that are English."""
        found: list[tuple[int, int]] = []
        if self._re is not None:
            for m in self._re.finditer(text):
                if m.group(0).lower() not in self.dutch_words:
                    found.append((m.start(), m.end()))
        taken = found[:]

        def free(a: int, b: int) -> bool:
            return all(b <= s or a >= e for s, e in taken)

        for m in _WORD.finditer(text):
            a, b = m.start(), m.end()
            word = m.group(0)
            # "API's", "JSON-bestand": only the English stem
            stem = re.split(r"'|-(?=[a-z])", word)[0]
            b = a + len(stem)
            if free(a, b) and self.is_english_word(stem):
                found.append((a, b))
        return sorted(found)

    def finditer(self, text: str) -> Iterable[tuple[int, int]]:
        return self.spans(text)


_ONLY_GLUE = re.compile(r"^[\s,;:]*$")
_NO_WORDS = re.compile(r"^[^\w]*$")  # only punctuation/space: never a segment of its own


def phrase_spans(
    text: str, phrases: Iterable[str], glossary: Glossary | None = None
) -> list[tuple[int, int]]:
    """Locate the tagger's English phrases in the sentence (in order, whole words, any case)."""
    found: list[tuple[int, int]] = []
    pos = 0
    dutch = glossary.dutch_words if glossary is not None else set()
    for ph in phrases:
        if ph.lower() in dutch:
            continue
        m = re.compile(rf"(?<![\w]){re.escape(ph)}(?![\w])", re.IGNORECASE).search(text, pos)
        if m is None:  # not in order (repeat / reordered): search from the start, avoid overlaps
            m = re.compile(rf"(?<![\w]){re.escape(ph)}(?![\w])", re.IGNORECASE).search(text)
            if m is None or any(not (m.end() <= a or m.start() >= b) for a, b in found):
                continue
        found.append((m.start(), m.end()))
        pos = m.end()
    return sorted(found)


def split_languages(text: str, glossary: Glossary, phrases: list[str] | None = None) -> list[Segment]:
    """Cut a sentence into nl/en segments.

    `phrases` (from the semantic tagger) decides what is English; without it the rule-based
    glossary/heuristics decide (fallback).

    Joiners between two English terms ("React en Vue" stays 3 segments, but "React, Vue" with
    only punctuation between becomes one English segment). Punctuation and spaces stay with the
    preceding segment so the cut points fall on natural boundaries.
    """
    text = glossary.speakable(text)
    segs: list[Segment] = []
    pos = 0
    spans = phrase_spans(text, phrases, glossary) if phrases is not None else glossary.spans(text)
    for start, end in spans:
        term = text[start:end]
        before = text[pos:start]
        if before:
            if segs and segs[-1].lang == "en" and _ONLY_GLUE.match(before):
                segs[-1] = Segment("en", segs[-1].text + before)
            elif segs and _NO_WORDS.match(before):
                segs[-1] = Segment(segs[-1].lang, segs[-1].text + before)
            else:
                segs.append(Segment("nl", before))
        if segs and segs[-1].lang == "en":
            segs[-1] = Segment("en", segs[-1].text + term)
        else:
            segs.append(Segment("en", term))
        pos = end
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


class PhraseTagger(Protocol):
    def tag(self, sentence: str) -> list[str] | None: ...


class BilingualTTS:
    """TTSEngine that speaks glossary terms with an English voice inside Dutch speech."""

    def __init__(
        self, nl: TTSEngine, en: TTSEngine, glossary: Glossary, tagger: PhraseTagger | None = None
    ) -> None:
        self.nl = nl
        self.en = en
        self.glossary = glossary
        self.tagger = tagger
        self.sample_rate: int = nl.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        text = self.glossary.speakable(text)  # "merget" -> "merged", before the tagger sees it
        phrases = self.tagger.tag(text) if self.tagger is not None else None  # None -> rule-based
        segs = split_languages(text, self.glossary, phrases)
        if all(s.lang == "nl" for s in segs):
            return self.nl.synthesize(text)
        sr = self.sample_rate

        batch = getattr(self.nl, "synthesize_segments", None)
        key = getattr(self.nl, "batch_key", None)
        if callable(batch) and key is not None and key == getattr(self.en, "batch_key", None):
            # one voice, one server (Supertonic): all pieces in one request, one model pass per language
            pcms = batch([(s.text, s.lang) for s in segs])
            rendered = [
                (s.lang, _trim(_resample(np.asarray(pcm, dtype=np.float32), self.nl.sample_rate, sr), sr))
                for s, pcm in zip(segs, pcms, strict=True)
            ]
        else:

            def render(s: Segment) -> tuple[Lang, np.ndarray]:
                eng = self.en if s.lang == "en" else self.nl
                pcm = _resample(np.asarray(eng.synthesize(s.text), dtype=np.float32), eng.sample_rate, sr)
                return s.lang, _trim(pcm, sr)

            # segments are independent requests: synthesize them in parallel (order is kept by map)
            with ThreadPoolExecutor(max_workers=min(4, len(segs))) as pool:
                rendered = list(pool.map(render, segs))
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
