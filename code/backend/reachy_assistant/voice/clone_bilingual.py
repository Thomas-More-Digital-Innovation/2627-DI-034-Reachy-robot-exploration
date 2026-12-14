"""Cloned-voice bilingual speech (the user's own voice for Dutch AND English).

Per sentence (decided with the user on 2026-12-14, "option 3"):
1. The semantic tagger (or the rule-based fallback) finds the English terms.
2. Terms with a REVIEWED phonetic spelling (config/pronunciations.yaml) are written in Dutch
   spelling, so they become Dutch text that sounds English.
3. If nothing English is left, the whole sentence is spoken in ONE Dutch pass (smoothest).
4. Otherwise "split v2": every segment in its own language with the same voice, without
   sentence-final intonation mid-sentence, envelope-trimmed, babble-guarded, crossfaded.
5. Unknown terms get an LLM spelling suggestion in the background (never blocks speech); it is
   written to `suggested`, which is NOT used until a human moves it to `reviewed`.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import yaml

from reachy_assistant.config import Endpoint
from reachy_assistant.voice.bilingual import Glossary, PhraseTagger, Segment, split_languages
from reachy_assistant.voice.clone import CloneTTS

log = logging.getLogger(__name__)

RESPELL_PROMPT = (
    "Je helpt een Nederlandstalige tekst-naar-spraak om Engelse IT-termen Engels te laten klinken. "
    "Schrijf de term zoals een Vlaamse IT-leerkracht hem uitspreekt, maar in NEDERLANDSE spelling, "
    "zodat een Nederlandse voorleesstem de Engelse uitspraak benadert. Gebruik eenvoudige "
    "Nederlandse klanken (oe, ie, ee, ij, sj, dzj). Vertaal de term NIET naar een Nederlands woord. "
    "Voorbeelden: container -> konténer, update -> uppdeet, server -> sörver, JSON -> djee-son, "
    "pull request -> poel rie-kwest. Antwoord met alleen de spelling."
)
_TRAIL_PUNCT = re.compile(r"[.,;:!?…]+$")


# ------------------------------------------------------------------ pronunciation dictionary
class Pronunciations:
    """reviewed (used) and suggested (not used) phonetic spellings, persisted in YAML."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.reviewed: dict[str, str] = {}
        self.suggested: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        raw: dict[str, Any] = {}
        if self.path.exists():
            raw = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        with self._lock:
            self.reviewed = {str(k): str(v) for k, v in (raw.get("reviewed") or {}).items()}
            self.suggested = {str(k): str(v) for k, v in (raw.get("suggested") or {}).items()}

    def lookup(self, term: str) -> str | None:
        t = term.lower()
        with self._lock:
            for k, v in self.reviewed.items():
                if k.lower() == t:
                    return v
        return None

    def known(self, term: str) -> bool:
        t = term.lower()
        with self._lock:
            return any(k.lower() == t for k in (*self.reviewed, *self.suggested))

    def add_suggestion(self, term: str, spelling: str) -> None:
        """Append to `suggested` without rewriting the human-edited part of the file."""
        with self._lock:
            if any(k.lower() == term.lower() for k in (*self.reviewed, *self.suggested)):
                return
            self.suggested[term] = spelling
            text = self.path.read_text(encoding="utf-8") if self.path.exists() else "reviewed:\nsuggested:\n"
            if not re.search(r"^suggested:", text, re.MULTILINE):
                text = text.rstrip("\n") + "\nsuggested:\n"
            line = f"  {yaml.safe_dump({term: spelling}, allow_unicode=True).strip()}\n"
            if not text.endswith("\n"):
                text += "\n"
            self.path.write_text(text + line, encoding="utf-8")


# ------------------------------------------------------------------ audio helpers
def envelope_trim(
    pcm: np.ndarray,
    sr: int,
    rel_db: float = -38.0,
    pad_s: float = 0.012,
    max_gap_s: float = 0.35,
    expected_s: float | None = None,
) -> np.ndarray:
    """Trim by the 10 ms RMS envelope relative to the loudest frame.

    Run-on ("babble") guard: a silence longer than max_gap_s means the real speech ended. With
    `expected_s` (rough duration of the text) any such gap after 30% of the expected duration cuts
    the rest, however long the run-on is; without it, only a gap in the second half counts."""
    hop = max(1, int(0.01 * sr))
    n = len(pcm) // hop
    if n == 0:
        return pcm
    rms = np.sqrt(np.mean(pcm[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    thr = max(float(rms.max()) * 10 ** (rel_db / 20), 1e-3)
    voiced = np.flatnonzero(rms > thr)
    if voiced.size == 0:
        return pcm[:0]
    cut_end = int(voiced[-1])
    for i, gap in enumerate(np.diff(voiced)):
        if gap * 0.01 <= max_gap_s:
            continue
        spoken_s = (voiced[i] - voiced[0]) * 0.01
        if (expected_s is not None and spoken_s >= 0.3 * expected_s) or (
            expected_s is None and voiced[i] > voiced[0] + 0.5 * (voiced[-1] - voiced[0])
        ):
            cut_end = int(voiced[i])
            break
    a = max(0, int(voiced[0]) * hop - int(pad_s * sr))
    b = min(len(pcm), (cut_end + 1) * hop + int(pad_s * sr))
    return pcm[a:b]


def _rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    v = x[np.abs(x) > 0.01]
    return float(np.sqrt(np.mean((v if v.size else x) ** 2)))


def crossfade_join(parts: list[np.ndarray], sr: int, fade_s: float = 0.03) -> np.ndarray:
    parts = [p for p in parts if p.size]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    out = parts[0].astype(np.float32)
    n = int(fade_s * sr)
    for p in parts[1:]:
        k = min(n, len(out) // 2, len(p) // 2)
        if k > 2:
            t = np.linspace(0.0, math.pi / 2, k, dtype=np.float32)
            out = np.concatenate([out[:-k], out[-k:] * np.cos(t) + p[:k] * np.sin(t), p[k:]])
        else:
            out = np.concatenate([out, p])
    return out


# ------------------------------------------------------------------ the engine
def apply_reviewed(segs: list[Segment], pron: Pronunciations) -> list[Segment]:
    """English segments with a reviewed spelling become Dutch text; adjacent Dutch merges."""
    out: list[Segment] = []
    for s in segs:
        seg = s
        if s.lang == "en":
            core = _TRAIL_PUNCT.sub("", s.text).strip()
            spelled = pron.lookup(core)
            if spelled is not None:
                seg = Segment("nl", s.text.replace(core, spelled, 1))
        if out and out[-1].lang == seg.lang == "nl":
            out[-1] = Segment("nl", f"{out[-1].text} {seg.text}")
        else:
            out.append(seg)
    return out


class ClonedBilingualTTS:
    """TTSEngine: Dutch sentences with English terms, all in the cloned voice."""

    def __init__(
        self,
        clone: CloneTTS,
        glossary: Glossary,
        pronunciations: Pronunciations,
        tagger: PhraseTagger | None = None,
        suggester: Endpoint | None = None,
    ) -> None:
        self.clone = clone
        self.glossary = glossary
        self.pron = pronunciations
        self.tagger = tagger
        self.suggester = suggester
        self.sample_rate: int = clone.sample_rate
        self._suggesting: set[str] = set()

    def warmup(self) -> None:
        warm = getattr(self.clone, "warmup", None)
        if callable(warm):
            warm()
        self.sample_rate = self.clone.sample_rate

    def set_reference(self, path: Path) -> None:
        setter = getattr(self.clone, "set_reference", None)
        if callable(setter):
            setter(path)

    def plan(self, text: str) -> list[Segment]:
        phrases = self.tagger.tag(text) if self.tagger is not None else None
        return apply_reviewed(split_languages(text, self.glossary, phrases), self.pron)

    def synthesize(self, text: str) -> np.ndarray:
        self.pron.reload()  # cheap; lets the teacher edit the file while the robot runs
        segs = self.plan(text)
        sr = self.sample_rate = self.clone.sample_rate
        for s in segs:
            if s.lang == "en":
                self._suggest_later(_TRAIL_PUNCT.sub("", s.text).strip())
        if all(s.lang == "nl" for s in segs):
            joined = " ".join(s.text for s in segs)
            return np.clip(envelope_trim(self.clone.synthesize_lang(joined, "nl"), sr), -1.0, 1.0)
        return self._split(segs, sr)

    def _split(self, segs: list[Segment], sr: int) -> np.ndarray:
        rendered: list[tuple[str, np.ndarray, bool]] = []
        for i, s in enumerate(segs):
            last = i == len(segs) - 1
            text = s.text.strip()
            if not last:  # no sentence-final intonation mid-sentence
                text = re.sub(r"[.!?…]+$", "", text).rstrip(",;:")
            expected = 0.075 * len(text) + 0.35
            best: np.ndarray | None = None
            for attempt in range(3):  # babble guard: very short inputs sometimes run on
                temperature = 0.55 if attempt == 0 else 0.4
                raw = self.clone.synthesize_lang(text, s.lang, temperature)
                pcm = envelope_trim(raw, sr, expected_s=expected)
                if len(pcm) / sr <= 2.2 * expected:
                    best = pcm
                    break
                if best is None or len(pcm) < len(best):
                    best = pcm
            assert best is not None
            rendered.append((s.lang, best, (not last) and s.text.strip()[-1:] in ",;:"))
        nl = [_rms(p) for lang, p, _ in rendered if lang == "nl" and p.size]
        target = float(np.median(nl)) if nl else 0.0
        parts: list[np.ndarray] = []
        for lang, p, pause in rendered:
            if lang == "en" and target and p.size:
                p = p * min(3.0, target / max(_rms(p), 1e-6))
            parts.append(p)
            if pause:
                parts.append(np.zeros(int(0.09 * sr), dtype=np.float32))
        return np.clip(crossfade_join(parts, sr), -1.0, 1.0)

    # ---------------------------------------------------------------- suggestions
    def _suggest_later(self, term: str) -> None:
        if not term or self.suggester is None or self.pron.known(term) or term.lower() in self._suggesting:
            return
        self._suggesting.add(term.lower())
        threading.Thread(target=self._suggest, args=(term,), name="respell", daemon=True).start()

    def _suggest(self, term: str) -> None:
        ep = self.suggester
        assert ep is not None
        try:
            msgs = [{"role": "system", "content": RESPELL_PROMPT}, {"role": "user", "content": term}]
            if ep.api_style == "ollama":
                r = httpx.post(
                    f"{ep.url}/api/chat",
                    timeout=60,
                    json={
                        "model": ep.model,
                        "stream": False,
                        "think": False,
                        "keep_alive": "2h",
                        "options": {"temperature": 0},
                        "messages": msgs,
                    },
                )
                spelling = str(r.json()["message"]["content"])
            else:
                r = httpx.post(
                    f"{ep.url}/v1/chat/completions",
                    timeout=60,
                    json={
                        "model": ep.model,
                        "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": msgs,
                    },
                )
                spelling = str(r.json()["choices"][0]["message"]["content"])
            spelling = spelling.strip().strip("\"'.").split("\n")[0]
            if spelling:
                self.pron.add_suggestion(term, spelling)
                log.info("pronunciation suggestion: %s -> %s (review in pronunciations.yaml)", term, spelling)
        except Exception as e:  # noqa: BLE001 - suggestions are best effort
            log.debug("respelling suggestion failed for %s: %s", term, e)
