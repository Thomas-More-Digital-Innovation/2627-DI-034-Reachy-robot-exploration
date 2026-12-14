"""Sentence chunking for streaming LLM output and text cleanup for TTS."""

from __future__ import annotations

import re

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "bv.",
        "b.v.",
        "bijv.",
        "o.a.",
        "enz.",
        "nl.",
        "e.g.",
        "i.e.",
        "d.w.z.",
        "m.a.w.",
    }
)

_SENTENCE_END_RE = re.compile(r"[.!?…](?=\s)")
_CLAUSE_BREAK_RE = re.compile(r"[,;:](?= )")
_LEADING_PUNCT = "([\"'«„“‘"

_EN_TAG_RE = re.compile(r"</?en\b[^>]*>", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>+\s*")
_LIST_BULLET_RE = re.compile(r"(?m)^\s*[-*+•]\s+")
_MD_CHARS_RE = re.compile(r"[*_`#]")
_EMOJI_RE = re.compile(
    "["
    "\U0001f1e0-\U0001f1ff"  # flags
    "\U0001f300-\U0001f5ff"  # symbols & pictographs
    "\U0001f600-\U0001f64f"  # emoticons
    "\U0001f680-\U0001f6ff"  # transport & map symbols
    "\U0001f700-\U0001f77f"  # alchemical symbols
    "\U0001f780-\U0001f7ff"  # geometric shapes extended
    "\U0001f800-\U0001f8ff"  # supplemental arrows-C
    "\U0001f900-\U0001f9ff"  # supplemental symbols & pictographs
    "\U0001fa00-\U0001fa6f"  # chess symbols
    "\U0001fa70-\U0001faff"  # symbols & pictographs extended-A
    "\u2600-\u26ff"  # misc symbols
    "\u2700-\u27bf"  # dingbats
    "\ufe0f"  # variation selector-16
    "\u200d"  # zero width joiner
    "\u20e3"  # combining enclosing keycap
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def _non_space_len(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def _is_abbreviation(text: str, dot_idx: int) -> bool:
    if text[dot_idx] != ".":
        return False
    start = dot_idx
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    token = text[start : dot_idx + 1].lstrip(_LEADING_PUNCT).lower()
    return token in _ABBREVIATIONS


def clean_for_speech(text: str) -> str:
    """Strip markdown, <en> tags, URLs, emoji, and collapse whitespace for TTS."""
    out = _EN_TAG_RE.sub("", text)
    out = _MD_LINK_RE.sub(r"\1", out)
    out = _URL_RE.sub("", out)
    out = _BLOCKQUOTE_RE.sub("", out)
    out = _LIST_BULLET_RE.sub("", out)
    out = _MD_CHARS_RE.sub("", out)
    out = _EMOJI_RE.sub("", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


class SentenceChunker:
    """Incrementally splits streamed LLM text deltas into speakable sentence chunks."""

    def __init__(self, max_chars: int = 160, min_non_space: int = 2) -> None:
        self._max_chars = max_chars
        self._min_non_space = min_non_space
        self._buf: str = ""

    def feed(self, delta: str) -> list[str]:
        """Append a text delta and return any completed chunks."""
        if not delta:
            return []
        self._buf += delta
        chunks: list[str] = []

        # 1. Extract completed sentences ending with . ! ? … followed by whitespace.
        search_from = 0
        while True:
            match = _SENTENCE_END_RE.search(self._buf, search_from)
            if match is None:
                break
            end_idx = match.start()
            if _is_abbreviation(self._buf, end_idx):
                search_from = end_idx + 1
                continue

            candidate = self._buf[: end_idx + 1].strip()
            if _non_space_len(candidate) < self._min_non_space:
                # Too short: keep it in the buffer so it merges into the next chunk.
                search_from = end_idx + 1
                continue

            chunks.append(candidate)
            # Consume up to and including the whitespace right after the terminator.
            rest = self._buf[end_idx + 1 :].lstrip()
            self._buf = rest
            search_from = 0

        # 2. If the remaining pending chunk is too long, split at the last , ; : followed by space.
        while len(self._buf.strip()) > self._max_chars:
            split_idx = self._find_clause_split(self._buf)
            if split_idx is None:
                break
            candidate = self._buf[: split_idx + 1].strip()
            chunks.append(candidate)
            self._buf = self._buf[split_idx + 1 :].lstrip()

        return chunks

    def flush(self) -> str | None:
        """Return any remaining buffered text (if at least min_non_space chars) and reset."""
        remainder = self._buf.strip()
        self._buf = ""
        if _non_space_len(remainder) < self._min_non_space:
            return None
        return remainder

    def _find_clause_split(self, text: str) -> int | None:
        matches = list(_CLAUSE_BREAK_RE.finditer(text))
        candidates = [m for m in reversed(matches) if m.start() < self._max_chars]
        candidates.extend(m for m in reversed(matches) if m.start() >= self._max_chars)
        for match in candidates:
            idx = match.start()
            if _non_space_len(text[: idx + 1].strip()) >= self._min_non_space:
                return idx
        return None
