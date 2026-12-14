"""Typewriter-effect state machine: Idle -> Typing -> Stable, with an empty-screen grace period."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

DEFAULT_STABLE_MS = 200
DEFAULT_GRACE_MS = 350
SAME_TEXT_RATIO = 95.0
UNRELATED_TEXT_RATIO = 30.0
EARLY_COMMIT_MIN_EXTENSIONS = 3

_SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’)\]]))\s+")
_ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "e.g.", "i.e."})
_OCR_CONFUSABLES = str.maketrans({"|": "l", "1": "l", "i": "l", "!": "l", "0": "o", "5": "s", "’": "'", "‘": "'", "“": '"', "”": '"'})


def split_sentences(text: str) -> list[str]:
    parts = [part for part in _SENTENCE_BREAK.split(text.strip()) if part]
    sentences: list[str] = []
    for part in parts:
        if sentences and sentences[-1].rsplit(" ", 1)[-1].lower() in _ABBREVIATIONS:
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def _comparison_key(text: str) -> str:
    """Fold case and common OCR glyph confusions so they do not count as real changes."""
    return text.lower().translate(_OCR_CONFUSABLES).replace("rn", "m").replace("vv", "w")


def is_same_text(a: str, b: str, min_ratio: float = SAME_TEXT_RATIO) -> bool:
    """Equal, or differing only by OCR flicker (a single edit or >= min_ratio similarity)."""
    if a == b:
        return True
    a, b = _comparison_key(a), _comparison_key(b)
    return Levenshtein.distance(a, b, score_cutoff=1) <= 1 or fuzz.ratio(a, b) >= min_ratio


class DebounceState(str, Enum):
    IDLE = "idle"
    TYPING = "typing"
    STABLE = "stable"


@dataclass(frozen=True)
class SegmentReady:
    """New, not yet emitted sentence(s) of the current subtitle line, ready for translation."""

    text: str
    full_text: str
    line_id: int
    early: bool


@dataclass(frozen=True)
class LineInterrupted:
    """An unrelated line replaced a line that already produced segments; cancel its pending work."""

    line_id: int


@dataclass(frozen=True)
class ScreenCleared:
    """The subtitle area stayed empty past the grace period; hide the overlay."""

    line_id: int


DebounceEvent = SegmentReady | LineInterrupted | ScreenCleared


@dataclass(frozen=True)
class DebounceConfig:
    stable_ms: int = DEFAULT_STABLE_MS
    grace_ms: int = DEFAULT_GRACE_MS
    same_ratio: float = SAME_TEXT_RATIO
    unrelated_ratio: float = UNRELATED_TEXT_RATIO
    early_commit: bool = True

    def __post_init__(self) -> None:
        if self.stable_ms <= 0 or self.grace_ms <= 0:
            raise ValueError("stable_ms and grace_ms must be positive.")


class SubtitleDebouncer:
    """Feed OCR results with `update()` and call `tick()` on frames without visual change.

    Times are in seconds from a monotonic clock. Not thread-safe.
    """

    def __init__(self, config: DebounceConfig | None = None) -> None:
        self._cfg = config or DebounceConfig()
        self._stable_s = self._cfg.stable_ms / 1000
        self._grace_s = self._cfg.grace_ms / 1000
        self._state = DebounceState.IDLE
        self._candidate = ""
        self._last_change = 0.0
        self._empty_since: float | None = None
        self._emitted: list[str] = []
        self._extension_steps = 0
        self._line_id = 0

    @property
    def state(self) -> DebounceState:
        return self._state

    def reset(self) -> None:
        """Reset debouncer state when capture/translation is paused or restarted."""
        self._state = DebounceState.IDLE
        self._candidate = ""
        self._emitted = []
        self._empty_since = None
        self._extension_steps = 0

    def update(self, text: str, now: float) -> list[DebounceEvent]:
        text = text.strip()
        if not text:
            if self._state is not DebounceState.IDLE and self._empty_since is None:
                self._empty_since = now
            return self.tick(now)

        self._empty_since = None
        if self._state is DebounceState.IDLE:
            return self._start_line(text, now)
        if self._is_extension(text):
            return self._on_change(text, now, extension=True)
        if self._same(text, self._candidate):
            return self.tick(now)
        if fuzz.ratio(text, self._candidate) < self._cfg.unrelated_ratio:
            return self._interrupt() + self._start_line(text, now)
        return self._on_change(text, now, extension=False)

    def tick(self, now: float) -> list[DebounceEvent]:
        events: list[DebounceEvent] = []
        if self._state is DebounceState.TYPING and now - self._last_change >= self._stable_s:
            self._state = DebounceState.STABLE
            events += self._emit(early=False)
        if self._empty_since is not None and now - self._empty_since >= self._grace_s:
            events += self._clear()
        return events

    def _same(self, a: str, b: str) -> bool:
        return is_same_text(a, b, self._cfg.same_ratio)

    def _is_extension(self, text: str) -> bool:
        base = self._candidate
        return bool(base) and len(text) > len(base) and self._same(text[: len(base)], base)

    def _start_line(self, text: str, now: float) -> list[DebounceEvent]:
        self._line_id += 1
        self._emitted = []
        self._extension_steps = 0
        self._candidate = text
        self._last_change = now
        self._state = DebounceState.TYPING
        return []

    def _on_change(self, text: str, now: float, extension: bool) -> list[DebounceEvent]:
        self._candidate = text
        self._last_change = now
        self._state = DebounceState.TYPING
        if not extension:
            return []
        self._extension_steps += 1
        if self._cfg.early_commit and self._extension_steps >= EARLY_COMMIT_MIN_EXTENSIONS:
            return self._emit(early=True)
        return []

    def _emit(self, early: bool) -> list[DebounceEvent]:
        sentences = split_sentences(self._candidate)
        targets = sentences[:-1] if early else sentences
        first_new = len(targets)
        for index, sentence in enumerate(targets):
            if index >= len(self._emitted) or not self._same(sentence, self._emitted[index]):
                first_new = index
                break
        if first_new >= len(targets):
            return []
        self._emitted = list(targets)
        return [SegmentReady(" ".join(targets[first_new:]), self._candidate, self._line_id, early)]

    def _interrupt(self) -> list[DebounceEvent]:
        return [LineInterrupted(self._line_id)] if self._emitted else []

    def _clear(self) -> list[DebounceEvent]:
        self._state = DebounceState.IDLE
        self._candidate = ""
        self._emitted = []
        self._empty_since = None
        return [ScreenCleared(self._line_id)]
