"""Content-aware subtitle debouncer: Game/Typewriter mode vs. Video/Movie instant-cut mode."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

DEFAULT_STABLE_MS = 200
DEFAULT_GRACE_MS = 350
DEFAULT_VIDEO_CONFIRM_MS = 95
DEFAULT_VIDEO_GRACE_MS = 95
DEFAULT_VIDEO_CONFIRM_FRAMES = 2
SAME_TEXT_RATIO = 95.0
UNRELATED_TEXT_RATIO = 30.0
EARLY_COMMIT_MIN_EXTENSIONS = 3

_SENTENCE_BREAK = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’)\]]))\s+")
_ABBREVIATIONS = frozenset({"mr.", "mrs.", "ms.", "dr.", "st.", "jr.", "sr.", "vs.", "e.g.", "i.e."})
_OCR_CONFUSABLES = str.maketrans({
    "|": "l", "1": "l", "i": "l", "!": "l", "0": "o", "5": "s",
    "’": "'", "‘": "'", "“": '"', "”": '"',
})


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


class SubtitleMode(str, Enum):
    GAME = "game"    # Waits for typewriter growth, applies early-sentence split & 350ms grace
    VIDEO = "video"  # Fast 2-frame / ~95ms anti-flicker confirm, instant cuts & fast clear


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
    mode: SubtitleMode = SubtitleMode.GAME
    stable_ms: int = DEFAULT_STABLE_MS
    grace_ms: int = DEFAULT_GRACE_MS
    video_confirm_ms: int = DEFAULT_VIDEO_CONFIRM_MS
    video_grace_ms: int = DEFAULT_VIDEO_GRACE_MS
    video_confirm_frames: int = DEFAULT_VIDEO_CONFIRM_FRAMES
    same_ratio: float = SAME_TEXT_RATIO
    unrelated_ratio: float = UNRELATED_TEXT_RATIO
    early_commit: bool = True

    def __post_init__(self) -> None:
        if self.stable_ms <= 0 or self.grace_ms <= 0:
            raise ValueError("stable_ms and grace_ms must be positive.")
        if self.video_confirm_ms <= 0 or self.video_grace_ms <= 0 or self.video_confirm_frames < 1:
            raise ValueError("video debounce thresholds must be positive.")


class SubtitleDebouncer:
    """Feed OCR results with `update()` and call `tick()` on frames without visual change.

    Supports live switching between `SubtitleMode.GAME` (typewriter dialogue) and
    `SubtitleMode.VIDEO` (instant movie/stream captions with 1-frame flicker rejection).
    Times are in seconds from a monotonic clock. Not thread-safe.
    """

    def __init__(self, config: DebounceConfig | None = None) -> None:
        self._cfg = config or DebounceConfig()
        self._stable_s = self._cfg.stable_ms / 1000.0
        self._grace_s = self._cfg.grace_ms / 1000.0
        self._video_confirm_s = self._cfg.video_confirm_ms / 1000.0
        self._video_grace_s = self._cfg.video_grace_ms / 1000.0

        self._state = DebounceState.IDLE
        self._candidate = ""
        self._last_change = 0.0
        self._empty_since: float | None = None
        self._empty_hits = 0
        self._emitted: list[str] = []
        self._extension_steps = 0
        self._line_id = 0

        # Video-mode fast 2-frame / ~95ms confirmation buffer (filters 1-frame OCR noise)
        self._video_pending_text = ""
        self._video_pending_since: float | None = None
        self._video_pending_hits = 0

    @property
    def state(self) -> DebounceState:
        return self._state

    @property
    def display_state(self) -> str:
        """Human-readable diagnostic state label for live OCR preview."""
        if self._cfg.mode is SubtitleMode.VIDEO and self._video_pending_text:
            return "VIDEO_CONFIRM"
        return self._state.value.upper()

    @property
    def mode(self) -> SubtitleMode:
        return self._cfg.mode

    def set_mode(self, mode: SubtitleMode | str) -> None:
        """Hot-switch between 'game' and 'video' debounce profiles without restarting."""
        resolved = SubtitleMode(mode)
        if resolved is self._cfg.mode:
            return
        self._cfg = replace(self._cfg, mode=resolved)
        self.reset()

    def reset(self) -> None:
        """Reset debouncer state when capture/translation is paused, restarted, or mode-switched."""
        self._state = DebounceState.IDLE
        self._candidate = ""
        self._emitted = []
        self._empty_since = None
        self._empty_hits = 0
        self._extension_steps = 0
        self._reset_video_pending()

    def _reset_video_pending(self) -> None:
        self._video_pending_text = ""
        self._video_pending_since = None
        self._video_pending_hits = 0

    def update(self, text: str, now: float) -> list[DebounceEvent]:
        if self._cfg.mode is SubtitleMode.VIDEO:
            return self._update_video(text, now)
        return self._update_game(text, now)

    def tick(self, now: float) -> list[DebounceEvent]:
        if self._cfg.mode is SubtitleMode.VIDEO:
            return self._tick_video(now)
        return self._tick_game(now)

    # ------------------------------------------------------------------ Game / Typewriter Mode

    def _update_game(self, text: str, now: float) -> list[DebounceEvent]:
        text = text.strip()
        if not text:
            if self._state is not DebounceState.IDLE and self._empty_since is None:
                self._empty_since = now
            return self._tick_game(now)

        self._empty_since = None
        if self._state is DebounceState.IDLE:
            return self._start_line(text, now)
        if self._is_extension(text):
            return self._on_change(text, now, extension=True)
        if self._same(text, self._candidate):
            return self._tick_game(now)
        if fuzz.ratio(text, self._candidate) < self._cfg.unrelated_ratio:
            return self._interrupt() + self._start_line(text, now)
        return self._on_change(text, now, extension=False)

    def _tick_game(self, now: float) -> list[DebounceEvent]:
        events: list[DebounceEvent] = []
        if self._state is DebounceState.TYPING and now - self._last_change >= self._stable_s:
            self._state = DebounceState.STABLE
            events += self._emit(early=False)
        if self._empty_since is not None and now - self._empty_since >= self._grace_s:
            events += self._clear()
        return events

    # ------------------------------------------------------------------ Video / Instant Mode

    def _update_video(self, text: str, now: float) -> list[DebounceEvent]:
        text = text.strip()
        if not text:
            # Drop any unconfirmed 1-frame OCR noise flash immediately
            self._reset_video_pending()
            if self._state is DebounceState.IDLE:
                return []
            if self._empty_since is None:
                self._empty_since = now
                self._empty_hits = 1
            else:
                self._empty_hits += 1
            if self._empty_hits >= self._cfg.video_confirm_frames or (
                now - self._empty_since >= self._video_grace_s
            ):
                return self._clear()
            return []

        self._empty_since = None
        self._empty_hits = 0

        # Still showing the already-committed subtitle line -> ignore 1-frame glitch history
        if self._state is DebounceState.STABLE and self._same(text, self._candidate):
            self._reset_video_pending()
            return []

        # Matching the staged new subtitle candidate -> confirm immediately on 2nd frame or elapsed window
        if self._video_pending_text and self._same(text, self._video_pending_text):
            self._video_pending_text = text
            self._video_pending_hits += 1
            assert self._video_pending_since is not None
            if self._video_pending_hits >= self._cfg.video_confirm_frames or (
                now - self._video_pending_since >= self._video_confirm_s
            ):
                return self._commit_video_pending()
            return []

        # Brand-new subtitle line (instant cut, regardless of similarity to previous line): stage frame 1
        self._video_pending_text = text
        self._video_pending_since = now
        self._video_pending_hits = 1
        if self._cfg.video_confirm_frames <= 1:
            return self._commit_video_pending()
        return []

    def _tick_video(self, now: float) -> list[DebounceEvent]:
        events: list[DebounceEvent] = []
        if (
            self._video_pending_text
            and self._video_pending_since is not None
            and (now - self._video_pending_since) >= self._video_confirm_s
        ):
            events += self._commit_video_pending()
        if self._empty_since is not None and (now - self._empty_since) >= self._video_grace_s:
            events += self._clear()
        return events

    def _commit_video_pending(self) -> list[DebounceEvent]:
        committed = self._video_pending_text
        self._reset_video_pending()
        if not committed:
            return []
        events: list[DebounceEvent] = []
        if self._emitted:
            events.append(LineInterrupted(self._line_id))
        self._line_id += 1
        self._candidate = committed
        self._emitted = [committed]
        self._extension_steps = 0
        self._state = DebounceState.STABLE
        events.append(SegmentReady(committed, committed, self._line_id, early=False))
        return events

    # ------------------------------------------------------------------ Shared helpers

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
        self._empty_hits = 0
        self._reset_video_pending()
        return [ScreenCleared(self._line_id)]
