"""Bounded JSONL session trace logger and F10 instant error bookmarking."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

from core.context_manager import DialogueTurn

logger = logging.getLogger(__name__)

DEFAULT_LOGS_DIR = Path("logs")
DEFAULT_SESSION_TRACE_PATH = DEFAULT_LOGS_DIR / "session_trace.jsonl"
DEFAULT_BOOKMARKS_PATH = DEFAULT_LOGS_DIR / "bookmarked_errors.jsonl"
DEFAULT_MAX_TRACE_BYTES = 5 * 1024 * 1024  # 5 MB rotating cap


class SessionTraceLogger:
    """Thread-safe size-capped JSONL trace recorder and F10 error bookmarker.

    Never records API keys, tokens, or endpoint secrets—only OCR/translation diagnostics.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        trace_path: Path = DEFAULT_SESSION_TRACE_PATH,
        bookmarks_path: Path = DEFAULT_BOOKMARKS_PATH,
        max_bytes: int = DEFAULT_MAX_TRACE_BYTES,
    ) -> None:
        self._enabled = bool(enabled)
        self._trace_path = trace_path
        self._bookmarks_path = bookmarks_path
        self._max_bytes = max(4096, int(max_bytes))
        self._lock = threading.Lock()
        self._last_snapshot: dict[str, object] | None = None
        self._last_garbage_raw: str = ""

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = bool(value)

    @property
    def trace_path(self) -> Path:
        return self._trace_path

    @property
    def bookmarks_path(self) -> Path:
        return self._bookmarks_path

    @property
    def logs_dir(self) -> Path:
        return self._trace_path.parent

    @property
    def last_snapshot(self) -> dict[str, object] | None:
        with self._lock:
            return dict(self._last_snapshot) if self._last_snapshot is not None else None

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().astimezone().isoformat(timespec="milliseconds")

    def _build_record(
        self,
        *,
        event: str,
        subtitle_mode: str,
        color_mode: str,
        temporal_stabilization: bool,
        ocr_raw: str = "",
        ocr_clean: str = "",
        source: str = "",
        provider: str = "",
        model: str = "",
        latency_ms: float = 0.0,
        translation: str = "",
        error_detail: str = "",
    ) -> dict[str, object]:
        return {
            "timestamp": self._now_iso(),
            "event": event,
            "subtitle_mode": subtitle_mode,
            "color_mode": color_mode,
            "temporal_stabilization": bool(temporal_stabilization),
            "ocr_raw": ocr_raw,
            "ocr_clean": ocr_clean,
            "source": source,
            "provider": provider,
            "model": model,
            "latency_ms": round(float(latency_ms), 2),
            "translation": translation,
            "error_detail": error_detail,
        }

    def record_event(
        self,
        *,
        event: str,
        subtitle_mode: str,
        color_mode: str,
        temporal_stabilization: bool,
        ocr_raw: str = "",
        ocr_clean: str = "",
        source: str = "",
        provider: str = "",
        model: str = "",
        latency_ms: float = 0.0,
        translation: str = "",
        error_detail: str = "",
    ) -> dict[str, object] | None:
        """Record a translation, error, or ocr_garbage event and update the F10 snapshot."""
        with self._lock:
            if event == "ocr_garbage":
                if not ocr_raw or ocr_raw == self._last_garbage_raw:
                    return None
                self._last_garbage_raw = ocr_raw
            else:
                self._last_garbage_raw = ""

            record = self._build_record(
                event=event,
                subtitle_mode=subtitle_mode,
                color_mode=color_mode,
                temporal_stabilization=temporal_stabilization,
                ocr_raw=ocr_raw,
                ocr_clean=ocr_clean,
                source=source,
                provider=provider,
                model=model,
                latency_ms=latency_ms,
                translation=translation,
                error_detail=error_detail,
            )
            self._last_snapshot = dict(record)
            if self._enabled:
                self._append_jsonl_unlocked(self._trace_path, record)
            return record

    def bookmark_last_event(
        self,
        *,
        context_turns: list[DialogueTurn] | None = None,
        fallback_mode: str = "game",
        fallback_color_mode: str = "gray",
        fallback_temporal_stab: bool = False,
        fallback_ocr_raw: str = "",
        fallback_ocr_clean: str = "",
    ) -> dict[str, object]:
        """Write an F10 bookmark snapshot with the last 2 rolling context lines to bookmarked_errors.jsonl."""
        recent_ctx = [
            {"source": turn.source, "target": turn.target}
            for turn in (context_turns or [])[-2:]
        ]
        with self._lock:
            if self._last_snapshot is not None:
                bookmark = dict(self._last_snapshot)
                bookmark["timestamp"] = self._now_iso()
                bookmark["event"] = "bookmark"
            else:
                bookmark = self._build_record(
                    event="bookmark",
                    subtitle_mode=fallback_mode,
                    color_mode=fallback_color_mode,
                    temporal_stabilization=fallback_temporal_stab,
                    ocr_raw=fallback_ocr_raw,
                    ocr_clean=fallback_ocr_clean,
                )
            bookmark["recent_context"] = recent_ctx

            self._append_jsonl_unlocked(self._bookmarks_path, bookmark)
            if self._enabled:
                self._append_jsonl_unlocked(self._trace_path, bookmark)
            return bookmark

    def _append_jsonl_unlocked(self, path: Path, payload: dict[str, object]) -> None:
        line_bytes = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file():
                current_size = path.stat().st_size
                if current_size + len(line_bytes) > self._max_bytes:
                    backup_path = path.with_suffix(path.suffix + ".1")
                    os.replace(path, backup_path)
            with path.open("ab") as handle:
                handle.write(line_bytes)
        except OSError as exc:
            logger.warning("Failed to write trace log %s: %s", path, exc)
