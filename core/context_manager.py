"""Sliding dialogue context window (last 5-8 lines) and per-game glossary loader."""
from __future__ import annotations

import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROFILES_DIR = Path("config/profiles")
DEFAULT_WINDOW_SIZE = 6
MIN_WINDOW_SIZE = 5
MAX_WINDOW_SIZE = 8


@dataclass(frozen=True)
class DialogueTurn:
    source: str
    target: str


LANGUAGE_NAMES_TR: dict[str, str] = {
    "en": "İngilizce",
    "en-us": "İngilizce",
    "en-gb": "İngilizce",
    "ja": "Japonca",
    "ja-jp": "Japonca",
    "de": "Almanca",
    "de-de": "Almanca",
    "fr": "Fransızca",
    "fr-fr": "Fransızca",
    "es": "İspanyolca",
    "es-es": "İspanyolca",
    "ru": "Rusça",
    "ru-ru": "Rusça",
    "ko": "Korece",
    "ko-kr": "Korece",
    "zh": "Çince",
    "tr": "Türkçe",
    "tr-tr": "Türkçe",
}


class ContextManager:
    """Maintains a sliding window of recent subtitle turns and a game-specific term glossary."""

    def __init__(
        self,
        game_profile: str = "default",
        window_size: int = DEFAULT_WINDOW_SIZE,
        profiles_dir: Path = PROFILES_DIR,
        initial_glossary: dict[str, str] | None = None,
        source_lang: str = "en-US",
        target_lang: str = "tr",
    ) -> None:
        if not MIN_WINDOW_SIZE <= window_size <= MAX_WINDOW_SIZE:
            window_size = max(MIN_WINDOW_SIZE, min(MAX_WINDOW_SIZE, window_size))
        self.game_profile = game_profile
        self.window_size = window_size
        self.source_lang = source_lang
        self.target_lang = target_lang
        self._profiles_dir = profiles_dir
        self._history: deque[DialogueTurn] = deque(maxlen=window_size)
        self._glossary: dict[str, str] = {}
        self._load_profile_glossary()
        if initial_glossary:
            for src, tgt in initial_glossary.items():
                self.add_glossary_term(src, tgt)

    @property
    def glossary(self) -> dict[str, str]:
        return dict(self._glossary)

    @property
    def history(self) -> list[DialogueTurn]:
        return list(self._history)

    def _load_profile_glossary(self) -> None:
        profile_path = self._profiles_dir / f"{self.game_profile}.json"
        if not profile_path.is_file():
            return
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not load profile glossary %s: %s", profile_path, exc)
            return
        if not isinstance(data, dict):
            return
        raw_glossary = data.get("glossary", data)
        if isinstance(raw_glossary, dict):
            for src, tgt in raw_glossary.items():
                if isinstance(src, str) and isinstance(tgt, str):
                    self.add_glossary_term(src, tgt)

    def add_glossary_term(self, source_term: str, target_term: str) -> None:
        src = source_term.strip()
        tgt = target_term.strip()
        if src and tgt:
            self._glossary[src] = tgt

    def record_turn(self, source: str, target: str) -> None:
        src = source.strip()
        tgt = target.strip()
        if not src or not tgt:
            return
        if self._history and self._history[-1].source == src:
            self._history[-1] = DialogueTurn(src, tgt)
        else:
            self._history.append(DialogueTurn(src, tgt))

    def clear_history(self) -> None:
        self._history.clear()

    def matching_glossary_terms(self, source_text: str) -> dict[str, str]:
        """Return only the glossary entries that appear in source_text (case-insensitive word match)."""
        if not self._glossary or not source_text:
            return {}
        matched: dict[str, str] = {}
        for src_term, tgt_term in self._glossary.items():
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(src_term)}(?![A-Za-z0-9_])"
            if re.search(pattern, source_text, flags=re.IGNORECASE):
                matched[src_term] = tgt_term
        return matched

    def has_glossary_term(self, source_text: str) -> bool:
        return bool(self.matching_glossary_terms(source_text))

    def reload_glossary(self, game_profile: str | None = None) -> None:
        if game_profile is not None:
            self.game_profile = game_profile
        self._glossary.clear()
        self._load_profile_glossary()

    def format_system_prompt(self, source_text: str) -> str:
        """Build a concise, deterministic system instruction including active glossary & recent lines."""
        src_label = LANGUAGE_NAMES_TR.get(self.source_lang.lower(), self.source_lang)
        tgt_label = LANGUAGE_NAMES_TR.get(self.target_lang.lower(), self.target_lang)
        parts = [
            "Sen profesyonel bir video oyunu altyazı çevirmenisin.",
            f"Verilen {src_label} oyun altyazısını doğal, akıcı ve bağlama uygun şekilde {tgt_label} diline çevir.",
            "Yalnızca çeviri metnini döndür; açıklama, tırnak işareti veya 'İşte çeviri:' gibi ifadeler ekleme.",
        ]
        matched_glossary = self.matching_glossary_terms(source_text)
        if matched_glossary:
            terms_str = ", ".join(f'"{k}" -> "{v}"' for k, v in matched_glossary.items())
            parts.append(f"Zorunlu Terim Sözlüğü (Glossary): {terms_str}.")
        if self._history:
            ctx_lines = [f"- {t.source} => {t.target}" for t in self._history]
            parts.append("Önceki Replikler (Bağlam):\n" + "\n".join(ctx_lines))
        return "\n".join(parts)
