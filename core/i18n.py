"""Lightweight JSON-based i18n manager with automatic system locale detection and live listeners."""
from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QLocale

logger = logging.getLogger(__name__)

SUPPORTED_UI_LANGUAGES = ("en", "tr")
UI_LANGUAGE_OPTIONS = ("auto", "en", "tr")


def resolve_locales_dir() -> Path:
    """Resolve config/locales for both source checkouts and PyInstaller single-file builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "config" / "locales"
        if bundled.is_dir():
            return bundled
    local = Path("config/locales")
    if local.is_dir():
        return local
    return Path(__file__).resolve().parent.parent / "config" / "locales"


def detect_system_language(system_locale_name: str | None = None) -> str:
    """Return 'tr' if the OS locale starts with 'tr', otherwise 'en'."""
    raw_name = system_locale_name if system_locale_name is not None else QLocale.system().name()
    normalized = (raw_name or "").strip().lower()
    return "tr" if normalized.startswith("tr") else "en"


def resolve_ui_language(
    preference: str | None = "auto",
    *,
    system_locale_name: str | None = None,
) -> str:
    """Resolve user preference ('auto' | 'en' | 'tr') into an active locale code ('en' | 'tr')."""
    pref = (preference or "auto").strip().lower()
    if pref in SUPPORTED_UI_LANGUAGES:
        return pref
    return detect_system_language(system_locale_name)


class I18nManager:
    """In-memory JSON translation catalog with fallback to English and change callbacks."""

    def __init__(self, locales_dir: Path | None = None) -> None:
        self._locales_dir = locales_dir or resolve_locales_dir()
        self._catalogs: dict[str, dict[str, str]] = {}
        self._preference = "auto"
        self._active_lang = "en"
        self._listeners: list[Callable[[str], None]] = []
        self._load_catalogs()
        self.set_language("auto")

    def _load_catalogs(self) -> None:
        for lang in SUPPORTED_UI_LANGUAGES:
            file_path = self._locales_dir / f"{lang}.json"
            if not file_path.is_file():
                logger.warning("Locale file missing: %s", file_path)
                self._catalogs[lang] = {}
                continue
            try:
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._catalogs[lang] = {
                        str(k): str(v) for k, v in raw.items() if isinstance(k, str)
                    }
                else:
                    self._catalogs[lang] = {}
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse locale file %s: %s", file_path, exc)
                self._catalogs[lang] = {}

    @property
    def preference(self) -> str:
        return self._preference

    @property
    def language(self) -> str:
        return self._active_lang

    def set_language(
        self,
        preference: str | None,
        *,
        system_locale_name: str | None = None,
    ) -> str:
        """Set preferred language ('auto', 'en', 'tr') and notify subscribed UI listeners."""
        pref = (preference or "auto").strip().lower()
        if pref not in UI_LANGUAGE_OPTIONS:
            pref = "auto"
        resolved = resolve_ui_language(pref, system_locale_name=system_locale_name)
        changed = (resolved != self._active_lang) or (pref != self._preference)
        self._preference = pref
        self._active_lang = resolved
        if changed:
            for callback in list(self._listeners):
                try:
                    callback(self._active_lang)
                except Exception as exc:
                    logger.debug("i18n listener error: %s", exc)
        return self._active_lang

    def translate(self, key: str, **kwargs: object) -> str:
        active_dict = self._catalogs.get(self._active_lang, {})
        fallback_dict = self._catalogs.get("en", {})
        template = active_dict.get(key) or fallback_dict.get(key) or key
        if kwargs:
            try:
                return template.format(**kwargs)
            except (KeyError, ValueError):
                return template
        return template

    def subscribe(self, callback: Callable[[str], None]) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[str], None]) -> None:
        if callback in self._listeners:
            self._listeners.remove(callback)


_MANAGER = I18nManager()


def get_i18n() -> I18nManager:
    return _MANAGER


def set_language(preference: str | None, *, system_locale_name: str | None = None) -> str:
    return _MANAGER.set_language(preference, system_locale_name=system_locale_name)


def get_language() -> str:
    return _MANAGER.language


def t(key: str, **kwargs: object) -> str:
    return _MANAGER.translate(key, **kwargs)
