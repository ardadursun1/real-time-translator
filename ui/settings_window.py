"""Settings & Control Window, Game Profile & Glossary editor, and System Tray controller (PySide6)."""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QRect, Qt, QUrl, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.context_manager import DEFAULT_WINDOW_SIZE, PROFILES_DIR
from core.debounce import SubtitleMode
from core.i18n import UI_LANGUAGE_OPTIONS, get_i18n, set_language, t
from core.ocr import available_languages, is_rapidocr_available
from core.preprocess import ColorMode
from core.router import RoutingStrategy, _is_safe_endpoint_url
from core.session_trace import DEFAULT_LOGS_DIR
from core.zero_cost_filter import DEFAULT_PROFILE
from providers.ollama_provider import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    fetch_ollama_models_sync,
    normalize_ollama_keep_alive,
)
from providers.openai_provider import NVIDIA_NIM_BASE_URL, OPENAI_DEFAULT_BASE_URL
from ui.overlay import OverlayStyle
from ui.region_selector import DEFAULT_SETTINGS_PATH

logger = logging.getLogger(__name__)

_PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def default_providers_config() -> dict[str, dict]:
    return {
        "nvidia_nim": {
            "api_key": "",
            "base_url": os.getenv("NVIDIA_NIM_BASE_URL", NVIDIA_NIM_BASE_URL).strip() or NVIDIA_NIM_BASE_URL,
            "fast_model": os.getenv("NVIDIA_NIM_FAST_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b").strip(),
            "model": os.getenv("NVIDIA_NIM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b").strip(),
        },
        "gemini": {
            "api_key": "",
            "model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip() or "gemini-2.0-flash",
        },
        "claude": {
            "api_key": "",
            "model": os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-latest").strip() or "claude-3-5-haiku-latest",
        },
        "openai": {
            "api_key": "",
            "base_url": os.getenv("OPENAI_BASE_URL", OPENAI_DEFAULT_BASE_URL).strip() or OPENAI_DEFAULT_BASE_URL,
            "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        },
        "deepl": {
            "api_key": "",
        },
        "ollama": {
            "enabled": os.getenv("OLLAMA_ENABLED", "").strip().lower() in ("1", "true", "yes"),
            "base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip() or "http://127.0.0.1:11434",
            "model": os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip() or "llama3.1:8b",
            "stream": os.getenv("OLLAMA_STREAM", "true").strip().lower() not in ("0", "false", "no"),
            "keep_alive": normalize_ollama_keep_alive(
                os.getenv("OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE)
            ),
        },
    }


def sanitize_providers_config(raw_providers: dict[str, dict] | None) -> dict[str, dict]:
    """Strip whitespace from all API keys, URLs, and model names while keeping defaults intact."""
    merged = default_providers_config()
    if not isinstance(raw_providers, dict):
        return merged
    for sec_name, defaults in merged.items():
        user_sec = raw_providers.get(sec_name)
        if not isinstance(user_sec, dict):
            continue
        for key, default_val in list(defaults.items()):
            if key not in user_sec or user_sec[key] is None:
                continue
            if isinstance(default_val, bool):
                defaults[key] = bool(user_sec[key])
            else:
                val_str = str(user_sec[key]).strip()
                if key == "api_key":
                    # Keep empty string when blank so .env fallback is never clobbered
                    defaults[key] = val_str
                elif sec_name == "ollama" and key == "keep_alive":
                    defaults[key] = normalize_ollama_keep_alive(val_str)
                elif val_str:
                    defaults[key] = val_str
    return merged


@dataclass
class AppSettings:
    ui_language: str = "auto"
    source_lang: str = "en-US"
    target_lang: str = "tr"
    subtitle_mode: str = SubtitleMode.GAME.value
    ocr_engine: str = "winrt"
    color_mode: str = ColorMode.GRAY.value
    temporal_stabilization: bool = False
    ocr_debug_preview: bool = False
    session_trace_enabled: bool = True
    overlay_style: str = OverlayStyle.BAND.value
    font_size: int = 20
    fps: int = 12
    strategy: str = RoutingStrategy.PROGRESSIVE.value
    context_window: int = DEFAULT_WINDOW_SIZE
    active_profile: str = DEFAULT_PROFILE
    providers: dict[str, dict] = field(default_factory=default_providers_config)


def validate_profile_name(name: str) -> str:
    """Validate game profile identifier and block path traversal characters."""
    cleaned = name.strip()
    if not _PROFILE_NAME_RE.match(cleaned):
        raise ValueError(t("err.profile_name_invalid"))
    return cleaned


def list_game_profiles(profiles_dir: Path = PROFILES_DIR) -> list[str]:
    names = {DEFAULT_PROFILE}
    if profiles_dir.is_dir():
        for file_path in profiles_dir.glob("*.json"):
            if _PROFILE_NAME_RE.match(file_path.stem):
                names.add(file_path.stem)
    ordered = sorted(n for n in names if n != DEFAULT_PROFILE)
    return [DEFAULT_PROFILE, *ordered]


def load_profile_glossary_dict(profile: str, profiles_dir: Path = PROFILES_DIR) -> dict[str, str]:
    safe_name = validate_profile_name(profile)
    profile_path = profiles_dir / f"{safe_name}.json"
    if not profile_path.is_file():
        return {}
    try:
        data = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read profile %s: %s", profile_path, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    raw_glossary = data.get("glossary", data)
    if not isinstance(raw_glossary, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw_glossary.items()
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip()
    }


def save_profile_glossary_dict(
    profile: str,
    glossary: dict[str, str],
    profiles_dir: Path = PROFILES_DIR,
) -> None:
    """Atomically write per-game glossary JSON into config/profiles/<profile>.json."""
    safe_name = validate_profile_name(profile)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    profile_path = profiles_dir / f"{safe_name}.json"

    existing: dict = {}
    if profile_path.is_file():
        try:
            loaded = json.loads(profile_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "glossary" in loaded:
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    existing["glossary"] = {
        k.strip(): v.strip() for k, v in glossary.items() if k.strip() and v.strip()
    }
    _atomic_write_json(profile_path, existing)


def delete_game_profile(profile: str, profiles_dir: Path = PROFILES_DIR) -> bool:
    safe_name = validate_profile_name(profile)
    if safe_name == DEFAULT_PROFILE:
        raise ValueError(t("dialog.default_cannot_delete"))
    profile_path = profiles_dir / f"{safe_name}.json"
    if profile_path.is_file():
        profile_path.unlink()
        return True
    return False


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".cfg_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp_name, path)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_app_settings(path: Path = DEFAULT_SETTINGS_PATH) -> AppSettings:
    """Load AppSettings from config/user_settings.json with .strip() sanitization."""
    settings = AppSettings()
    if not path.is_file():
        return settings
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not parse %s: %s", path, exc)
        return settings
    if not isinstance(raw, dict):
        return settings

    raw_ui_lang = str(raw.get("ui_language", "") or "").strip().lower()
    if raw_ui_lang in UI_LANGUAGE_OPTIONS:
        settings.ui_language = raw_ui_lang
    if isinstance(raw.get("source_lang"), str) and raw["source_lang"].strip():
        settings.source_lang = raw["source_lang"].strip()
    if isinstance(raw.get("target_lang"), str) and raw["target_lang"].strip():
        settings.target_lang = raw["target_lang"].strip()
    if isinstance(raw.get("subtitle_mode"), str) and raw["subtitle_mode"].strip() in {m.value for m in SubtitleMode}:
        settings.subtitle_mode = raw["subtitle_mode"].strip()
    if isinstance(raw.get("ocr_engine"), str) and raw["ocr_engine"].strip() in ("winrt", "rapidocr"):
        settings.ocr_engine = raw["ocr_engine"].strip()
    if isinstance(raw.get("color_mode"), str) and raw["color_mode"].strip() in {m.value for m in ColorMode}:
        settings.color_mode = raw["color_mode"].strip()
    if isinstance(raw.get("temporal_stabilization"), bool):
        settings.temporal_stabilization = raw["temporal_stabilization"]
    if isinstance(raw.get("ocr_debug_preview"), bool):
        settings.ocr_debug_preview = raw["ocr_debug_preview"]
    if isinstance(raw.get("session_trace_enabled"), bool):
        settings.session_trace_enabled = raw["session_trace_enabled"]
    if isinstance(raw.get("overlay_style"), str) and raw["overlay_style"].strip() in {s.value for s in OverlayStyle}:
        settings.overlay_style = raw["overlay_style"].strip()
    if isinstance(raw.get("font_size"), int):
        settings.font_size = max(12, min(48, raw["font_size"]))
    if isinstance(raw.get("fps"), int):
        settings.fps = max(1, min(30, raw["fps"]))
    if isinstance(raw.get("strategy"), str) and raw["strategy"].strip() in {s.value for s in RoutingStrategy}:
        settings.strategy = raw["strategy"].strip()
    if isinstance(raw.get("context_window"), int) and not isinstance(raw.get("context_window"), bool):
        settings.context_window = max(0, min(5, raw["context_window"]))
    if isinstance(raw.get("active_profile"), str):
        try:
            settings.active_profile = validate_profile_name(raw["active_profile"])
        except ValueError:
            settings.active_profile = DEFAULT_PROFILE

    if isinstance(raw.get("providers"), dict):
        settings.providers = sanitize_providers_config(raw["providers"])

    return settings


def save_app_settings(settings: AppSettings, path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Atomically save stripped AppSettings into config/user_settings.json without losing ROI regions."""
    existing: dict = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    clean_providers = sanitize_providers_config(settings.providers)
    settings.providers = clean_providers
    ui_lang = settings.ui_language.strip().lower()
    if ui_lang not in UI_LANGUAGE_OPTIONS:
        ui_lang = "auto"

    existing.update(
        {
            "ui_language": ui_lang,
            "source_lang": settings.source_lang.strip() or "en-US",
            "target_lang": settings.target_lang.strip() or "tr",
            "subtitle_mode": settings.subtitle_mode.strip() or SubtitleMode.GAME.value,
            "ocr_engine": settings.ocr_engine.strip() or "winrt",
            "color_mode": settings.color_mode.strip() or ColorMode.GRAY.value,
            "temporal_stabilization": bool(settings.temporal_stabilization),
            "ocr_debug_preview": bool(settings.ocr_debug_preview),
            "session_trace_enabled": bool(settings.session_trace_enabled),
            "overlay_style": settings.overlay_style.strip() or OverlayStyle.BAND.value,
            "font_size": int(settings.font_size),
            "fps": int(settings.fps),
            "strategy": settings.strategy.strip() or RoutingStrategy.PROGRESSIVE.value,
            "context_window": max(0, min(5, int(settings.context_window))),
            "active_profile": validate_profile_name(settings.active_profile),
            "providers": clean_providers,
        }
    )
    _atomic_write_json(path, existing)


def create_app_icon(size: int = 64) -> QIcon:
    """Render a crisp, high-DPI programmatic 'TR' badge icon for tray and window titlebar."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHints(
        QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
    )
    rect = QRect(2, 2, size - 4, size - 4)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(18, 110, 210))
    painter.drawRoundedRect(rect, size * 0.24, size * 0.24)

    font = QFont("Segoe UI", max(10, int(size * 0.36)), QFont.Weight.Black)
    painter.setFont(font)
    painter.setPen(QColor(255, 255, 255))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "TR")
    painter.end()
    return QIcon(pixmap)


class _SecretField(QWidget):
    """Password input paired with a localizable Show/Hide button."""

    def __init__(self, initial_value: str, env_var_hint: str) -> None:
        super().__init__()
        self._env_var_hint = env_var_hint
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.edit = QLineEdit(initial_value.strip())
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setFixedWidth(72)
        self.toggle_btn.toggled.connect(self._on_toggled)

        layout.addWidget(self.edit, 1)
        layout.addWidget(self.toggle_btn)
        self.retranslate()

    def _on_toggled(self, checked: bool) -> None:
        self.edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self.toggle_btn.setText(t("btn.hide") if checked else t("btn.show"))

    def retranslate(self) -> None:
        self.toggle_btn.setText(t("btn.hide") if self.toggle_btn.isChecked() else t("btn.show"))
        if os.getenv(self._env_var_hint, "").strip() and not self.edit.text().strip():
            self.edit.setPlaceholderText(t("placeholder.api_key_env", env=self._env_var_hint))
        else:
            self.edit.setPlaceholderText(t("placeholder.api_key_empty"))


class SettingsWindow(QWidget):
    """Standard top-level Windows Control & Settings window (Taskbar + Alt+Tab visible, X exits app)."""

    settings_saved = Signal(AppSettings)
    toggle_translation_requested = Signal()
    ocr_preview_toggled = Signal(bool)
    window_closed = Signal()
    _ollama_models_loaded = Signal(int, list)

    def __init__(
        self,
        settings: AppSettings,
        on_toggle_f9=None,
        translation_running: bool = False,
        settings_path: Path = DEFAULT_SETTINGS_PATH,
        profiles_dir: Path = PROFILES_DIR,
        logs_dir: Path = DEFAULT_LOGS_DIR,
        ollama_fetcher: Callable[[str], list[str]] = fetch_ollama_models_sync,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._on_toggle_f9 = on_toggle_f9
        self._translation_running = translation_running
        self._closing_emitted = False
        self._has_saved_feedback = False
        self._did_auto_ollama_probe = False
        self._ollama_probe_seq = 0
        self._settings_path = settings_path
        self._profiles_dir = profiles_dir
        self._logs_dir = logs_dir
        self._ollama_fetcher = ollama_fetcher
        self._secret_fields: list[_SecretField] = []
        self._i18n_Labels: list[tuple[QLabel, str]] = []
        self._ollama_models_loaded.connect(self._on_ollama_models_loaded)

        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowIcon(create_app_icon())
        self.setMinimumSize(690, 610)

        root = QVBoxLayout(self)

        # Top status & quick-control bar
        status_bar = QFrame()
        status_bar.setFrameShape(QFrame.Shape.StyledPanel)
        status_row = QHBoxLayout(status_bar)
        status_row.setContentsMargins(10, 6, 10, 6)

        self._status_label = QLabel()
        status_font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        self._status_label.setFont(status_font)
        status_row.addWidget(self._status_label, 1)

        self._save_feedback_label = QLabel("")
        self._save_feedback_label.setStyleSheet("color: #1b8a3d; font-weight: 600;")
        status_row.addWidget(self._save_feedback_label)
        root.addWidget(status_bar)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_general_tab(), "")
        self._tabs.addTab(self._build_providers_tab(), "")
        self._tabs.addTab(self._build_profiles_tab(), "")
        root.addWidget(self._tabs, 1)

        # Bottom control bar
        btn_row = QHBoxLayout()
        self._toggle_run_btn = QPushButton()
        self._toggle_run_btn.setMinimumWidth(175)
        self._toggle_run_btn.setMinimumHeight(32)
        self._toggle_run_btn.clicked.connect(self.toggle_translation_requested.emit)
        btn_row.addWidget(self._toggle_run_btn)

        self._f9_btn: QPushButton | None = None
        if self._on_toggle_f9 is not None:
            self._f9_btn = QPushButton()
            self._f9_btn.setMinimumHeight(32)
            self._f9_btn.clicked.connect(self._on_toggle_f9)
            btn_row.addWidget(self._f9_btn)

        btn_row.addStretch(1)

        self._save_btn = QPushButton()
        self._save_btn.setMinimumHeight(32)
        self._save_btn.setMinimumWidth(145)
        self._save_btn.setStyleSheet(
            "QPushButton { background-color: #126ed2; color: white; font-weight: bold; padding: 4px 14px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e5bb0; }"
        )
        self._save_btn.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(self._save_btn)
        root.addLayout(btn_row)

        self._populate_from_settings(settings)
        self.retranslate_ui()
        get_i18n().subscribe(self._on_language_changed)

    def _lbl(self, key: str) -> QLabel:
        label = QLabel(t(key))
        self._i18n_Labels.append((label, key))
        return label

    def _on_language_changed(self, _lang: str) -> None:
        self.retranslate_ui()

    @property
    def is_translation_running(self) -> bool:
        return self._translation_running

    def set_translation_running(self, running: bool) -> None:
        """Update button & status banner to match live pipeline running/paused state."""
        self._translation_running = running
        if running:
            self._status_label.setText(t("status.running"))
            self._status_label.setStyleSheet("color: #167c36;")
            self._toggle_run_btn.setText(t("btn.stop_translation"))
            self._toggle_run_btn.setStyleSheet(
                "QPushButton { background-color: #c93b2b; color: white; font-weight: bold; padding: 4px 12px; border-radius: 4px; }"
                "QPushButton:hover { background-color: #a82f21; }"
            )
        else:
            self._status_label.setText(t("status.paused"))
            self._status_label.setStyleSheet("color: #9e5400;")
            self._toggle_run_btn.setText(t("btn.start_translation"))
            self._toggle_run_btn.setStyleSheet(
                "QPushButton { background-color: #1b8a3d; color: white; font-weight: bold; padding: 4px 12px; border-radius: 4px; }"
                "QPushButton:hover { background-color: #146c2f; }"
            )

    def retranslate_ui(self) -> None:
        """Refresh every visible label, tab, combo option, and button in the active language."""
        self.setWindowTitle(t("app.window_title"))
        self._tabs.setTabText(0, t("tab.general"))
        self._tabs.setTabText(1, t("tab.providers"))
        self._tabs.setTabText(2, t("tab.profiles"))

        for label, key in self._i18n_Labels:
            label.setText(t(key))

        self._ocr_group.setTitle(t("group.lang_ocr"))
        self._routing_group.setTitle(t("group.routing_overlay"))
        self._tip_label.setText(t("tip.main"))

        # Update combo item texts without losing current selection
        self._update_combo_texts(
            self._ui_lang_combo,
            [
                ("auto", t("ui_lang.auto")),
                ("en", t("ui_lang.en")),
                ("tr", t("ui_lang.tr")),
            ],
        )
        self._update_combo_texts(
            self._subtitle_mode_combo,
            [
                (SubtitleMode.GAME.value, t("mode.game")),
                (SubtitleMode.VIDEO.value, t("mode.video")),
            ],
        )
        rapid_status = t("ocr.status_installed") if is_rapidocr_available() else t("ocr.status_missing")
        self._update_combo_texts(
            self._ocr_engine_combo,
            [
                ("winrt", t("ocr.winrt")),
                ("rapidocr", t("ocr.rapidocr", status=rapid_status)),
            ],
        )
        self._update_combo_texts(
            self._color_combo,
            [
                (ColorMode.GRAY.value, t("color.gray")),
                (ColorMode.BRIGHT.value, t("color.bright")),
                (ColorMode.WHITE.value, t("color.white")),
                (ColorMode.YELLOW.value, t("color.yellow")),
            ],
        )
        self._temporal_stab_chk.setText(t("chk.temporal_stab"))
        self._ocr_preview_chk.setText(t("chk.ocr_preview"))
        self._session_trace_chk.setText(t("chk.session_trace"))
        self._open_trace_btn.setText(t("btn.open_trace_logs"))
        self._update_combo_texts(
            self._strategy_combo,
            [
                (RoutingStrategy.PROGRESSIVE.value, t("strategy.progressive")),
                (RoutingStrategy.BOUNDED_WINDOW.value, t("strategy.bounded_window")),
                (RoutingStrategy.SMART_SINGLE.value, t("strategy.smart_single")),
            ],
        )
        self._context_window_spin.setSpecialValueText(t("spin.context_off"))
        self._context_window_spin.setSuffix(t("spin.context_suffix"))
        self._update_combo_texts(
            self._style_combo,
            [
                (OverlayStyle.BAND.value, t("style.band")),
                (OverlayStyle.OUTLINE.value, t("style.outline")),
            ],
        )

        self._nim_box.setTitle(t("group.nim"))
        self._gem_box.setTitle(t("group.gemini"))
        self._oai_box.setTitle(t("group.openai"))
        self._claude_box.setTitle(t("group.claude"))
        self._deepl_box.setTitle(t("group.deepl"))
        self._ollama_box.setTitle(t("group.ollama"))
        self._nim_fast_model_edit.setPlaceholderText(t("placeholder.nim_fast"))
        self._ollama_enabled_chk.setText(t("chk.ollama_enable"))
        self._ollama_stream_chk.setText(t("chk.ollama_stream"))
        self._ollama_refresh_btn.setText(t("btn.refresh_models"))
        self._ollama_refresh_btn.setToolTip(t("tooltip.refresh_models"))
        keep_alive_edit = self._ollama_keep_alive_combo.lineEdit()
        if keep_alive_edit is not None:
            keep_alive_edit.setPlaceholderText(t("placeholder.ollama_keep_alive"))
        for sf in self._secret_fields:
            sf.retranslate()

        self._new_profile_btn.setText(t("btn.new_profile"))
        self._del_profile_btn.setText(t("btn.delete_profile"))
        self._glossary_desc_label.setText(t("desc.glossary"))

        if self._f9_btn is not None:
            self._f9_btn.setText(t("btn.toggle_f9"))
        self._save_btn.setText(t("btn.save_apply"))
        if self._has_saved_feedback:
            self._save_feedback_label.setText(t("feedback.saved"))

        self.set_translation_running(self._translation_running)

    @staticmethod
    def _update_combo_texts(combo: QComboBox, pairs: list[tuple[str, str]]) -> None:
        combo.blockSignals(True)
        for code, text in pairs:
            idx = combo.findData(code)
            if idx >= 0:
                combo.setItemText(idx, text)
        combo.blockSignals(False)

    def present(self) -> None:
        """Show or restore the window from minimized/hidden state and bring to front."""
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._did_auto_ollama_probe:
            self._did_auto_ollama_probe = True
            if self._ollama_enabled_chk.isChecked():
                self.refresh_ollama_models()

    def set_ocr_preview_checked(self, checked: bool) -> None:
        """Sync OCR Debug Preview checkbox when the preview window is closed via X."""
        self._ocr_preview_chk.blockSignals(True)
        self._ocr_preview_chk.setChecked(bool(checked))
        self._ocr_preview_chk.blockSignals(False)

    def show_transient_feedback(self, message: str) -> None:
        """Show brief status feedback (e.g. F10 bookmark saved) in the top status bar."""
        self._has_saved_feedback = False
        self._save_feedback_label.setText(message)

    def refresh_ollama_models(self) -> None:
        """Query local Ollama /api/tags on a background thread without blocking Qt UI."""
        base_url = self._ollama_url_edit.text().strip() or DEFAULT_OLLAMA_BASE_URL
        self._ollama_probe_seq += 1
        req_id = self._ollama_probe_seq
        self._ollama_refresh_btn.setEnabled(False)

        def _worker() -> None:
            models = self._ollama_fetcher(base_url)
            self._ollama_models_loaded.emit(req_id, models)

        worker_thread = threading.Thread(
            target=_worker,
            name="ollama-tags-probe",
            daemon=True,
        )
        worker_thread.start()

    def _on_ollama_models_loaded(self, req_id: int, models: list) -> None:
        self._ollama_refresh_btn.setEnabled(True)
        if self._closing_emitted or req_id != self._ollama_probe_seq:
            return
        if not models:
            return
        current = self._ollama_model_combo.currentText().strip()
        ordered: list[str] = []
        for candidate in ([current] if current else []) + [str(m).strip() for m in models]:
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        if not ordered:
            return
        self._ollama_model_combo.blockSignals(True)
        self._ollama_model_combo.clear()
        self._ollama_model_combo.addItems(ordered)
        self._ollama_model_combo.setCurrentText(current or ordered[0])
        self._ollama_model_combo.blockSignals(False)

    def _on_open_trace_logs_clicked(self) -> None:
        try:
            self._logs_dir.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._logs_dir.resolve())))
        except OSError as exc:
            logger.warning("Could not open trace logs directory %s: %s", self._logs_dir, exc)

    def reload_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self._populate_from_settings(settings)

    def force_close(self) -> None:
        """Close window cleanly during pipeline teardown without re-emitting shutdown."""
        get_i18n().unsubscribe(self._on_language_changed)
        self._closing_emitted = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        get_i18n().unsubscribe(self._on_language_changed)
        if not self._closing_emitted:
            self._closing_emitted = True
            self.window_closed.emit()
        super().closeEvent(event)

    # ------------------------------------------------------------------ UI builders

    def _build_general_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self._ocr_group = QGroupBox()
        ocr_form = QFormLayout(self._ocr_group)

        self._ui_lang_combo = QComboBox()
        self._ui_lang_combo.addItem(t("ui_lang.auto"), "auto")
        self._ui_lang_combo.addItem(t("ui_lang.en"), "en")
        self._ui_lang_combo.addItem(t("ui_lang.tr"), "tr")
        self._ui_lang_combo.currentIndexChanged.connect(self._on_ui_lang_combo_changed)
        ocr_form.addRow(self._lbl("label.ui_lang"), self._ui_lang_combo)

        self._source_lang_combo = QComboBox()
        self._source_lang_combo.setEditable(True)
        installed_langs: list[str] = []
        try:
            installed_langs = available_languages()
        except Exception:
            pass
        lang_candidates = list(dict.fromkeys([*installed_langs, "en-US", "en-GB", "ja", "de-DE", "fr-FR", "es-ES"]))
        self._source_lang_combo.addItems(lang_candidates)
        ocr_form.addRow(self._lbl("label.source_lang"), self._source_lang_combo)

        self._target_lang_combo = QComboBox()
        for label, code in (
            ("Türkçe (tr)", "tr"),
            ("English (en)", "en"),
            ("Deutsch (de)", "de"),
            ("Français (fr)", "fr"),
            ("Español (es)", "es"),
        ):
            self._target_lang_combo.addItem(label, code)
        ocr_form.addRow(self._lbl("label.target_lang"), self._target_lang_combo)

        self._subtitle_mode_combo = QComboBox()
        self._subtitle_mode_combo.addItem("", SubtitleMode.GAME.value)
        self._subtitle_mode_combo.addItem("", SubtitleMode.VIDEO.value)
        ocr_form.addRow(self._lbl("label.subtitle_mode"), self._subtitle_mode_combo)

        self._ocr_engine_combo = QComboBox()
        self._ocr_engine_combo.addItem("", "winrt")
        self._ocr_engine_combo.addItem("", "rapidocr")
        ocr_form.addRow(self._lbl("label.ocr_engine"), self._ocr_engine_combo)

        self._color_combo = QComboBox()
        self._color_combo.addItem("", ColorMode.GRAY.value)
        self._color_combo.addItem("", ColorMode.BRIGHT.value)
        self._color_combo.addItem("", ColorMode.WHITE.value)
        self._color_combo.addItem("", ColorMode.YELLOW.value)
        ocr_form.addRow(self._lbl("label.color_mode"), self._color_combo)

        self._temporal_stab_chk = QCheckBox()
        ocr_form.addRow(self._lbl("label.temporal_stab"), self._temporal_stab_chk)

        self._ocr_preview_chk = QCheckBox()
        self._ocr_preview_chk.toggled.connect(self.ocr_preview_toggled.emit)
        ocr_form.addRow(self._lbl("label.ocr_preview"), self._ocr_preview_chk)

        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(5, 30)
        self._fps_spin.setSuffix(" FPS")
        ocr_form.addRow(self._lbl("label.fps"), self._fps_spin)
        layout.addWidget(self._ocr_group)

        self._routing_group = QGroupBox()
        routing_form = QFormLayout(self._routing_group)

        self._strategy_combo = QComboBox()
        self._strategy_combo.addItem("", RoutingStrategy.PROGRESSIVE.value)
        self._strategy_combo.addItem("", RoutingStrategy.BOUNDED_WINDOW.value)
        self._strategy_combo.addItem("", RoutingStrategy.SMART_SINGLE.value)
        routing_form.addRow(self._lbl("label.strategy"), self._strategy_combo)

        self._context_window_spin = QSpinBox()
        self._context_window_spin.setRange(0, 5)
        routing_form.addRow(self._lbl("label.context_window"), self._context_window_spin)

        self._style_combo = QComboBox()
        self._style_combo.addItem("", OverlayStyle.BAND.value)
        self._style_combo.addItem("", OverlayStyle.OUTLINE.value)
        routing_form.addRow(self._lbl("label.overlay_style"), self._style_combo)

        self._font_spin = QSpinBox()
        self._font_spin.setRange(12, 48)
        self._font_spin.setSuffix(" pt")
        routing_form.addRow(self._lbl("label.font_size"), self._font_spin)

        trace_row = QHBoxLayout()
        trace_row.setContentsMargins(0, 0, 0, 0)
        self._session_trace_chk = QCheckBox()
        self._open_trace_btn = QPushButton()
        self._open_trace_btn.clicked.connect(self._on_open_trace_logs_clicked)
        trace_row.addWidget(self._session_trace_chk, 1)
        trace_row.addWidget(self._open_trace_btn)
        routing_form.addRow(self._lbl("label.diagnostics"), trace_row)
        layout.addWidget(self._routing_group)

        self._tip_label = QLabel()
        self._tip_label.setWordWrap(True)
        layout.addWidget(self._tip_label)
        layout.addStretch(1)
        return page

    def _new_secret(self, env_var: str) -> tuple[_SecretField, QLineEdit]:
        sf = _SecretField("", env_var)
        self._secret_fields.append(sf)
        return sf, sf.edit

    def _build_providers_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        vbox = QVBoxLayout(content)

        # 1. NVIDIA NIM
        self._nim_box = QGroupBox()
        nim_form = QFormLayout(self._nim_box)
        nim_key_w, self._nim_key_edit = self._new_secret("NVIDIA_NIM_API_KEY")
        self._nim_url_edit = QLineEdit()
        self._nim_fast_model_edit = QLineEdit()
        self._nim_model_edit = QLineEdit()
        nim_form.addRow(self._lbl("label.api_key"), nim_key_w)
        nim_form.addRow(self._lbl("label.base_url"), self._nim_url_edit)
        nim_form.addRow(self._lbl("label.fast_model"), self._nim_fast_model_edit)
        nim_form.addRow(self._lbl("label.strong_model"), self._nim_model_edit)
        vbox.addWidget(self._nim_box)

        # 2. Gemini
        self._gem_box = QGroupBox()
        gem_form = QFormLayout(self._gem_box)
        gem_key_w, self._gemini_key_edit = self._new_secret("GEMINI_API_KEY")
        self._gemini_model_edit = QLineEdit()
        gem_form.addRow(self._lbl("label.api_key"), gem_key_w)
        gem_form.addRow(self._lbl("label.model"), self._gemini_model_edit)
        vbox.addWidget(self._gem_box)

        # 3. OpenAI / Custom OpenAI-Compatible (Groq, OpenRouter, etc.)
        self._oai_box = QGroupBox()
        oai_form = QFormLayout(self._oai_box)
        oai_key_w, self._openai_key_edit = self._new_secret("OPENAI_API_KEY")
        self._openai_url_edit = QLineEdit()
        self._openai_model_edit = QLineEdit()
        oai_form.addRow(self._lbl("label.api_key"), oai_key_w)
        oai_form.addRow(self._lbl("label.base_url"), self._openai_url_edit)
        oai_form.addRow(self._lbl("label.model"), self._openai_model_edit)
        vbox.addWidget(self._oai_box)

        # 4. Anthropic Claude
        self._claude_box = QGroupBox()
        claude_form = QFormLayout(self._claude_box)
        claude_key_w, self._claude_key_edit = self._new_secret("CLAUDE_API_KEY")
        self._claude_model_edit = QLineEdit()
        claude_form.addRow(self._lbl("label.api_key"), claude_key_w)
        claude_form.addRow(self._lbl("label.model"), self._claude_model_edit)
        vbox.addWidget(self._claude_box)

        # 5. DeepL
        self._deepl_box = QGroupBox()
        deepl_form = QFormLayout(self._deepl_box)
        deepl_key_w, self._deepl_key_edit = self._new_secret("DEEPL_API_KEY")
        deepl_form.addRow(self._lbl("label.api_key"), deepl_key_w)
        vbox.addWidget(self._deepl_box)

        # 6. Ollama
        self._ollama_box = QGroupBox()
        ollama_form = QFormLayout(self._ollama_box)
        self._ollama_enabled_chk = QCheckBox()
        self._ollama_stream_chk = QCheckBox()
        self._ollama_url_edit = QLineEdit()

        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(6)
        self._ollama_model_combo = QComboBox()
        self._ollama_model_combo.setEditable(True)
        self._ollama_model_edit = self._ollama_model_combo.lineEdit()
        self._ollama_refresh_btn = QPushButton()
        self._ollama_refresh_btn.setFixedWidth(84)
        self._ollama_refresh_btn.clicked.connect(self.refresh_ollama_models)
        model_row.addWidget(self._ollama_model_combo, 1)
        model_row.addWidget(self._ollama_refresh_btn)

        self._ollama_keep_alive_combo = QComboBox()
        self._ollama_keep_alive_combo.setEditable(True)
        self._ollama_keep_alive_combo.addItems(["5m", "15m", "30m", "60m", "0"])
        ollama_form.addRow("", self._ollama_enabled_chk)
        ollama_form.addRow("", self._ollama_stream_chk)
        ollama_form.addRow(self._lbl("label.base_url"), self._ollama_url_edit)
        ollama_form.addRow(self._lbl("label.model"), model_row)
        ollama_form.addRow(self._lbl("label.ollama_keep_alive"), self._ollama_keep_alive_combo)
        vbox.addWidget(self._ollama_box)

        vbox.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _build_profiles_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        top_row = QHBoxLayout()
        top_row.addWidget(self._lbl("label.active_profile"))
        self._profile_combo = QComboBox()
        self._profile_combo.currentTextChanged.connect(self._on_profile_selection_changed)
        top_row.addWidget(self._profile_combo, 1)

        self._new_profile_btn = QPushButton()
        self._new_profile_btn.clicked.connect(self._on_new_profile_clicked)
        self._del_profile_btn = QPushButton()
        self._del_profile_btn.clicked.connect(self._on_delete_profile_clicked)
        top_row.addWidget(self._new_profile_btn)
        top_row.addWidget(self._del_profile_btn)
        layout.addLayout(top_row)

        self._glossary_desc_label = QLabel()
        self._glossary_desc_label.setWordWrap(True)
        layout.addWidget(self._glossary_desc_label)

        self._glossary_editor = QPlainTextEdit()
        self._glossary_editor.setFont(QFont("Consolas", 10))
        self._glossary_editor.setPlaceholderText(
            '{\n  "Arrakis": "Arrakis",\n  "Winterfell": "Kıştepesi",\n  "Tarnished": "Lekeli"\n}'
        )
        layout.addWidget(self._glossary_editor, 1)
        return page

    # ------------------------------------------------------------------ Data binding

    def _on_ui_lang_combo_changed(self) -> None:
        selected = str(self._ui_lang_combo.currentData() or "auto")
        set_language(selected)

    def _populate_from_settings(self, s: AppSettings) -> None:
        self._ui_lang_combo.blockSignals(True)
        self._set_combo_by_data(self._ui_lang_combo, s.ui_language)
        self._ui_lang_combo.blockSignals(False)

        self._source_lang_combo.setCurrentText(s.source_lang)
        self._set_combo_by_data(self._target_lang_combo, s.target_lang)
        self._set_combo_by_data(self._subtitle_mode_combo, s.subtitle_mode)
        self._set_combo_by_data(self._ocr_engine_combo, s.ocr_engine)
        self._set_combo_by_data(self._color_combo, s.color_mode)
        self._temporal_stab_chk.setChecked(bool(s.temporal_stabilization))
        self._ocr_preview_chk.blockSignals(True)
        self._ocr_preview_chk.setChecked(bool(s.ocr_debug_preview))
        self._ocr_preview_chk.blockSignals(False)
        self._session_trace_chk.setChecked(bool(s.session_trace_enabled))
        self._set_combo_by_data(self._strategy_combo, s.strategy)
        self._context_window_spin.setValue(max(0, min(5, int(s.context_window))))
        self._set_combo_by_data(self._style_combo, s.overlay_style)
        self._fps_spin.setValue(s.fps)
        self._font_spin.setValue(s.font_size)

        p = sanitize_providers_config(s.providers)
        nim = p.get("nvidia_nim", {})
        self._nim_key_edit.setText(str(nim.get("api_key", "")).strip())
        self._nim_url_edit.setText(str(nim.get("base_url", NVIDIA_NIM_BASE_URL)).strip())
        self._nim_fast_model_edit.setText(str(nim.get("fast_model", "")).strip())
        self._nim_model_edit.setText(str(nim.get("model", "nvidia/nemotron-3.5-super-vl-120b-a12b")).strip())

        gem = p.get("gemini", {})
        self._gemini_key_edit.setText(str(gem.get("api_key", "")).strip())
        self._gemini_model_edit.setText(str(gem.get("model", "gemini-2.0-flash")).strip())

        oai = p.get("openai", {})
        self._openai_key_edit.setText(str(oai.get("api_key", "")).strip())
        self._openai_url_edit.setText(str(oai.get("base_url", OPENAI_DEFAULT_BASE_URL)).strip())
        self._openai_model_edit.setText(str(oai.get("model", "gpt-4o-mini")).strip())

        claude = p.get("claude", {})
        self._claude_key_edit.setText(str(claude.get("api_key", "")).strip())
        self._claude_model_edit.setText(str(claude.get("model", "claude-3-5-haiku-latest")).strip())

        deepl = p.get("deepl", {})
        self._deepl_key_edit.setText(str(deepl.get("api_key", "")).strip())

        ollama = p.get("ollama", {})
        self._ollama_enabled_chk.setChecked(bool(ollama.get("enabled", False)))
        self._ollama_stream_chk.setChecked(bool(ollama.get("stream", True)))
        self._ollama_url_edit.setText(str(ollama.get("base_url", "http://127.0.0.1:11434")).strip())
        saved_ollama_model = str(ollama.get("model", "llama3.1:8b")).strip() or "llama3.1:8b"
        if self._ollama_model_combo.findText(saved_ollama_model) < 0:
            self._ollama_model_combo.addItem(saved_ollama_model)
        self._ollama_model_combo.setCurrentText(saved_ollama_model)
        self._ollama_keep_alive_combo.setCurrentText(
            normalize_ollama_keep_alive(ollama.get("keep_alive", DEFAULT_OLLAMA_KEEP_ALIVE))
        )

        for sf in self._secret_fields:
            sf.retranslate()

        self._refresh_profile_list(select_profile=s.active_profile)

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _refresh_profile_list(self, select_profile: str) -> None:
        profiles = list_game_profiles(self._profiles_dir)
        if select_profile not in profiles:
            profiles.append(select_profile)
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()
        self._profile_combo.addItems(profiles)
        self._profile_combo.setCurrentText(select_profile)
        self._profile_combo.blockSignals(False)
        self._on_profile_selection_changed(select_profile)

    def _on_profile_selection_changed(self, profile_name: str) -> None:
        if not profile_name:
            return
        try:
            glossary = load_profile_glossary_dict(profile_name, self._profiles_dir)
        except ValueError:
            glossary = {}
        self._glossary_editor.setPlainText(
            json.dumps(glossary, indent=2, ensure_ascii=False)
        )

    def _on_new_profile_clicked(self) -> None:
        raw_name, ok = QInputDialog.getText(
            self,
            t("dialog.new_profile_title"),
            t("dialog.new_profile_prompt"),
        )
        if not ok or not raw_name.strip():
            return
        try:
            safe_name = validate_profile_name(raw_name)
        except ValueError as exc:
            QMessageBox.warning(self, t("dialog.invalid_profile_title"), str(exc))
            return
        save_profile_glossary_dict(safe_name, {}, self._profiles_dir)
        self._refresh_profile_list(select_profile=safe_name)

    def _on_delete_profile_clicked(self) -> None:
        current = self._profile_combo.currentText().strip()
        if current == DEFAULT_PROFILE:
            QMessageBox.information(self, t("dialog.info_title"), t("dialog.default_cannot_delete"))
            return
        reply = QMessageBox.question(
            self,
            t("dialog.delete_profile_title"),
            t("dialog.delete_profile_confirm", profile=current),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_game_profile(current, self._profiles_dir)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, t("dialog.error_title"), str(exc))
            return
        self._refresh_profile_list(select_profile=DEFAULT_PROFILE)

    def _parse_glossary_editor(self) -> dict[str, str]:
        raw_text = self._glossary_editor.toPlainText().strip()
        if not raw_text:
            return {}
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(t("err.glossary_invalid_json", error=exc)) from exc
        if not isinstance(parsed, dict):
            raise ValueError(t("err.glossary_not_object"))
        cleaned: dict[str, str] = {}
        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError(t("err.glossary_not_strings"))
            if k.strip() and v.strip():
                cleaned[k.strip()] = v.strip()
        return cleaned

    def _on_save_clicked(self) -> None:
        self._has_saved_feedback = False
        self._save_feedback_label.setText("")
        try:
            glossary = self._parse_glossary_editor()
            profile = validate_profile_name(self._profile_combo.currentText() or DEFAULT_PROFILE)
        except ValueError as exc:
            self._tabs.setCurrentIndex(2)
            QMessageBox.warning(self, t("dialog.glossary_error_title"), str(exc))
            return

        nim_url = self._nim_url_edit.text().strip() or NVIDIA_NIM_BASE_URL
        oai_url = self._openai_url_edit.text().strip() or OPENAI_DEFAULT_BASE_URL
        ollama_url = self._ollama_url_edit.text().strip() or "http://127.0.0.1:11434"
        for label, url_val in (
            ("NVIDIA NIM Base URL", nim_url),
            ("OpenAI Base URL", oai_url),
            ("Ollama Base URL", ollama_url),
        ):
            if not _is_safe_endpoint_url(url_val, allow_http_local=True):
                self._tabs.setCurrentIndex(1)
                QMessageBox.warning(
                    self,
                    t("dialog.invalid_url_title"),
                    t("dialog.invalid_url_msg", label=label),
                )
                return

        selected_ocr = str(self._ocr_engine_combo.currentData() or "winrt").strip()
        if selected_ocr == "rapidocr" and not is_rapidocr_available():
            QMessageBox.warning(
                self,
                t("dialog.rapidocr_missing_title"),
                t("dialog.rapidocr_missing_msg"),
            )
            selected_ocr = "winrt"
            self._set_combo_by_data(self._ocr_engine_combo, "winrt")

        ui_lang = str(self._ui_lang_combo.currentData() or "auto").strip().lower()
        set_language(ui_lang)

        raw_providers = {
            "nvidia_nim": {
                "api_key": self._nim_key_edit.text().strip(),
                "base_url": nim_url,
                "fast_model": self._nim_fast_model_edit.text().strip(),
                "model": self._nim_model_edit.text().strip() or "nvidia/nemotron-3.5-super-vl-120b-a12b",
            },
            "gemini": {
                "api_key": self._gemini_key_edit.text().strip(),
                "model": self._gemini_model_edit.text().strip() or "gemini-2.0-flash",
            },
            "claude": {
                "api_key": self._claude_key_edit.text().strip(),
                "model": self._claude_model_edit.text().strip() or "claude-3-5-haiku-latest",
            },
            "openai": {
                "api_key": self._openai_key_edit.text().strip(),
                "base_url": oai_url,
                "model": self._openai_model_edit.text().strip() or "gpt-4o-mini",
            },
            "deepl": {
                "api_key": self._deepl_key_edit.text().strip(),
            },
            "ollama": {
                "enabled": self._ollama_enabled_chk.isChecked(),
                "base_url": ollama_url,
                "model": self._ollama_model_combo.currentText().strip() or "llama3.1:8b",
                "stream": self._ollama_stream_chk.isChecked(),
                "keep_alive": normalize_ollama_keep_alive(
                    self._ollama_keep_alive_combo.currentText()
                ),
            },
        }

        new_settings = AppSettings(
            ui_language=ui_lang,
            source_lang=self._source_lang_combo.currentText().strip() or "en-US",
            target_lang=str(self._target_lang_combo.currentData() or "tr").strip(),
            subtitle_mode=str(self._subtitle_mode_combo.currentData() or SubtitleMode.GAME.value).strip(),
            ocr_engine=selected_ocr,
            color_mode=str(self._color_combo.currentData() or ColorMode.GRAY.value).strip(),
            temporal_stabilization=self._temporal_stab_chk.isChecked(),
            ocr_debug_preview=self._ocr_preview_chk.isChecked(),
            session_trace_enabled=self._session_trace_chk.isChecked(),
            overlay_style=str(self._style_combo.currentData() or OverlayStyle.BAND.value).strip(),
            font_size=int(self._font_spin.value()),
            fps=int(self._fps_spin.value()),
            strategy=str(self._strategy_combo.currentData() or RoutingStrategy.PROGRESSIVE.value).strip(),
            context_window=int(self._context_window_spin.value()),
            active_profile=profile,
            providers=sanitize_providers_config(raw_providers),
        )

        try:
            save_profile_glossary_dict(profile, glossary, self._profiles_dir)
            save_app_settings(new_settings, self._settings_path)
        except OSError as exc:
            QMessageBox.critical(
                self,
                t("dialog.save_error_title"),
                t("dialog.save_error_msg", error=exc),
            )
            return

        self._populate_from_settings(new_settings)
        self._settings = new_settings
        self._has_saved_feedback = True
        self._save_feedback_label.setText(t("feedback.saved"))
        self.settings_saved.emit(new_settings)


class SystemTrayController(QObject):
    """System Tray icon providing Start/Stop toggle, Settings, F9 Setup Mode, and Exit controls."""

    toggle_translation_requested = Signal()
    open_settings_requested = Signal()
    toggle_setup_requested = Signal()
    quit_requested = Signal()

    def __init__(self, translation_running: bool = False, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._running = translation_running
        self._icon = create_app_icon()
        self._tray = QSystemTrayIcon(self._icon, self)

        self._menu = QMenu()
        self._act_toggle_run = QAction("", self._menu)
        self._act_toggle_run.triggered.connect(self.toggle_translation_requested.emit)
        self._menu.addAction(self._act_toggle_run)

        self._menu.addSeparator()
        self._act_settings = QAction("", self._menu)
        self._act_settings.triggered.connect(self.open_settings_requested.emit)
        self._menu.addAction(self._act_settings)

        self._act_f9 = QAction("", self._menu)
        self._act_f9.triggered.connect(self.toggle_setup_requested.emit)
        self._menu.addAction(self._act_f9)

        self._menu.addSeparator()
        self._act_quit = QAction("", self._menu)
        self._act_quit.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(self._act_quit)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)
        self.retranslate_ui()
        get_i18n().subscribe(self._on_language_changed)

    def _on_language_changed(self, _lang: str) -> None:
        self.retranslate_ui()

    def set_translation_running(self, running: bool) -> None:
        self._running = running
        if running:
            self._act_toggle_run.setText(t("btn.stop_translation"))
            self._tray.setToolTip(t("tray.tooltip_running"))
        else:
            self._act_toggle_run.setText(t("btn.start_translation"))
            self._tray.setToolTip(t("tray.tooltip_paused"))

    def retranslate_ui(self) -> None:
        self._act_settings.setText(t("tray.settings"))
        self._act_f9.setText(t("tray.toggle_f9"))
        self._act_quit.setText(t("tray.quit"))
        self.set_translation_running(self._running)

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()

    def notify(self, title: str, message: str, timeout_ms: int = 3500) -> None:
        if self._tray.isVisible():
            self._tray.showMessage(title, message, self._icon, timeout_ms)

    def close(self) -> None:
        get_i18n().unsubscribe(self._on_language_changed)
        self._tray.hide()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.open_settings_requested.emit()
