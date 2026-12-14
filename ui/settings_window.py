"""Settings & Control Window, Game Profile & Glossary editor, and System Tray controller (PySide6)."""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import QAction, QCloseEvent, QColor, QFont, QIcon, QPainter, QPixmap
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

from core.context_manager import PROFILES_DIR
from core.ocr import available_languages, is_rapidocr_available
from core.preprocess import ColorMode
from core.router import RoutingStrategy, _is_safe_endpoint_url
from core.zero_cost_filter import DEFAULT_PROFILE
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
                elif val_str:
                    defaults[key] = val_str
    return merged


@dataclass
class AppSettings:
    source_lang: str = "en-US"
    target_lang: str = "tr"
    ocr_engine: str = "winrt"
    color_mode: str = ColorMode.GRAY.value
    overlay_style: str = OverlayStyle.BAND.value
    font_size: int = 20
    fps: int = 12
    strategy: str = RoutingStrategy.PROGRESSIVE.value
    active_profile: str = DEFAULT_PROFILE
    providers: dict[str, dict] = field(default_factory=default_providers_config)


def validate_profile_name(name: str) -> str:
    """Validate game profile identifier and block path traversal characters."""
    cleaned = name.strip()
    if not _PROFILE_NAME_RE.match(cleaned):
        raise ValueError(
            "Profil adı yalnızca harf, rakam, tire (-) ve alt çizgi (_) içerebilir (1-40 karakter)."
        )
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
        raise ValueError("Varsayılan (default) profil silinemez.")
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

    if isinstance(raw.get("source_lang"), str) and raw["source_lang"].strip():
        settings.source_lang = raw["source_lang"].strip()
    if isinstance(raw.get("target_lang"), str) and raw["target_lang"].strip():
        settings.target_lang = raw["target_lang"].strip()
    if isinstance(raw.get("ocr_engine"), str) and raw["ocr_engine"].strip() in ("winrt", "rapidocr"):
        settings.ocr_engine = raw["ocr_engine"].strip()
    if isinstance(raw.get("color_mode"), str) and raw["color_mode"].strip() in {m.value for m in ColorMode}:
        settings.color_mode = raw["color_mode"].strip()
    if isinstance(raw.get("overlay_style"), str) and raw["overlay_style"].strip() in {s.value for s in OverlayStyle}:
        settings.overlay_style = raw["overlay_style"].strip()
    if isinstance(raw.get("font_size"), int):
        settings.font_size = max(12, min(48, raw["font_size"]))
    if isinstance(raw.get("fps"), int):
        settings.fps = max(1, min(30, raw["fps"]))
    if isinstance(raw.get("strategy"), str) and raw["strategy"].strip() in {s.value for s in RoutingStrategy}:
        settings.strategy = raw["strategy"].strip()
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

    existing.update(
        {
            "source_lang": settings.source_lang.strip() or "en-US",
            "target_lang": settings.target_lang.strip() or "tr",
            "ocr_engine": settings.ocr_engine.strip() or "winrt",
            "color_mode": settings.color_mode.strip() or ColorMode.GRAY.value,
            "overlay_style": settings.overlay_style.strip() or OverlayStyle.BAND.value,
            "font_size": int(settings.font_size),
            "fps": int(settings.fps),
            "strategy": settings.strategy.strip() or RoutingStrategy.PROGRESSIVE.value,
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


def _make_secret_input(initial_value: str, env_var_hint: str) -> tuple[QWidget, QLineEdit]:
    """Create a masked password QLineEdit with a Show/Hide toggle button."""
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)

    edit = QLineEdit(initial_value.strip())
    edit.setEchoMode(QLineEdit.EchoMode.Password)
    if os.getenv(env_var_hint, "").strip() and not initial_value.strip():
        edit.setPlaceholderText(f".env ({env_var_hint}) üzerinden aktif — boş bırakırsanız .env korunur")
    else:
        edit.setPlaceholderText("API anahtarınızı girin (boşluklar otomatik temizlenir)")

    toggle_btn = QPushButton("Göster")
    toggle_btn.setCheckable(True)
    toggle_btn.setFixedWidth(64)

    def _on_toggle(checked: bool) -> None:
        edit.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        toggle_btn.setText("Gizle" if checked else "Göster")

    toggle_btn.toggled.connect(_on_toggle)
    layout.addWidget(edit, 1)
    layout.addWidget(toggle_btn)
    return container, edit


class SettingsWindow(QWidget):
    """Standard top-level Windows Control & Settings window (Taskbar + Alt+Tab visible, X hides to Tray)."""

    settings_saved = Signal(AppSettings)
    toggle_translation_requested = Signal()

    def __init__(
        self,
        settings: AppSettings,
        on_toggle_f9=None,
        translation_running: bool = True,
        hide_on_close: bool = True,
        settings_path: Path = DEFAULT_SETTINGS_PATH,
        profiles_dir: Path = PROFILES_DIR,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._on_toggle_f9 = on_toggle_f9
        self._translation_running = translation_running
        self._hide_on_close = hide_on_close
        self._allow_real_close = False
        self._settings_path = settings_path
        self._profiles_dir = profiles_dir

        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowTitle("Gerçek Zamanlı Oyun Altyazı Çevirmeni — Kontrol & Ayarlar")
        self.setWindowIcon(create_app_icon())
        self.setMinimumSize(680, 590)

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
        self._tabs.addTab(self._build_general_tab(), "Genel, OCR && Overlay")
        self._tabs.addTab(self._build_providers_tab(), "API Sağlayıcıları (BYOK)")
        self._tabs.addTab(self._build_profiles_tab(), "Oyun Profili && Sözlük")
        root.addWidget(self._tabs, 1)

        # Bottom control bar
        btn_row = QHBoxLayout()
        self._toggle_run_btn = QPushButton()
        self._toggle_run_btn.setMinimumWidth(165)
        self._toggle_run_btn.setMinimumHeight(32)
        self._toggle_run_btn.clicked.connect(self.toggle_translation_requested.emit)
        btn_row.addWidget(self._toggle_run_btn)

        if self._on_toggle_f9 is not None:
            f9_btn = QPushButton("Konumlandırıcıyı Aç / Kilitle (F9)")
            f9_btn.setMinimumHeight(32)
            f9_btn.clicked.connect(self._on_toggle_f9)
            btn_row.addWidget(f9_btn)

        btn_row.addStretch(1)

        save_btn = QPushButton("Kaydet ve Uygula")
        save_btn.setMinimumHeight(32)
        save_btn.setMinimumWidth(140)
        save_btn.setStyleSheet(
            "QPushButton { background-color: #126ed2; color: white; font-weight: bold; padding: 4px 14px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #0e5bb0; }"
        )
        save_btn.clicked.connect(self._on_save_clicked)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)

        self._populate_from_settings(settings)
        self.set_translation_running(translation_running)

    @property
    def is_translation_running(self) -> bool:
        return self._translation_running

    def set_translation_running(self, running: bool) -> None:
        """Update button & status banner to match live pipeline running/paused state."""
        self._translation_running = running
        if running:
            self._status_label.setText("● Durum: Çeviri Aktif (Arka planda ekran taranıyor)")
            self._status_label.setStyleSheet("color: #167c36;")
            self._toggle_run_btn.setText("⏸ Çeviriyi Durdur")
            self._toggle_run_btn.setStyleSheet(
                "QPushButton { background-color: #c93b2b; color: white; font-weight: bold; padding: 4px 12px; border-radius: 4px; }"
                "QPushButton:hover { background-color: #a82f21; }"
            )
        else:
            self._status_label.setText("○ Durum: Çeviri Durduruldu (Yakalama, OCR ve Overlay kapalı)")
            self._status_label.setStyleSheet("color: #9e5400;")
            self._toggle_run_btn.setText("▶ Çeviriyi Başlat")
            self._toggle_run_btn.setStyleSheet(
                "QPushButton { background-color: #1b8a3d; color: white; font-weight: bold; padding: 4px 12px; border-radius: 4px; }"
                "QPushButton:hover { background-color: #146c2f; }"
            )

    def present(self) -> None:
        """Show or restore the window from minimized/hidden state and bring to front."""
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def reload_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self._populate_from_settings(settings)

    def force_close(self) -> None:
        """Destroy/close window on application shutdown without hiding to tray."""
        self._allow_real_close = True
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._hide_on_close and not self._allow_real_close:
            event.ignore()
            self.hide()
            return
        super().closeEvent(event)

    # ------------------------------------------------------------------ UI builders

    def _build_general_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        ocr_group = QGroupBox("Dil ve OCR Ayarları")
        ocr_form = QFormLayout(ocr_group)

        self._source_lang_combo = QComboBox()
        self._source_lang_combo.setEditable(True)
        installed_langs: list[str] = []
        try:
            installed_langs = available_languages()
        except Exception:
            pass
        lang_candidates = list(dict.fromkeys([*installed_langs, "en-US", "en-GB", "ja", "de-DE", "fr-FR", "es-ES"]))
        self._source_lang_combo.addItems(lang_candidates)
        ocr_form.addRow("Kaynak Dil (Oyun Dili):", self._source_lang_combo)

        self._target_lang_combo = QComboBox()
        for label, code in (
            ("Türkçe (tr)", "tr"),
            ("English (en)", "en"),
            ("Deutsch (de)", "de"),
            ("Français (fr)", "fr"),
            ("Español (es)", "es"),
        ):
            self._target_lang_combo.addItem(label, code)
        ocr_form.addRow("Hedef Dil (Çeviri):", self._target_lang_combo)

        self._ocr_engine_combo = QComboBox()
        self._ocr_engine_combo.addItem("WinRT Native OCR (Önerilen — Sıfır Kurulum, 15-30 ms)", "winrt")
        rapid_status = "Kurulu" if is_rapidocr_available() else "Kurulu Değil: pip install rapidocr-onnxruntime"
        self._ocr_engine_combo.addItem(f"RapidOCR ONNX (Stilize RPG Fontları — {rapid_status})", "rapidocr")
        ocr_form.addRow("OCR Motoru:", self._ocr_engine_combo)

        self._color_combo = QComboBox()
        self._color_combo.addItem("Gri Tonlama (Varsayılan — Tüm Renkler)", ColorMode.GRAY.value)
        self._color_combo.addItem("Beyaz Altyazı Maskesi (Arka Plan Gürültüsünü Siler)", ColorMode.WHITE.value)
        self._color_combo.addItem("Sarı Altyazı Maskesi", ColorMode.YELLOW.value)
        ocr_form.addRow("Görüntü Ön İşleme:", self._color_combo)

        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(5, 30)
        self._fps_spin.setSuffix(" FPS")
        ocr_form.addRow("Tarama Hızı:", self._fps_spin)
        layout.addWidget(ocr_group)

        routing_group = QGroupBox("Multi-API Orkestrasyon ve Overlay Görünümü")
        routing_form = QFormLayout(routing_group)

        self._strategy_combo = QComboBox()
        self._strategy_combo.addItem(
            "Kademeli İyileştirme (Varsayılan — Hızlı ilk yanıt + Güçlü LLM düzeltmesi)",
            RoutingStrategy.PROGRESSIVE.value,
        )
        self._strategy_combo.addItem(
            "Zaman Pencereli Yarış (Bounded Window — 175 ms sabır penceresi + Yerel Hakem)",
            RoutingStrategy.BOUNDED_WINDOW.value,
        )
        self._strategy_combo.addItem(
            "Akıllı Tekli Yönlendirme (Maliyet Odaklı — Karmaşıklığa göre tek API)",
            RoutingStrategy.SMART_SINGLE.value,
        )
        routing_form.addRow("Çeviri Stratejisi:", self._strategy_combo)

        self._style_combo = QComboBox()
        self._style_combo.addItem("Yarı Saydam Koyu Bant (Band)", OverlayStyle.BAND.value)
        self._style_combo.addItem("Kalın Siyah Dış Çizgili Metin (Outline)", OverlayStyle.OUTLINE.value)
        routing_form.addRow("Overlay Görsel Stili:", self._style_combo)

        self._font_spin = QSpinBox()
        self._font_spin.setRange(12, 48)
        self._font_spin.setSuffix(" pt")
        routing_form.addRow("Overlay Yazı Boyutu:", self._font_spin)
        layout.addWidget(routing_group)

        tip = QLabel(
            "İpucu: Oyunun görüntü ayarlarından <b>Borderless Windowed (Çerçevesiz Pencere)</b> modunu seçin. "
            "Bu pencereyi küçültebilir veya <b>X</b> ile sağ alt Sistem Tepsisine (<b>TR</b> ikonu) gizleyebilirsiniz."
        )
        tip.setWordWrap(True)
        layout.addWidget(tip)
        layout.addStretch(1)
        return page

    def _build_providers_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        vbox = QVBoxLayout(content)

        # 1. NVIDIA NIM
        nim_box = QGroupBox("NVIDIA NIM (OpenAI-Uyumlu — Hızlı + Güçlü Çift Katman)")
        nim_form = QFormLayout(nim_box)
        nim_key_w, self._nim_key_edit = _make_secret_input("", "NVIDIA_NIM_API_KEY")
        self._nim_url_edit = QLineEdit()
        self._nim_fast_model_edit = QLineEdit()
        self._nim_fast_model_edit.setPlaceholderText("İsteğe bağlı hızlı model (örn. nvidia/nemotron-3.5-lightning-30b-a3b)")
        self._nim_model_edit = QLineEdit()
        nim_form.addRow("API Key:", nim_key_w)
        nim_form.addRow("Base URL:", self._nim_url_edit)
        nim_form.addRow("Hızlı Model (Tier-1):", self._nim_fast_model_edit)
        nim_form.addRow("Güçlü Model (Tier-2):", self._nim_model_edit)
        vbox.addWidget(nim_box)

        # 2. Gemini
        gem_box = QGroupBox("Google Gemini")
        gem_form = QFormLayout(gem_box)
        gem_key_w, self._gemini_key_edit = _make_secret_input("", "GEMINI_API_KEY")
        self._gemini_model_edit = QLineEdit()
        gem_form.addRow("API Key:", gem_key_w)
        gem_form.addRow("Model:", self._gemini_model_edit)
        vbox.addWidget(gem_box)

        # 3. OpenAI / Custom OpenAI-Compatible (Groq, OpenRouter, etc.)
        oai_box = QGroupBox("OpenAI / Özel OpenAI-Uyumlu (OpenAI, Groq, OpenRouter)")
        oai_form = QFormLayout(oai_box)
        oai_key_w, self._openai_key_edit = _make_secret_input("", "OPENAI_API_KEY")
        self._openai_url_edit = QLineEdit()
        self._openai_model_edit = QLineEdit()
        oai_form.addRow("API Key:", oai_key_w)
        oai_form.addRow("Base URL:", self._openai_url_edit)
        oai_form.addRow("Model:", self._openai_model_edit)
        vbox.addWidget(oai_box)

        # 4. Anthropic Claude
        claude_box = QGroupBox("Anthropic Claude")
        claude_form = QFormLayout(claude_box)
        claude_key_w, self._claude_key_edit = _make_secret_input("", "CLAUDE_API_KEY")
        self._claude_model_edit = QLineEdit()
        claude_form.addRow("API Key:", claude_key_w)
        claude_form.addRow("Model:", self._claude_model_edit)
        vbox.addWidget(claude_box)

        # 5. DeepL
        deepl_box = QGroupBox("DeepL (Hızlı Makine Çevirisi)")
        deepl_form = QFormLayout(deepl_box)
        deepl_key_w, self._deepl_key_edit = _make_secret_input("", "DEEPL_API_KEY")
        deepl_form.addRow("API Key:", deepl_key_w)
        vbox.addWidget(deepl_box)

        # 6. Ollama
        ollama_box = QGroupBox("Ollama (Yerel ve Ücretsiz Çevrimdışı LLM)")
        ollama_form = QFormLayout(ollama_box)
        self._ollama_enabled_chk = QCheckBox("Yerel Ollama sağlayıcısını etkinleştir")
        self._ollama_url_edit = QLineEdit()
        self._ollama_model_edit = QLineEdit()
        ollama_form.addRow("", self._ollama_enabled_chk)
        ollama_form.addRow("Base URL:", self._ollama_url_edit)
        ollama_form.addRow("Model:", self._ollama_model_edit)
        vbox.addWidget(ollama_box)

        vbox.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _build_profiles_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("Aktif Oyun Profili:"))
        self._profile_combo = QComboBox()
        self._profile_combo.currentTextChanged.connect(self._on_profile_selection_changed)
        top_row.addWidget(self._profile_combo, 1)

        new_btn = QPushButton("Yeni Profil...")
        new_btn.clicked.connect(self._on_new_profile_clicked)
        del_btn = QPushButton("Profili Sil")
        del_btn.clicked.connect(self._on_delete_profile_clicked)
        top_row.addWidget(new_btn)
        top_row.addWidget(del_btn)
        layout.addLayout(top_row)

        desc = QLabel(
            "Seçili oyuna özel terim sözlüğü (Glossary JSON). Buradaki özel isimler ve oyun terimleri "
            "LLM sistem istemine zorunlu kural olarak eklenir ve Yerel Hakem tarafından (+30 puan) denetlenir:"
        )
        desc.setWordWrap(True)
        layout.addWidget(desc)

        self._glossary_editor = QPlainTextEdit()
        self._glossary_editor.setFont(QFont("Consolas", 10))
        self._glossary_editor.setPlaceholderText(
            '{\n  "Tarnished": "Lekeli",\n  "Site of Grace": "Lütuf Noktası",\n  "Stormveil": "Stormveil"\n}'
        )
        layout.addWidget(self._glossary_editor, 1)
        return page

    # ------------------------------------------------------------------ Data binding

    def _populate_from_settings(self, s: AppSettings) -> None:
        self._source_lang_combo.setCurrentText(s.source_lang)
        self._set_combo_by_data(self._target_lang_combo, s.target_lang)
        self._set_combo_by_data(self._ocr_engine_combo, s.ocr_engine)
        self._set_combo_by_data(self._color_combo, s.color_mode)
        self._set_combo_by_data(self._strategy_combo, s.strategy)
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
        self._ollama_url_edit.setText(str(ollama.get("base_url", "http://127.0.0.1:11434")).strip())
        self._ollama_model_edit.setText(str(ollama.get("model", "llama3.1:8b")).strip())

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
            "Yeni Oyun Profili",
            "Profil adı (örn. elden_ring, skyrim, witcher3):",
        )
        if not ok or not raw_name.strip():
            return
        try:
            safe_name = validate_profile_name(raw_name)
        except ValueError as exc:
            QMessageBox.warning(self, "Geçersiz Profil Adı", str(exc))
            return
        save_profile_glossary_dict(safe_name, {}, self._profiles_dir)
        self._refresh_profile_list(select_profile=safe_name)

    def _on_delete_profile_clicked(self) -> None:
        current = self._profile_combo.currentText().strip()
        if current == DEFAULT_PROFILE:
            QMessageBox.information(self, "Bilgi", "Varsayılan 'default' profili silinemez.")
            return
        reply = QMessageBox.question(
            self,
            "Profili Sil",
            f"'{current}' oyun profilini ve terim sözlüğünü silmek istediğinize emin misiniz?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_game_profile(current, self._profiles_dir)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Hata", str(exc))
            return
        self._refresh_profile_list(select_profile=DEFAULT_PROFILE)

    def _parse_glossary_editor(self) -> dict[str, str]:
        raw_text = self._glossary_editor.toPlainText().strip()
        if not raw_text:
            return {}
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Sözlük (Glossary) geçerli bir JSON değil:\n{exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError('Sözlük JSON kökü bir nesne olmalıdır (örn. {"Terim": "Çeviri"}).')
        cleaned: dict[str, str] = {}
        for k, v in parsed.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("Sözlük içindeki tüm anahtar ve değerler metin (string) olmalıdır.")
            if k.strip() and v.strip():
                cleaned[k.strip()] = v.strip()
        return cleaned

    def _on_save_clicked(self) -> None:
        self._save_feedback_label.setText("")
        try:
            glossary = self._parse_glossary_editor()
            profile = validate_profile_name(self._profile_combo.currentText() or DEFAULT_PROFILE)
        except ValueError as exc:
            self._tabs.setCurrentIndex(2)
            QMessageBox.warning(self, "Sözlük / Profil Hatası", str(exc))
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
                    "Geçersiz Sunucu Adresi",
                    f"{label} yalnızca 'https://' (veya yerel sunucu için 'http://127.0.0.1' / 'http://localhost') olmalıdır.",
                )
                return

        selected_ocr = str(self._ocr_engine_combo.currentData() or "winrt").strip()
        if selected_ocr == "rapidocr" and not is_rapidocr_available():
            QMessageBox.warning(
                self,
                "RapidOCR Kurulu Değil",
                "RapidOCR paketi ortamda bulunamadı (`pip install rapidocr-onnxruntime`).\n"
                "WinRT Native OCR motoru kullanılmaya devam edilecek.",
            )
            selected_ocr = "winrt"
            self._set_combo_by_data(self._ocr_engine_combo, "winrt")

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
                "model": self._ollama_model_edit.text().strip() or "llama3.1:8b",
            },
        }

        new_settings = AppSettings(
            source_lang=self._source_lang_combo.currentText().strip() or "en-US",
            target_lang=str(self._target_lang_combo.currentData() or "tr").strip(),
            ocr_engine=selected_ocr,
            color_mode=str(self._color_combo.currentData() or ColorMode.GRAY.value).strip(),
            overlay_style=str(self._style_combo.currentData() or OverlayStyle.BAND.value).strip(),
            font_size=int(self._font_spin.value()),
            fps=int(self._fps_spin.value()),
            strategy=str(self._strategy_combo.currentData() or RoutingStrategy.PROGRESSIVE.value).strip(),
            active_profile=profile,
            providers=sanitize_providers_config(raw_providers),
        )

        try:
            save_profile_glossary_dict(profile, glossary, self._profiles_dir)
            save_app_settings(new_settings, self._settings_path)
        except OSError as exc:
            QMessageBox.critical(self, "Kaydetme Hatası", f"Ayarlar diske yazılamadı:\n{exc}")
            return

        # Reflect stripped inputs back into UI boxes
        self._populate_from_settings(new_settings)
        self._settings = new_settings
        self._save_feedback_label.setText("✓ Ayarlar kaydedildi ve uygulandı")
        self.settings_saved.emit(new_settings)


class SystemTrayController(QObject):
    """System Tray icon providing Start/Stop toggle, Settings, F9 Setup Mode, and Exit controls."""

    toggle_translation_requested = Signal()
    open_settings_requested = Signal()
    toggle_setup_requested = Signal()
    quit_requested = Signal()

    def __init__(self, translation_running: bool = True, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._icon = create_app_icon()
        self._tray = QSystemTrayIcon(self._icon, self)

        self._menu = QMenu()
        self._act_toggle_run = QAction("", self._menu)
        self._act_toggle_run.triggered.connect(self.toggle_translation_requested.emit)
        self._menu.addAction(self._act_toggle_run)

        self._menu.addSeparator()
        self._act_settings = QAction("Kontrol && Ayarlar...", self._menu)
        self._act_settings.triggered.connect(self.open_settings_requested.emit)
        self._menu.addAction(self._act_settings)

        self._act_f9 = QAction("Konumlandırıcıyı Aç / Kilitle (F9)", self._menu)
        self._act_f9.triggered.connect(self.toggle_setup_requested.emit)
        self._menu.addAction(self._act_f9)

        self._menu.addSeparator()
        self._act_quit = QAction("Çıkış", self._menu)
        self._act_quit.triggered.connect(self.quit_requested.emit)
        self._menu.addAction(self._act_quit)

        self._tray.setContextMenu(self._menu)
        self._tray.activated.connect(self._on_activated)
        self.set_translation_running(translation_running)

    def set_translation_running(self, running: bool) -> None:
        if running:
            self._act_toggle_run.setText("⏸ Çeviriyi Durdur")
            self._tray.setToolTip("Oyun Altyazı Çevirmeni — Aktif (F9: Konumlandır)")
        else:
            self._act_toggle_run.setText("▶ Çeviriyi Başlat")
            self._tray.setToolTip("Oyun Altyazı Çevirmeni — Durduruldu")

    def show(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()

    def notify(self, title: str, message: str, timeout_ms: int = 3500) -> None:
        if self._tray.isVisible():
            self._tray.showMessage(title, message, self._icon, timeout_ms)

    def close(self) -> None:
        self._tray.hide()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.open_settings_requested.emit()
