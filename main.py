"""Entry point: Per-Monitor DPI awareness, qasync bridge, System Tray, Settings UI & translation pipeline."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
_PROCESS_PER_MONITOR_DPI_AWARE = 2


def enable_per_monitor_dpi_awareness() -> str:
    """Must run before any window/Qt object is created. Returns the applied awareness level."""
    if sys.platform != "win32":
        return "unsupported-platform"
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    try:
        set_context = user32.SetProcessDpiAwarenessContext
        set_context.argtypes = [ctypes.c_void_p]
        set_context.restype = ctypes.c_bool
        if set_context(ctypes.c_void_p(_DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)):
            return "per-monitor-v2"
    except AttributeError:  # Windows < 10 1703
        pass
    try:
        if ctypes.WinDLL("shcore").SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE) == 0:
            return "per-monitor"
    except (AttributeError, OSError):
        pass
    return "system" if user32.SetProcessDPIAware() else "unaware"


def _ensure_working_directory() -> None:
    """When frozen into a Windows .exe, anchor relative config/data paths next to the executable."""
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).resolve().parent)


DPI_AWARENESS = enable_per_monitor_dpi_awareness()
_ensure_working_directory()

# Imports below intentionally follow DPI initialisation.
import argparse  # noqa: E402
import asyncio  # noqa: E402
import logging  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from logging.handlers import RotatingFileHandler  # noqa: E402

import qasync  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.capture import CaptureError, Region, RegionCapture  # noqa: E402
from core.context_manager import ContextManager  # noqa: E402
from core.debounce import (  # noqa: E402
    DebounceConfig, LineInterrupted, ScreenCleared, SegmentReady, SubtitleDebouncer, SubtitleMode,
)
from core.i18n import set_language, t  # noqa: E402
from core.ocr import (  # noqa: E402
    BaseOCR, OcrUnavailableError, WinRtOcr, available_languages, create_ocr_engine,
)
from core.preprocess import ColorMode, PreprocessConfig, TemporalStabilizer, preprocess  # noqa: E402
from core.router import (  # noqa: E402
    RouterOutput, RoutingStrategy, TranslationRouter, build_providers_from_settings,
)
from core.session_trace import SessionTraceLogger  # noqa: E402
from core.zero_cost_filter import ZeroCostFilter  # noqa: E402
from providers.ollama_provider import schedule_ollama_vram_unload_if_changed  # noqa: E402
from ui.ocr_preview import OcrDebugPreviewWindow  # noqa: E402
from ui.overlay import OverlayStyle, SubtitleOverlay  # noqa: E402
from ui.region_selector import (  # noqa: E402
    DEFAULT_SETTINGS_PATH,
    HOTKEY_ID_F9,
    HOTKEY_ID_F10,
    VK_F9,
    VK_F10,
    GlobalHotkeyFilter,
    LayoutSettings,
    RegionSelectorController,
    load_layout_settings,
    save_layout_settings,
)
from ui.settings_window import (  # noqa: E402
    AppSettings, SettingsWindow, SystemTrayController, create_app_icon,
    load_app_settings, save_app_settings,
)

logger = logging.getLogger("translator")

APP_LOG_PATH = Path("data/app.log")
INITIAL_TRANSLATION_RUNNING = False

MIN_FPS, MAX_FPS = 1, 30
STATS_INTERVAL_S = 5.0
SIGNAL_POLL_MS = 200
PAUSED_IDLE_SLEEP_S = 0.15


def _console_print(text: str) -> None:
    """Safe print that does not fail in --noconsole frozen Windows executables."""
    if sys.stdout is not None:
        try:
            print(text, flush=True)
        except OSError:
            pass


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time multi-API subtitle translator for on-screen media, streams, and games."
    )
    parser.add_argument(
        "--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="OCR capture region in physical pixels (optional; defaults to config/user_settings.json).",
    )
    parser.add_argument(
        "--overlay-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
        help="Translation display region in physical pixels (optional; defaults to saved settings).",
    )
    parser.add_argument("--monitor", type=int, default=None, help="Monitor index. Default: saved or 0")
    parser.add_argument("--fps", type=int, default=None, help=f"Scan rate {MIN_FPS}-{MAX_FPS}. Default: saved or 12")
    parser.add_argument("--lang", default=None, help="Source OCR language tag, e.g. en-US.")
    parser.add_argument(
        "--mode", choices=[m.value for m in SubtitleMode], default=None,
        help="Subtitle debounce mode ('game' for typewriter dialogue, 'video' for instant cuts).",
    )
    parser.add_argument("--ocr", choices=["winrt", "rapidocr"], default=None, help="OCR engine override.")
    parser.add_argument("--color", choices=[m.value for m in ColorMode], default=None,
                        help="Subtitle colour mask ('gray', 'bright', 'white', 'yellow').")
    parser.add_argument(
        "--stabilize", action="store_true", default=None,
        help="Enable multi-frame temporal stabilization before OCR.",
    )
    parser.add_argument(
        "--style", choices=[s.value for s in OverlayStyle], default=None,
        help="Overlay visual style ('band' or 'outline').",
    )
    parser.add_argument("--profile", default=None, help="Profile name for isolated cache & glossary.")
    parser.add_argument(
        "--strategy", choices=[s.value for s in RoutingStrategy], default=None,
        help="Multi-API execution strategy ('progressive', 'bounded_window', 'smart_single').",
    )
    parser.add_argument("--setup", action="store_true", help="Start directly in F9 Setup Mode.")
    parser.add_argument("--settings", action="store_true", help="Bring Settings window to front on startup (default when GUI enabled).")
    parser.add_argument("--minimized", action="store_true", help="Start hidden in the System Tray instead of showing Settings.")
    parser.add_argument("--no-overlay", action="store_true", help="Disable visual overlay, Settings GUI & tray (console only).")
    parser.add_argument("--stable-ms", type=int, default=DebounceConfig.stable_ms)
    parser.add_argument("--grace-ms", type=int, default=DebounceConfig.grace_ms)
    parser.add_argument("--no-early-commit", action="store_true", help="Disable the early sentence rule.")
    parser.add_argument("--list-langs", action="store_true", help="List installed Windows OCR languages and exit.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logs and timing stats on stderr.")
    args = parser.parse_args(argv)

    if args.list_langs:
        return args
    if args.fps is not None and not MIN_FPS <= args.fps <= MAX_FPS:
        parser.error(f"--fps must be between {MIN_FPS} and {MAX_FPS}.")
    if args.monitor is not None and args.monitor < 0:
        parser.error("--monitor must be >= 0.")
    try:
        args.roi_region = Region(*args.roi) if args.roi is not None else None
        args.overlay_region = Region(*args.overlay_roi) if args.overlay_roi is not None else None
    except ValueError as exc:
        parser.error(f"invalid region: {exc}")
    args.style_enum = OverlayStyle(args.style) if args.style is not None else None
    return args


class PipelineStats:
    def __init__(self) -> None:
        self.reset(time.perf_counter())

    def reset(self, now: float) -> None:
        self.started = now
        self.frames = 0
        self.ocr_runs = 0
        self.local_ms_total = 0.0
        self.local_ms_max = 0.0

    def record_frame(self, local_ms: float | None) -> None:
        self.frames += 1
        if local_ms is not None:
            self.ocr_runs += 1
            self.local_ms_total += local_ms
            self.local_ms_max = max(self.local_ms_max, local_ms)

    def maybe_log(self) -> None:
        now = time.perf_counter()
        elapsed = now - self.started
        if elapsed < STATS_INTERVAL_S:
            return
        avg = self.local_ms_total / self.ocr_runs if self.ocr_runs else 0.0
        logger.debug(
            "scan %.1f fps | OCR runs %d | local pipeline avg %.1f ms, max %.1f ms",
            self.frames / elapsed, self.ocr_runs, avg, self.local_ms_max,
        )
        self.reset(now)


def _resolve_provider_model(router: TranslationRouter, provider_name: str) -> str:
    for prov in router.providers:
        if prov.name == provider_name:
            return str(getattr(prov, "model", "") or "")
    return ""


def handle_events(
    events: list,
    overlay: SubtitleOverlay | None,
    zero_cost: ZeroCostFilter,
    router: TranslationRouter,
    bg_tasks: set[asyncio.Task],
    is_running: Callable[[], bool] = lambda: True,
    trace_logger: SessionTraceLogger | None = None,
    trace_context: dict[str, object] | None = None,
) -> None:
    meta = trace_context or {}
    sub_mode = str(meta.get("subtitle_mode", "game"))
    col_mode = str(meta.get("color_mode", "gray"))
    temp_stab = bool(meta.get("temporal_stabilization", False))
    raw_ocr = str(meta.get("ocr_raw", ""))

    for event in events:
        if isinstance(event, SegmentReady):
            ocr_raw_val = raw_ocr or event.full_text
            hit = zero_cost.lookup(event.text)
            if hit is not None:
                display_text = hit.translation
                _console_print(
                    f"[{hit.layer.value} {hit.elapsed_ms:.2f}ms score={hit.score:.0f}] "
                    f"{event.text} -> {display_text}"
                )
                if overlay is not None and is_running():
                    overlay.set_text(display_text)
                if trace_logger is not None:
                    trace_logger.record_event(
                        event="translation",
                        subtitle_mode=sub_mode,
                        color_mode=col_mode,
                        temporal_stabilization=temp_stab,
                        ocr_raw=ocr_raw_val,
                        ocr_clean=event.text,
                        source="cache",
                        provider=hit.layer.value,
                        model="",
                        latency_ms=hit.elapsed_ms,
                        translation=display_text,
                    )
            elif router.providers:
                gen_id = router.next_generation()

                def _on_router_update(
                    out: RouterOutput,
                    captured_raw: str = ocr_raw_val,
                    captured_sub_mode: str = sub_mode,
                    captured_col_mode: str = col_mode,
                    captured_temp_stab: bool = temp_stab,
                ) -> None:
                    if not is_running() or out.generation_id != router.generation_id:
                        return
                    if out.is_partial:
                        if overlay is not None:
                            if hasattr(overlay, "set_streaming_text"):
                                overlay.set_streaming_text(out.translated_text)
                            else:
                                overlay.set_text(out.translated_text)
                        return
                    tag = "REFINE" if out.is_refinement else "API"
                    _console_print(
                        f"[{tag}:{out.provider_name} {out.latency_ms:.0f}ms "
                        f"score={out.judge_score} gen={out.generation_id}] "
                        f"{out.source_text} -> {out.translated_text}"
                    )
                    if overlay is not None:
                        overlay.set_text(out.translated_text)
                    zero_cost.learn(out.source_text, out.translated_text)
                    if trace_logger is not None:
                        trace_logger.record_event(
                            event="translation",
                            subtitle_mode=captured_sub_mode,
                            color_mode=captured_col_mode,
                            temporal_stabilization=captured_temp_stab,
                            ocr_raw=captured_raw,
                            ocr_clean=out.source_text,
                            source="llm",
                            provider=out.provider_name,
                            model=_resolve_provider_model(router, out.provider_name),
                            latency_ms=out.latency_ms,
                            translation=out.translated_text,
                        )

                async def _translate_and_guard(
                    source_line: str,
                    expected_gen: int,
                    captured_raw: str = ocr_raw_val,
                    captured_sub_mode: str = sub_mode,
                    captured_col_mode: str = col_mode,
                    captured_temp_stab: bool = temp_stab,
                ) -> None:
                    res = await router.translate_subtitle(
                        source_line,
                        on_update=_on_router_update,
                        generation_id=expected_gen,
                    )
                    if res is None and expected_gen == router.generation_id and is_running():
                        logger.error(
                            "Translation failed across all configured providers (gen=%d) for line: %s",
                            expected_gen, source_line,
                        )
                        _console_print(f"[TRANSLATION_ERROR gen={expected_gen}] {source_line}")
                        if overlay is not None:
                            overlay.set_text(t("overlay.warn_error"))
                        if trace_logger is not None:
                            trace_logger.record_event(
                                event="error",
                                subtitle_mode=captured_sub_mode,
                                color_mode=captured_col_mode,
                                temporal_stabilization=captured_temp_stab,
                                ocr_raw=captured_raw,
                                ocr_clean=source_line,
                                source="llm",
                                provider=",".join(p.name for p in router.providers),
                                model="",
                                latency_ms=0.0,
                                translation="",
                                error_detail="all_providers_failed",
                            )

                task = asyncio.create_task(_translate_and_guard(event.text, gen_id))
                bg_tasks.add(task)
                task.add_done_callback(bg_tasks.discard)
            else:
                logger.warning(
                    "No API provider configured; cannot translate uncached subtitle: %s",
                    event.text,
                )
                _console_print(f"[NO_API_KEY] {event.text}")
                if overlay is not None and is_running():
                    overlay.set_text(t("overlay.warn_no_key"))
                if trace_logger is not None:
                    trace_logger.record_event(
                        event="error",
                        subtitle_mode=sub_mode,
                        color_mode=col_mode,
                        temporal_stabilization=temp_stab,
                        ocr_raw=ocr_raw_val,
                        ocr_clean=event.text,
                        source="llm",
                        provider="",
                        model="",
                        latency_ms=0.0,
                        translation="",
                        error_detail="no_api_provider_configured",
                    )
            logger.debug("segment line=%d early=%s full=%r", event.line_id, event.early, event.full_text)
        elif isinstance(event, LineInterrupted):
            router.next_generation()
            if overlay is not None:
                overlay.clear_text()
            logger.debug("line %d interrupted", event.line_id)
        elif isinstance(event, ScreenCleared):
            router.next_generation()
            if overlay is not None:
                overlay.clear_text()
            logger.debug("screen cleared (line %d)", event.line_id)


def _apply_cli_overrides(app_cfg: AppSettings, args: argparse.Namespace) -> bool:
    """Merge explicit CLI flags onto loaded AppSettings. Returns True if settings changed."""
    changed = False
    if args.fps is not None and args.fps != app_cfg.fps:
        app_cfg.fps = args.fps
        changed = True
    if args.lang is not None and args.lang != app_cfg.source_lang:
        app_cfg.source_lang = args.lang
        changed = True
    if args.mode is not None and args.mode != app_cfg.subtitle_mode:
        app_cfg.subtitle_mode = args.mode
        changed = True
    if args.ocr is not None and args.ocr != app_cfg.ocr_engine:
        app_cfg.ocr_engine = args.ocr
        changed = True
    if args.color is not None and args.color != app_cfg.color_mode:
        app_cfg.color_mode = args.color
        changed = True
    if args.stabilize is not None and bool(args.stabilize) != app_cfg.temporal_stabilization:
        app_cfg.temporal_stabilization = bool(args.stabilize)
        changed = True
    if args.style is not None and args.style != app_cfg.overlay_style:
        app_cfg.overlay_style = args.style
        changed = True
    if args.profile is not None and args.profile != app_cfg.active_profile:
        app_cfg.active_profile = args.profile
        changed = True
    if args.strategy is not None and args.strategy != app_cfg.strategy:
        app_cfg.strategy = args.strategy
        changed = True
    return changed


def _init_ocr_with_fallback(engine_name: str, source_lang: str | None) -> BaseOCR:
    try:
        return create_ocr_engine(engine_name, source_lang)
    except OcrUnavailableError as exc:
        if engine_name != "winrt":
            logger.warning("%s — falling back to WinRT Native OCR.", exc)
            return WinRtOcr(source_lang)
        if source_lang:
            logger.warning("%s — falling back to default Windows profile OCR language.", exc)
            return WinRtOcr(None)
        raise


async def run_pipeline(args: argparse.Namespace, app: QApplication, stop: asyncio.Event) -> int:
    loop = asyncio.get_running_loop()

    app_cfg = load_app_settings()
    cli_modified = _apply_cli_overrides(app_cfg, args)
    active_ui_lang = set_language(app_cfg.ui_language)
    logger.info("UI language initialized: preference=%s active=%s", app_cfg.ui_language, active_ui_lang)

    layout = load_layout_settings(
        monitor_override=args.monitor,
        roi_override=args.roi_region,
        overlay_roi_override=args.overlay_region,
        style_override=OverlayStyle(app_cfg.overlay_style),
    )
    if cli_modified or args.roi_region is not None or args.overlay_region is not None:
        save_layout_settings(layout)
        save_app_settings(app_cfg)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
    capture: RegionCapture | None = None
    try:
        ocr: BaseOCR = _init_ocr_with_fallback(app_cfg.ocr_engine, app_cfg.source_lang)
        capture = await loop.run_in_executor(
            executor, RegionCapture, layout.ocr_region, layout.monitor
        )
    except (OcrUnavailableError, CaptureError) as exc:
        logger.error("%s", exc)
        executor.shutdown(wait=True)
        return 2

    overlay: SubtitleOverlay | None = None
    ocr_preview: OcrDebugPreviewWindow | None = None
    selector: RegionSelectorController | None = None
    hotkey: GlobalHotkeyFilter | None = None
    hotkey_f10: GlobalHotkeyFilter | None = None
    tray: SystemTrayController | None = None
    settings_win: SettingsWindow | None = None
    trace_logger = SessionTraceLogger(enabled=app_cfg.session_trace_enabled)

    # GUI mode starts paused by design until user clicks Start Translation (CLI --no-overlay runs immediately)
    translation_running = bool(args.no_overlay) or INITIAL_TRANSLATION_RUNNING
    pending_ocr_region: list[Region] = []
    pending_settings: list[AppSettings] = []
    pending_detector_reset = False

    prep_config = PreprocessConfig(
        color_mode=ColorMode(app_cfg.color_mode),
        temporal_stabilize=app_cfg.temporal_stabilization,
    )
    stabilizer = TemporalStabilizer()
    debouncer = SubtitleDebouncer(DebounceConfig(
        mode=SubtitleMode(app_cfg.subtitle_mode),
        stable_ms=args.stable_ms,
        grace_ms=args.grace_ms,
        early_commit=not args.no_early_commit,
    ))
    zero_cost = ZeroCostFilter(game_profile=app_cfg.active_profile)
    context_mgr = ContextManager(
        game_profile=app_cfg.active_profile,
        window_size=app_cfg.context_window,
        source_lang=app_cfg.source_lang,
        target_lang=app_cfg.target_lang,
    )
    providers = build_providers_from_settings(app_cfg.providers, target_lang=app_cfg.target_lang)
    router = TranslationRouter(
        providers=providers,
        strategy=RoutingStrategy(app_cfg.strategy),
        context_manager=context_mgr,
    )
    bg_tasks: set[asyncio.Task] = set()

    if providers:
        logger.info(
            "TranslationRouter ready: strategy=%s profile=%s providers=%s",
            app_cfg.strategy, app_cfg.active_profile, [p.name for p in providers],
        )
    else:
        logger.warning(
            "No API keys configured yet; enter an API key in the Settings window."
        )

    if not args.no_overlay:
        overlay = SubtitleOverlay(
            region=layout.overlay_region,
            monitor_index=layout.monitor,
            style=OverlayStyle(app_cfg.overlay_style),
            font_size=app_cfg.font_size,
            visible=translation_running,
        )

        def on_layout_committed(new_layout: LayoutSettings) -> None:
            if overlay is not None:
                overlay.set_region(new_layout.overlay_region, new_layout.monitor)
                overlay.clear_text()
                if not translation_running:
                    overlay.hide()
            pending_ocr_region.append(new_layout.ocr_region)

        selector = RegionSelectorController(layout, on_commit=on_layout_committed)

        def set_translation_running(active: bool) -> None:
            nonlocal translation_running, pending_detector_reset
            if translation_running == active:
                return
            translation_running = active
            if not active:
                router.next_generation()
                for task in list(bg_tasks):
                    if not task.done():
                        task.cancel()
                bg_tasks.clear()
                debouncer.reset()
                if overlay is not None:
                    overlay.clear_text()
                    overlay.hide()
                logger.info("Translation pipeline PAUSED by user.")
            else:
                debouncer.reset()
                pending_detector_reset = True
                if overlay is not None:
                    overlay.clear_text()
                    overlay.show()
                    if selector is not None and selector.is_setup_mode:
                        overlay.set_text(t("overlay.setup_hint"))
                logger.info("Translation pipeline RESUMED by user.")

            if settings_win is not None:
                settings_win.set_translation_running(active)
            if tray is not None:
                tray.set_translation_running(active)

        def toggle_translation_running() -> None:
            set_translation_running(not translation_running)

        def on_f9_pressed() -> None:
            if selector is None:
                return
            in_setup = selector.toggle_mode()
            if overlay is not None:
                overlay.set_region(selector.overlay_box.region, selector.settings.monitor)
                if in_setup and translation_running:
                    overlay.set_text(t("overlay.setup_hint"))
                elif not translation_running:
                    overlay.clear_text()
                    overlay.hide()

        selector.overlay_box.region_changed.connect(
            lambda reg: overlay.set_region(reg, selector.settings.monitor) if overlay is not None else None
        )

        hotkey = GlobalHotkeyFilter(on_f9_pressed, hotkey_id=HOTKEY_ID_F9)
        hotkey.register(VK_F9)

        ocr_preview = OcrDebugPreviewWindow()
        if app_cfg.ocr_debug_preview:
            ocr_preview.set_preview_enabled(True)

        def on_f10_pressed() -> None:
            if not translation_running and trace_logger.last_snapshot is None:
                return
            trace_logger.bookmark_last_event(
                context_turns=router.context.history,
                fallback_mode=app_cfg.subtitle_mode,
                fallback_color_mode=app_cfg.color_mode,
                fallback_temporal_stab=app_cfg.temporal_stabilization,
                fallback_ocr_raw=ocr.last_raw_text,
                fallback_ocr_clean=ocr.last_clean_text,
            )
            logger.info("F10 bookmark written to %s", trace_logger.bookmarks_path)
            if settings_win is not None:
                settings_win.show_transient_feedback(t("feedback.bookmarked"))
            if overlay is not None and translation_running:
                overlay.flash_badge(t("overlay.badge_f10"))

        hotkey_f10 = GlobalHotkeyFilter(on_f10_pressed, hotkey_id=HOTKEY_ID_F10)
        hotkey_f10.register(VK_F10)

        settings_win = SettingsWindow(
            settings=app_cfg,
            on_toggle_f9=on_f9_pressed,
            translation_running=translation_running,
            logs_dir=trace_logger.logs_dir,
        )

        def on_ocr_preview_checkbox_toggled(enabled: bool) -> None:
            app_cfg.ocr_debug_preview = bool(enabled)
            if ocr_preview is not None:
                ocr_preview.set_preview_enabled(bool(enabled))

        def on_ocr_preview_user_closed() -> None:
            app_cfg.ocr_debug_preview = False
            if settings_win is not None:
                settings_win.set_ocr_preview_checked(False)
            try:
                save_app_settings(app_cfg)
            except OSError:
                pass

        ocr_preview.user_closed.connect(on_ocr_preview_user_closed)
        settings_win.ocr_preview_toggled.connect(on_ocr_preview_checkbox_toggled)
        settings_win.settings_saved.connect(pending_settings.append)
        settings_win.toggle_translation_requested.connect(toggle_translation_running)
        settings_win.window_closed.connect(stop.set)

        def open_settings_window() -> None:
            if settings_win is None:
                return
            if not settings_win.isVisible():
                settings_win.reload_settings(load_app_settings())
            settings_win.present()

        tray = SystemTrayController(translation_running=translation_running)
        tray.toggle_translation_requested.connect(toggle_translation_running)
        tray.open_settings_requested.connect(open_settings_window)
        tray.toggle_setup_requested.connect(on_f9_pressed)
        tray.quit_requested.connect(stop.set)
        tray.show()

        if args.setup:
            on_f9_pressed()
        if not args.minimized or args.settings:
            settings_win.present()

    interval = 1.0 / app_cfg.fps
    stats = PipelineStats()
    logger.info(
        "Pipeline initialized (running=%s, target_fps=%d, F9: positioner, Tray: controls).",
        translation_running, app_cfg.fps,
    )
    next_deadline = loop.time()
    try:
        while not stop.is_set():
            if pending_ocr_region:
                new_reg = pending_ocr_region.pop()
                pending_ocr_region.clear()

                def _update_region_and_stabilizer(reg=new_reg) -> None:
                    capture.set_region(reg)
                    stabilizer.reset()

                await loop.run_in_executor(executor, _update_region_and_stabilizer)

            if pending_detector_reset:
                pending_detector_reset = False

                def _reset_capture_and_stabilizer() -> None:
                    capture.reset_detector()
                    stabilizer.reset()

                await loop.run_in_executor(executor, _reset_capture_and_stabilizer)

            if pending_settings:
                new_cfg = pending_settings.pop()
                pending_settings.clear()
                interval = 1.0 / new_cfg.fps
                prep_config = PreprocessConfig(
                    color_mode=ColorMode(new_cfg.color_mode),
                    temporal_stabilize=new_cfg.temporal_stabilization,
                )
                debouncer.set_mode(SubtitleMode(new_cfg.subtitle_mode))

                new_style = OverlayStyle(new_cfg.overlay_style)
                if overlay is not None:
                    overlay.set_style_mode(new_style)
                    overlay.set_font_size(new_cfg.font_size)
                if selector is not None:
                    selector.set_overlay_style(new_style)

                if (new_cfg.ocr_engine, new_cfg.source_lang) != (app_cfg.ocr_engine, app_cfg.source_lang):
                    try:
                        new_ocr = _init_ocr_with_fallback(new_cfg.ocr_engine, new_cfg.source_lang)
                        ocr.close()
                        ocr = new_ocr
                    except OcrUnavailableError as exc:
                        logger.error("Could not switch OCR engine: %s", exc)

                if new_cfg.active_profile != app_cfg.active_profile:
                    zero_cost.close()
                    zero_cost = ZeroCostFilter(game_profile=new_cfg.active_profile)

                context_mgr.set_window_size(new_cfg.context_window)
                context_mgr.source_lang = new_cfg.source_lang
                context_mgr.target_lang = new_cfg.target_lang
                context_mgr.reload_glossary(new_cfg.active_profile)

                schedule_ollama_vram_unload_if_changed(
                    app_cfg.providers,
                    new_cfg.providers,
                    bg_tasks,
                )
                trace_logger.enabled = bool(new_cfg.session_trace_enabled)
                if ocr_preview is not None:
                    ocr_preview.set_preview_enabled(bool(new_cfg.ocr_debug_preview))

                await router.aclose()
                new_providers = build_providers_from_settings(
                    new_cfg.providers, target_lang=new_cfg.target_lang
                )
                router = TranslationRouter(
                    providers=new_providers,
                    strategy=RoutingStrategy(new_cfg.strategy),
                    context_manager=context_mgr,
                )
                app_cfg = new_cfg
                pending_detector_reset = True
                logger.info(
                    "Applied updated settings: fps=%d mode=%s ocr=%s strategy=%s profile=%s providers=%s",
                    app_cfg.fps, app_cfg.subtitle_mode, ocr.name, app_cfg.strategy, app_cfg.active_profile,
                    [p.name for p in new_providers],
                )
                set_language(new_cfg.ui_language)
                if tray is not None:
                    providers_label = ", ".join(p.name for p in new_providers) or t("tray.no_providers")
                    tray.notify(
                        t("tray.notify_applied_title"),
                        t("tray.notify_applied_msg", profile=app_cfg.active_profile, providers=providers_label),
                    )

            if not translation_running:
                try:
                    await asyncio.wait_for(stop.wait(), timeout=PAUSED_IDLE_SLEEP_S)
                except asyncio.TimeoutError:
                    pass
                next_deadline = loop.time()
                continue

            if selector is not None and selector.is_setup_mode:
                await asyncio.sleep(interval)
                next_deadline = loop.time()
                continue

            started = time.perf_counter()

            def _grab_step(cfg=prep_config):
                frame = capture.grab_if_changed()
                return None if frame is None else preprocess(frame, cfg, stabilizer=stabilizer)

            image = await loop.run_in_executor(executor, _grab_step)
            if image is None:
                events = debouncer.tick(loop.time())
                stats.record_frame(None)
                if ocr_preview is not None and ocr_preview.isVisible():
                    ocr_preview.update_state_only(debouncer.display_state)
            else:
                try:
                    text = await ocr.extract_text(image)
                except OSError as exc:  # transient WinRT failure; treat as an unchanged frame
                    logger.warning("OCR failed on a frame: %s", exc)
                    text = None
                stats.record_frame((time.perf_counter() - started) * 1000)
                if text is not None and ocr.was_last_garbage:
                    trace_logger.record_event(
                        event="ocr_garbage",
                        subtitle_mode=app_cfg.subtitle_mode,
                        color_mode=app_cfg.color_mode,
                        temporal_stabilization=app_cfg.temporal_stabilization,
                        ocr_raw=ocr.last_raw_text,
                        ocr_clean="",
                    )
                events = debouncer.tick(loop.time()) if text is None else debouncer.update(text, loop.time())
                if ocr_preview is not None and ocr_preview.isVisible():
                    ocr_preview.update_preview(
                        image,
                        ocr.last_raw_text,
                        ocr.last_clean_text,
                        debouncer.display_state,
                    )
            handle_events(
                events,
                overlay,
                zero_cost,
                router,
                bg_tasks,
                is_running=lambda: translation_running,
                trace_logger=trace_logger,
                trace_context={
                    "subtitle_mode": app_cfg.subtitle_mode,
                    "color_mode": app_cfg.color_mode,
                    "temporal_stabilization": app_cfg.temporal_stabilization,
                    "ocr_raw": ocr.last_raw_text,
                },
            )
            stats.maybe_log()

            next_deadline += interval
            delay = next_deadline - loop.time()
            if delay < 0:  # fell behind (slow OCR); do not try to catch up with a burst
                next_deadline = loop.time()
                delay = 0
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
    finally:
        for bg_task in list(bg_tasks):
            bg_task.cancel()
        await router.aclose()
        zero_cost.close()
        if settings_win is not None:
            settings_win.force_close()
        if tray is not None:
            tray.close()
        if hotkey_f10 is not None:
            hotkey_f10.unregister()
        if hotkey is not None:
            hotkey.unregister()
        if ocr_preview is not None:
            ocr_preview.force_close()
        if selector is not None:
            selector.close()
        if overlay is not None:
            overlay.close()
        await loop.run_in_executor(executor, capture.close)
        executor.shutdown(wait=True)
        ocr.close()
    return 0


def configure_logging(verbose: bool, log_file: Path = APP_LOG_PATH) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=2 * 1024 * 1024, backupCount=1, encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        pass

    if sys.stderr is not None:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(level)
        console_handler.setFormatter(fmt)
        root.addHandler(console_handler)

    if not root.handlers:
        root.addHandler(logging.NullHandler())


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(sys.argv[1:] if argv is None else argv)
    configure_logging(args.verbose)

    if args.list_langs:
        try:
            _console_print("\n".join(available_languages()) or "(no OCR languages installed)")
        except OcrUnavailableError as exc:
            logger.error("%s", exc)
            return 2
        return 0

    logger.debug("DPI awareness: %s", DPI_AWARENESS)
    app = QApplication(sys.argv[:1])
    app.setWindowIcon(create_app_icon())
    app.setQuitOnLastWindowClosed(False)
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    stop = asyncio.Event()

    signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(stop.set))
    # Qt's native loop starves Python signal handlers; a periodic no-op lets Ctrl+C get through.
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(SIGNAL_POLL_MS)

    with loop:
        return loop.run_until_complete(run_pipeline(args, app, stop))


if __name__ == "__main__":
    sys.exit(main())
