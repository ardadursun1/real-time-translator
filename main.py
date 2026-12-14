"""Entry point: Per-Monitor DPI awareness, asyncio <-> Qt bridge (qasync) and the Phase 1-2 pipeline."""
from __future__ import annotations

import ctypes
import sys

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


DPI_AWARENESS = enable_per_monitor_dpi_awareness()

# Imports below intentionally follow DPI initialisation.
import argparse  # noqa: E402
import asyncio  # noqa: E402
import logging  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import qasync  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.capture import CaptureError, Region, RegionCapture  # noqa: E402
from core.context_manager import ContextManager  # noqa: E402
from core.debounce import (  # noqa: E402
    DebounceConfig, LineInterrupted, ScreenCleared, SegmentReady, SubtitleDebouncer,
)
from core.ocr.winrt_ocr import OcrUnavailableError, WinRtOcr, available_languages  # noqa: E402
from core.preprocess import ColorMode, PreprocessConfig, preprocess  # noqa: E402
from core.router import (  # noqa: E402
    RouterOutput, RoutingStrategy, TranslationRouter, build_providers_from_env,
)
from core.zero_cost_filter import DEFAULT_PROFILE, ZeroCostFilter  # noqa: E402
from ui.overlay import OverlayStyle, SubtitleOverlay  # noqa: E402
from ui.region_selector import (  # noqa: E402
    DEFAULT_SETTINGS_PATH, GlobalHotkeyFilter, LayoutSettings, RegionSelectorController,
    load_layout_settings, save_layout_settings,
)

logger = logging.getLogger("translator")

DEFAULT_FPS = 12
MIN_FPS, MAX_FPS = 1, 30
STATS_INTERVAL_S = 5.0
SIGNAL_POLL_MS = 200


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time game subtitle reader & click-through overlay (Phase 2)."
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
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help=f"Scan rate {MIN_FPS}-{MAX_FPS}. Default: {DEFAULT_FPS}")
    parser.add_argument("--lang", default=None, help="OCR language tag, e.g. en-US. Default: user profile language")
    parser.add_argument("--color", choices=[m.value for m in ColorMode], default=ColorMode.GRAY.value,
                        help="Subtitle colour mask. Default: gray (no mask)")
    parser.add_argument(
        "--style", choices=[s.value for s in OverlayStyle], default=None,
        help="Overlay visual style: 'band' (semi-transparent dark box) or 'outline' (thick black outline).",
    )
    parser.add_argument(
        "--profile", default=DEFAULT_PROFILE,
        help=f"Game profile name for isolated SQLite cache & glossary. Default: {DEFAULT_PROFILE}",
    )
    parser.add_argument(
        "--strategy",
        choices=[s.value for s in RoutingStrategy],
        default=RoutingStrategy.PROGRESSIVE.value,
        help="Multi-API execution strategy. Default: progressive",
    )
    parser.add_argument("--setup", action="store_true", help="Start directly in F9 Setup Mode.")
    parser.add_argument("--no-overlay", action="store_true", help="Disable the visual overlay (console only).")
    parser.add_argument("--stable-ms", type=int, default=DebounceConfig.stable_ms)
    parser.add_argument("--grace-ms", type=int, default=DebounceConfig.grace_ms)
    parser.add_argument("--no-early-commit", action="store_true", help="Disable the early sentence rule.")
    parser.add_argument("--list-langs", action="store_true", help="List installed OCR languages and exit.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logs and timing stats on stderr.")
    args = parser.parse_args(argv)

    if args.list_langs:
        return args
    if not MIN_FPS <= args.fps <= MAX_FPS:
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


def handle_events(
    events: list,
    overlay: SubtitleOverlay | None,
    zero_cost: ZeroCostFilter,
    router: TranslationRouter,
    bg_tasks: set[asyncio.Task],
) -> None:
    for event in events:
        if isinstance(event, SegmentReady):
            hit = zero_cost.lookup(event.text)
            if hit is not None:
                display_text = hit.translation
                print(
                    f"[{hit.layer.value} {hit.elapsed_ms:.2f}ms score={hit.score:.0f}] "
                    f"{event.text} -> {display_text}",
                    flush=True,
                )
                if overlay is not None:
                    overlay.set_text(display_text)
                router.context.record_turn(event.text, display_text)
            elif router.providers:
                def _on_router_update(out: RouterOutput) -> None:
                    tag = "REFINE" if out.is_refinement else "API"
                    print(
                        f"[{tag}:{out.provider_name} {out.latency_ms:.0f}ms "
                        f"score={out.judge_score} gen={out.generation_id}] "
                        f"{out.source_text} -> {out.translated_text}",
                        flush=True,
                    )
                    if overlay is not None:
                        overlay.set_text(out.translated_text)
                    zero_cost.learn(out.source_text, out.translated_text)

                task = asyncio.create_task(
                    router.translate_subtitle(event.text, on_update=_on_router_update)
                )
                bg_tasks.add(task)
                task.add_done_callback(bg_tasks.discard)
            else:
                display_text = event.full_text if not event.early else event.text
                print(f"[API_PENDING] {event.text}", flush=True)
                if overlay is not None:
                    overlay.set_text(display_text)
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


async def run_pipeline(args: argparse.Namespace, app: QApplication, stop: asyncio.Event) -> int:
    loop = asyncio.get_running_loop()
    first_run = not DEFAULT_SETTINGS_PATH.is_file() and args.roi_region is None
    layout = load_layout_settings(
        monitor_override=args.monitor,
        roi_override=args.roi_region,
        overlay_roi_override=args.overlay_region,
        style_override=args.style_enum,
    )
    if args.roi_region is not None or args.overlay_region is not None or args.style_enum is not None:
        save_layout_settings(layout)

    # dxcam/D3D and GDI objects stay on one dedicated thread; Qt/asyncio thread is never blocked.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
    capture: RegionCapture | None = None
    try:
        ocr = WinRtOcr(args.lang)
        capture = await loop.run_in_executor(
            executor, RegionCapture, layout.ocr_region, layout.monitor
        )
    except (OcrUnavailableError, CaptureError) as exc:
        logger.error("%s", exc)
        executor.shutdown(wait=True)
        return 2

    overlay: SubtitleOverlay | None = None
    selector: RegionSelectorController | None = None
    hotkey: GlobalHotkeyFilter | None = None
    pending_ocr_region: list[Region] = []

    if not args.no_overlay:
        overlay = SubtitleOverlay(
            region=layout.overlay_region,
            monitor_index=layout.monitor,
            style=layout.overlay_style,
        )

        def on_layout_committed(new_layout: LayoutSettings) -> None:
            if overlay is not None:
                overlay.set_region(new_layout.overlay_region, new_layout.monitor)
                overlay.clear_text()
            pending_ocr_region.append(new_layout.ocr_region)

        selector = RegionSelectorController(layout, on_commit=on_layout_committed)

        def on_f9_pressed() -> None:
            in_setup = selector.toggle_mode()
            if overlay is not None and in_setup:
                overlay.set_text("Kurulum Modu (F9): Kutuları konumlandırıp tekrar F9'a basın")
                overlay.set_region(selector.overlay_box.region, selector.settings.monitor)

        selector.overlay_box.region_changed.connect(
            lambda reg: overlay.set_region(reg, selector.settings.monitor) if overlay is not None else None
        )

        hotkey = GlobalHotkeyFilter(on_f9_pressed)
        hotkey.register()

        if args.setup or first_run:
            on_f9_pressed()

    prep_config = PreprocessConfig(color_mode=ColorMode(args.color))
    debouncer = SubtitleDebouncer(DebounceConfig(
        stable_ms=args.stable_ms, grace_ms=args.grace_ms, early_commit=not args.no_early_commit,
    ))
    zero_cost = ZeroCostFilter(game_profile=args.profile)
    context_mgr = ContextManager(game_profile=args.profile)
    providers = build_providers_from_env()
    router = TranslationRouter(
        providers=providers,
        strategy=RoutingStrategy(args.strategy),
        context_manager=context_mgr,
    )
    bg_tasks: set[asyncio.Task] = set()
    if providers:
        logger.info(
            "TranslationRouter ready: strategy=%s providers=%s",
            args.strategy, [p.name for p in providers],
        )
    else:
        logger.warning(
            "No API keys found in environment/.env; non-cached lines will log [API_PENDING]."
        )

    def grab_and_preprocess():
        frame = capture.grab_if_changed()
        return None if frame is None else preprocess(frame, prep_config)

    interval = 1.0 / args.fps
    stats = PipelineStats()
    logger.info(
        "Scanning at %d fps (F9: Setup/Game mode toggle, Ctrl+C: stop).",
        args.fps,
    )
    next_deadline = loop.time()
    try:
        while not stop.is_set():
            if pending_ocr_region:
                new_reg = pending_ocr_region.pop()
                pending_ocr_region.clear()
                await loop.run_in_executor(executor, capture.set_region, new_reg)

            if selector is not None and selector.is_setup_mode:
                await asyncio.sleep(interval)
                next_deadline = loop.time()
                continue

            started = time.perf_counter()
            image = await loop.run_in_executor(executor, grab_and_preprocess)
            if image is None:
                events = debouncer.tick(loop.time())
                stats.record_frame(None)
            else:
                try:
                    text = await ocr.extract_text(image)
                except OSError as exc:  # transient WinRT failure; treat as an unchanged frame
                    logger.warning("OCR failed on a frame: %s", exc)
                    text = None
                stats.record_frame((time.perf_counter() - started) * 1000)
                events = debouncer.tick(loop.time()) if text is None else debouncer.update(text, loop.time())
            handle_events(events, overlay, zero_cost, router, bg_tasks)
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
        for t in list(bg_tasks):
            t.cancel()
        await router.aclose()
        zero_cost.close()
        if hotkey is not None:
            hotkey.unregister()
        if selector is not None:
            selector.close()
        if overlay is not None:
            overlay.close()
        await loop.run_in_executor(executor, capture.close)
        executor.shutdown(wait=True)
        ocr.close()
    return 0


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(sys.argv[1:] if argv is None else argv)
    configure_logging(args.verbose)

    if args.list_langs:
        try:
            print("\n".join(available_languages()) or "(no OCR languages installed)")
        except OcrUnavailableError as exc:
            logger.error("%s", exc)
            return 2
        return 0

    logger.debug("DPI awareness: %s", DPI_AWARENESS)
    app = QApplication(sys.argv[:1])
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
