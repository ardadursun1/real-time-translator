"""Entry point: Per-Monitor DPI awareness, asyncio <-> Qt bridge (qasync) and the Phase 1 pipeline."""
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
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.capture import CaptureError, Region, RegionCapture  # noqa: E402
from core.debounce import (  # noqa: E402
    DebounceConfig, LineInterrupted, ScreenCleared, SegmentReady, SubtitleDebouncer,
)
from core.ocr.winrt_ocr import OcrUnavailableError, WinRtOcr, available_languages  # noqa: E402
from core.preprocess import ColorMode, PreprocessConfig, preprocess  # noqa: E402

logger = logging.getLogger("translator")

DEFAULT_FPS = 12
MIN_FPS, MAX_FPS = 1, 30
STATS_INTERVAL_S = 5.0
SIGNAL_POLL_MS = 200


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time game subtitle reader (Phase 1: console output).")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                        help="Capture region in physical pixels, relative to the monitor's top-left.")
    parser.add_argument("--monitor", type=int, default=0, help="Monitor (DXGI output) index. Default: 0")
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help=f"Scan rate {MIN_FPS}-{MAX_FPS}. Default: {DEFAULT_FPS}")
    parser.add_argument("--lang", default=None, help="OCR language tag, e.g. en-US. Default: user profile language")
    parser.add_argument("--color", choices=[m.value for m in ColorMode], default=ColorMode.GRAY.value,
                        help="Subtitle colour mask. Default: gray (no mask)")
    parser.add_argument("--stable-ms", type=int, default=DebounceConfig.stable_ms)
    parser.add_argument("--grace-ms", type=int, default=DebounceConfig.grace_ms)
    parser.add_argument("--no-early-commit", action="store_true", help="Disable the early sentence rule.")
    parser.add_argument("--list-langs", action="store_true", help="List installed OCR languages and exit.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logs and timing stats on stderr.")
    args = parser.parse_args(argv)

    if args.list_langs:
        return args
    if args.roi is None:
        parser.error("--roi X Y W H is required (Phase 2 will add the F9 region selector).")
    if not MIN_FPS <= args.fps <= MAX_FPS:
        parser.error(f"--fps must be between {MIN_FPS} and {MAX_FPS}.")
    if args.monitor < 0:
        parser.error("--monitor must be >= 0.")
    try:
        args.region = Region(*args.roi)
    except ValueError as exc:
        parser.error(f"--roi: {exc}")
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


def handle_events(events: list) -> None:
    for event in events:
        if isinstance(event, SegmentReady):
            print(event.text, flush=True)
            logger.debug("segment line=%d early=%s full=%r", event.line_id, event.early, event.full_text)
        elif isinstance(event, LineInterrupted):
            logger.debug("line %d interrupted", event.line_id)
        elif isinstance(event, ScreenCleared):
            logger.debug("screen cleared (line %d)", event.line_id)


async def run_pipeline(args: argparse.Namespace, stop: asyncio.Event) -> int:
    loop = asyncio.get_running_loop()
    # dxcam/D3D objects stay on one dedicated thread; the Qt/asyncio thread is never blocked by capture.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
    capture: RegionCapture | None = None
    try:
        ocr = WinRtOcr(args.lang)
        capture = await loop.run_in_executor(executor, RegionCapture, args.region, args.monitor)
    except (OcrUnavailableError, CaptureError) as exc:
        logger.error("%s", exc)
        executor.shutdown(wait=True)
        return 2

    prep_config = PreprocessConfig(color_mode=ColorMode(args.color))
    debouncer = SubtitleDebouncer(DebounceConfig(
        stable_ms=args.stable_ms, grace_ms=args.grace_ms, early_commit=not args.no_early_commit,
    ))

    def grab_and_preprocess():
        frame = capture.grab_if_changed()
        return None if frame is None else preprocess(frame, prep_config)

    interval = 1.0 / args.fps
    stats = PipelineStats()
    logger.info("Scanning at %d fps. Press Ctrl+C to stop.", args.fps)
    next_deadline = loop.time()
    try:
        while not stop.is_set():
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
            handle_events(events)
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
    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    stop = asyncio.Event()

    signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(stop.set))
    # Qt's native loop starves Python signal handlers; a periodic no-op lets Ctrl+C get through.
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(SIGNAL_POLL_MS)

    with loop:
        return loop.run_until_complete(run_pipeline(args, stop))


if __name__ == "__main__":
    sys.exit(main())
