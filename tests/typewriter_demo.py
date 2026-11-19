"""Manual test helper: shows subtitle-like text typed letter by letter and prints the matching --roi.

Run from the project root:  .venv\\Scripts\\python.exe -m tests.typewriter_demo
"""
from __future__ import annotations

import argparse
import sys

from main import enable_per_monitor_dpi_awareness  # noqa: F401  (import applies DPI awareness)

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QLabel

DEFAULT_LINES = (
    "Press E to interact",
    "You gained 420 XP",
    "Press the old lever to open the gate.",
    "You made it. Now we can finally rest before the long road ahead.",
    "Where did the merchant go?",
)
WINDOW_WIDTH, WINDOW_HEIGHT = 1000, 120
BOTTOM_MARGIN = 120
HOLD_MS = 2500
BLANK_MS = 800


class TypewriterWindow(QLabel):
    def __init__(self, lines: list[str], char_ms: int) -> None:
        super().__init__()
        self._lines = lines
        self._line_index = 0
        self._char_index = 0
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setFixedSize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFont(QFont("Segoe UI", 22, QFont.Weight.DemiBold))
        self.setStyleSheet("background:#151515; color:#ffffff; padding:8px;")
        self._timer = QTimer(self, interval=char_ms)
        self._timer.timeout.connect(self._type_next_char)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def start(self) -> None:
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        self.move(geo.x() + (geo.width() - WINDOW_WIDTH) // 2, geo.bottom() - WINDOW_HEIGHT - BOTTOM_MARGIN)
        self.show()
        self._print_roi()
        self._timer.start()

    def _print_roi(self) -> None:
        screen = self.screen()
        ratio = screen.devicePixelRatio()
        top_left = self.mapToGlobal(QPoint(0, 0)) - screen.geometry().topLeft()
        x, y = round(top_left.x() * ratio), round(top_left.y() * ratio)
        w, h = round(self.width() * ratio), round(self.height() * ratio)
        print(f"Screen: {screen.name()} (scale {ratio:.2f})")
        print(f"Run in another terminal:\n  .venv\\Scripts\\python.exe main.py --roi {x} {y} {w} {h}")
        print("Press Esc on the demo window to quit.", flush=True)

    def _type_next_char(self) -> None:
        line = self._lines[self._line_index]
        self._char_index += 1
        self.setText(line[: self._char_index])
        if self._char_index >= len(line):
            self._timer.stop()
            QTimer.singleShot(HOLD_MS, self._blank)

    def _blank(self) -> None:
        self.setText("")
        self._line_index = (self._line_index + 1) % len(self._lines)
        self._char_index = 0
        QTimer.singleShot(BLANK_MS, self._timer.start)


def main() -> int:
    parser = argparse.ArgumentParser(description="Typewriter subtitle demo window.")
    parser.add_argument("--char-ms", type=int, default=45, help="Delay per character (ms). Default: 45")
    parser.add_argument("lines", nargs="*", help="Custom lines to type.")
    args = parser.parse_args()
    if args.char_ms <= 0:
        parser.error("--char-ms must be positive.")

    app = QApplication(sys.argv[:1])
    window = TypewriterWindow(args.lines or list(DEFAULT_LINES), args.char_ms)
    window.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
