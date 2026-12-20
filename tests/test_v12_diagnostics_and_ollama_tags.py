from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx
import numpy as np
from PySide6.QtWidgets import QApplication

from build import FORBIDDEN_BUNDLED_FILES
from core.context_manager import ContextManager
from core.debounce import DebounceConfig, SegmentReady, SubtitleDebouncer, SubtitleMode
from core.i18n import set_language
from core.router import RoutingStrategy, TranslationRouter
from core.session_trace import SessionTraceLogger
from core.zero_cost_filter import ZeroCostFilter
from main import handle_events
from providers.ollama_provider import (
    OllamaProvider,
    fetch_ollama_models,
    parse_ollama_tags_response,
    schedule_ollama_vram_unload_if_changed,
)
from ui.ocr_preview import OcrDebugPreviewWindow
from ui.settings_window import AppSettings, SettingsWindow, load_app_settings


class OllamaDiscoveryAndVramUnloadTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])

    async def test_api_tags_parsing_and_silent_offline_fallback(self) -> None:
        tags_payload = {
            "models": [
                {"name": "gemma3:4b-it-qat", "size": 3100000000},
                {"name": "qwen2.5:7b", "size": 4700000000},
                {"name": "gemma3:4b-it-qat"},  # duplicate ignored
                {"invalid": True},
            ]
        }
        self.assertEqual(
            parse_ollama_tags_response(tags_payload),
            ["gemma3:4b-it-qat", "qwen2.5:7b"],
        )

        # 1) Online mock /api/tags
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=tags_payload))
        ) as online_client:
            discovered = await fetch_ollama_models("http://127.0.0.1:11434", client=online_client)
        self.assertEqual(discovered, ["gemma3:4b-it-qat", "qwen2.5:7b"])

        # 2) Offline / connection refused -> returns [] without raising
        def _offline_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=req)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_offline_handler)) as offline_client:
            fallback = await fetch_ollama_models("http://127.0.0.1:11434", client=offline_client)
        self.assertEqual(fallback, [])

        # 3) Non-local plain HTTP URL rejected for security
        self.assertEqual(await fetch_ollama_models("http://192.168.1.50:11434"), [])

    def test_settings_window_editable_combo_refresh_preserves_custom_model_when_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            cfg = AppSettings()
            cfg.providers["ollama"]["model"] = "custom-sub-model:4b"

            # First simulate online discovery returning 2 installed models
            win = SettingsWindow(
                settings=cfg,
                settings_path=base / "user_settings.json",
                profiles_dir=base / "profiles",
                logs_dir=base / "logs",
                ollama_fetcher=lambda _url: ["gemma3:4b-it-qat", "qwen2.5:7b"],
            )
            try:
                self.assertTrue(win._ollama_model_combo.isEditable())
                self.assertEqual(win._ollama_model_combo.currentText(), "custom-sub-model:4b")

                win.refresh_ollama_models()
                deadline = time.monotonic() + 2.0
                while win._ollama_model_combo.count() < 3 and time.monotonic() < deadline:
                    self._app.processEvents()
                    time.sleep(0.01)

                items = [win._ollama_model_combo.itemText(i) for i in range(win._ollama_model_combo.count())]
                self.assertIn("gemma3:4b-it-qat", items)
                self.assertIn("qwen2.5:7b", items)
                # Existing saved/typed model name stays selected
                self.assertEqual(win._ollama_model_combo.currentText(), "custom-sub-model:4b")

                # Now simulate Ollama going offline ([] returned) while user typed a manual model
                win._ollama_fetcher = lambda _url: []
                win._ollama_model_combo.setCurrentText("manual-typed:3b")
                win.refresh_ollama_models()
                time.sleep(0.05)
                self._app.processEvents()
                self.assertEqual(win._ollama_model_combo.currentText(), "manual-typed:3b")
            finally:
                win.force_close()

    async def test_model_switch_sends_keep_alive_zero_to_evict_previous_model_from_vram(self) -> None:
        captured_requests: list[dict[str, object]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured_requests.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"done": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            bg_tasks: set[asyncio.Task] = set()
            old_cfg = {
                "ollama": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:11434",
                    "model": "gemma3:4b-it-qat",
                }
            }
            same_cfg = {
                "ollama": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:11434",
                    "model": "gemma3:4b-it-qat",
                }
            }
            switched_cfg = {
                "ollama": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:11434",
                    "model": "qwen2.5:7b",
                }
            }

            # Unchanged model -> no VRAM unload request
            no_task = schedule_ollama_vram_unload_if_changed(old_cfg, same_cfg, bg_tasks, client=client)
            self.assertIsNone(no_task)
            self.assertEqual(captured_requests, [])

            # Model switched (gemma3:4b-it-qat -> qwen2.5:7b) -> evicts gemma3:4b-it-qat with keep_alive=0
            unload_task = schedule_ollama_vram_unload_if_changed(
                old_cfg, switched_cfg, bg_tasks, client=client
            )
            self.assertIsNotNone(unload_task)
            assert unload_task is not None
            self.assertTrue(await unload_task)

        self.assertEqual(len(captured_requests), 1)
        self.assertEqual(captured_requests[0]["model"], "gemma3:4b-it-qat")
        self.assertEqual(captured_requests[0]["keep_alive"], 0)
        self.assertEqual(captured_requests[0]["messages"], [])


class OcrDebugPreviewAndCloseSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])

    def test_preview_throttle_debouncer_state_labels_and_close_checkbox_sync(self) -> None:
        debouncer = SubtitleDebouncer(DebounceConfig(mode=SubtitleMode.VIDEO))
        self.assertEqual(debouncer.display_state, "IDLE")
        debouncer.update("First video frame", 0.00)
        self.assertEqual(debouncer.display_state, "VIDEO_CONFIRM")
        debouncer.update("First video frame", 0.08)
        self.assertEqual(debouncer.display_state, "STABLE")

        preview = OcrDebugPreviewWindow(min_interval_ms=180)
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            cfg = AppSettings(ocr_debug_preview=True)
            win = SettingsWindow(
                settings=cfg,
                settings_path=base / "user_settings.json",
                profiles_dir=base / "profiles",
                logs_dir=base / "logs",
            )
            try:
                preview.user_closed.connect(lambda: win.set_ocr_preview_checked(False))

                # Hidden preview performs zero image work
                sample = np.full((60, 200), 255, dtype=np.uint8)
                self.assertFalse(preview.update_preview(sample, "raw", "clean", "IDLE"))

                # Show preview -> first frame renders, immediate second frame within 180ms is throttled
                preview.set_preview_enabled(True)
                self.assertTrue(win._ocr_preview_chk.isChecked())
                self.assertTrue(preview.update_preview(sample, "| Hello ■", "Hello", "VIDEO_CONFIRM"))
                self.assertIn("VIDEO_CONFIRM", preview._status_label.text())
                self.assertFalse(preview.update_preview(sample, "| Hello ■", "Hello", "STABLE"))
                self.assertIn("STABLE", preview._status_label.text())

                # User clicks X on preview window -> hides and unchecks Settings checkbox in sync
                preview.close()
                self.assertFalse(preview.isVisible())
                self.assertFalse(win._ocr_preview_chk.isChecked())
            finally:
                preview.force_close()
                win.force_close()


class SessionTraceAndF10BookmarkTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication(sys.argv[:1])

    async def test_session_trace_jsonl_schema_size_rotation_and_f10_context_bookmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            trace_file = base / "logs" / "session_trace.jsonl"
            bookmark_file = base / "logs" / "bookmarked_errors.jsonl"
            cache_db = base / "cache.db"

            trace = SessionTraceLogger(
                enabled=True,
                trace_path=trace_file,
                bookmarks_path=bookmark_file,
                max_bytes=4096,
            )

            # 1) End-to-end LLM translation + cache hit + ocr_garbage events
            def _ollama_ok(_req: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "Kapıyı kilitle!"}, "done": True},
                )

            zf = ZeroCostFilter(game_profile="trace_test", db_path=cache_db)
            try:
                ctx = ContextManager(game_profile="trace_test", window_size=3)
                ctx.record_turn("Someone is coming.", "Birisi geliyor.")
                ctx.record_turn("Hide the map!", "Haritayı sakla!")

                async with httpx.AsyncClient(transport=httpx.MockTransport(_ollama_ok)) as client:
                    ollama = OllamaProvider(
                        model="gemma3:4b-it-qat",
                        stream_enabled=False,
                        client=client,
                    )
                    router = TranslationRouter(
                        [ollama],
                        strategy=RoutingStrategy.SMART_SINGLE,
                        context_manager=ctx,
                    )
                    bg_tasks: set[asyncio.Task] = set()
                    ev = SegmentReady("Lock the door!", "Lock the door!", line_id=1, early=False)
                    handle_events(
                        [ev],
                        None,
                        zf,
                        router,
                        bg_tasks,
                        trace_logger=trace,
                        trace_context={
                            "subtitle_mode": "video",
                            "color_mode": "bright",
                            "temporal_stabilization": True,
                            "ocr_raw": "| Lock the door! ■",
                        },
                    )
                    await asyncio.gather(*list(bg_tasks))

                    # Duplicate consecutive ocr_garbage is deduplicated to 1 entry
                    trace.record_event(
                        event="ocr_garbage",
                        subtitle_mode="video",
                        color_mode="bright",
                        temporal_stabilization=True,
                        ocr_raw="||| ~^*",
                    )
                    self.assertIsNone(
                        trace.record_event(
                            event="ocr_garbage",
                            subtitle_mode="video",
                            color_mode="bright",
                            temporal_stabilization=True,
                            ocr_raw="||| ~^*",
                        )
                    )

                    # Re- record the translation then press F10 bookmark -> captures last 2 context turns
                    handle_events(
                        [ev],
                        None,
                        zf,
                        router,
                        bg_tasks,
                        trace_logger=trace,
                        trace_context={
                            "subtitle_mode": "video",
                            "color_mode": "bright",
                            "temporal_stabilization": True,
                            "ocr_raw": "| Lock the door! ■",
                        },
                    )
                    bookmarked = trace.bookmark_last_event(context_turns=router.context.history)
                    await router.aclose()
            finally:
                zf.close()

            required_keys = {
                "timestamp",
                "event",
                "subtitle_mode",
                "color_mode",
                "temporal_stabilization",
                "ocr_raw",
                "ocr_clean",
                "source",
                "provider",
                "model",
                "latency_ms",
                "translation",
                "error_detail",
            }
            trace_lines = [
                json.loads(line)
                for line in trace_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(trace_lines), 4)  # llm translation, ocr_garbage, cache translation, bookmark
            for rec in trace_lines:
                self.assertTrue(required_keys.issubset(rec.keys()))

            self.assertEqual(trace_lines[0]["source"], "llm")
            self.assertEqual(trace_lines[0]["provider"], "ollama")
            self.assertEqual(trace_lines[0]["model"], "gemma3:4b-it-qat")
            self.assertEqual(trace_lines[0]["ocr_raw"], "| Lock the door! ■")
            self.assertEqual(trace_lines[0]["ocr_clean"], "Lock the door!")
            self.assertEqual(trace_lines[0]["translation"], "Kapıyı kilitle!")

            self.assertEqual(trace_lines[1]["event"], "ocr_garbage")
            self.assertEqual(trace_lines[2]["source"], "cache")

            # Verify F10 bookmarked_errors.jsonl snapshot + last 2 rolling context lines
            bm_lines = [
                json.loads(line)
                for line in bookmark_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(bm_lines), 1)
            self.assertEqual(bm_lines[0]["event"], "bookmark")
            self.assertEqual(bm_lines[0]["translation"], "Kapıyı kilitle!")
            self.assertEqual(len(bm_lines[0]["recent_context"]), 2)
            self.assertEqual(bm_lines[0]["recent_context"][-1]["source"], "Lock the door!")
            self.assertEqual(bm_lines[0]["recent_context"], bookmarked["recent_context"])

            # 2) Verify max_bytes rotation creates .jsonl.1 and bounds active file size
            for idx in range(40):
                trace.record_event(
                    event="translation",
                    subtitle_mode="game",
                    color_mode="gray",
                    temporal_stabilization=False,
                    ocr_raw=f"Long dialogue line number {idx} " * 4,
                    ocr_clean=f"Long dialogue line number {idx}",
                    source="llm",
                    provider="ollama",
                    model="qwen2.5:7b",
                    latency_ms=120.5,
                    translation=f"Uzun diyalog satırı numara {idx}",
                )
            rotated_backup = trace_file.with_suffix(".jsonl.1")
            self.assertTrue(rotated_backup.is_file())
            self.assertLessEqual(trace_file.stat().st_size, 4096)

    def test_legacy_config_compatibility_and_logs_exclusion_guards(self) -> None:
        # Security & packaging guard: logs/ must be in .gitignore and build.py FORBIDDEN_BUNDLED_FILES
        gitignore_lines = {
            line.strip() for line in Path(".gitignore").read_text(encoding="utf-8").splitlines()
        }
        self.assertIn("logs/", gitignore_lines)
        self.assertIn(Path("logs"), FORBIDDEN_BUNDLED_FILES)
        self.assertIn(Path("logs/session_trace.jsonl"), FORBIDDEN_BUNDLED_FILES)
        self.assertIn(Path("logs/bookmarked_errors.jsonl"), FORBIDDEN_BUNDLED_FILES)

        # Legacy v1.0/v1.1 user_settings.json without ocr_debug_preview or session_trace_enabled
        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            settings_path = base / "user_settings.json"
            settings_path.write_text(json.dumps({"ui_language": "en", "fps": 12}), encoding="utf-8")

            loaded = load_app_settings(settings_path)
            self.assertFalse(loaded.ocr_debug_preview)
            self.assertTrue(loaded.session_trace_enabled)

            set_language("tr")
            win = SettingsWindow(
                settings=loaded,
                settings_path=settings_path,
                profiles_dir=base / "profiles",
                logs_dir=base / "logs",
            )
            try:
                self.assertFalse(win._ocr_preview_chk.isChecked())
                self.assertTrue(win._session_trace_chk.isChecked())
                win._ocr_preview_chk.setChecked(True)
                win._session_trace_chk.setChecked(False)
                win._on_save_clicked()

                reloaded = load_app_settings(settings_path)
                self.assertTrue(reloaded.ocr_debug_preview)
                self.assertFalse(reloaded.session_trace_enabled)
            finally:
                win.force_close()
                set_language("auto")


if __name__ == "__main__":
    unittest.main()
