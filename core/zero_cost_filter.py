"""3-Layer Zero-Cost Pre-Filter with per-game isolated SQLite + in-memory LRU cache (<2 ms)."""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

def _resolve_default_actions_path() -> Path:
    local = Path("config/default_actions.json")
    if local.is_file():
        return local
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "config" / "default_actions.json"
        if bundled.is_file():
            return bundled
    return local


DEFAULT_ACTIONS_PATH = _resolve_default_actions_path()
DEFAULT_CACHE_DB_PATH = Path("data/cache.db")
DEFAULT_PROFILE = "default"
MAX_CACHE_ENTRIES = 2500
MAX_LEARN_WORDS = 8
FUZZY_MIN_SCORE = 90.0
NUM_TOKEN = "<NUM>"

_NUM_REGEX = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z_])")
_NUM_RESTORE_REGEX = re.compile(re.escape(NUM_TOKEN))
_SAFE_PROFILE_RE = re.compile(r"[^a-zA-Z0-9_]+")
_WHITESPACE_RE = re.compile(r"\s+")

_SINGLE_KEY = (
    r"(?:"
    r"F(?:[1-9]|1[0-2])"
    r"|Space(?:bar)?"
    r"|(?:Left\s+|Right\s+|L|R)?(?:Shift|Ctrl|Control|Alt)"
    r"|Tab|Enter|Return|Esc(?:ape)?|Backspace|Delete|Del|Insert|Ins|Home|End"
    r"|Page\s*(?:Up|Down)|PgUp|PgDn|Caps(?:\s*Lock)?"
    r"|(?:Up|Down|Left|Right)(?:\s+Arrow)?"
    r"|LMB|RMB|MMB|(?:Left|Right|Middle)\s+Mouse(?:\s+Button)?|Mouse\s*[1-5]"
    r"|Num\s*[0-9]"
    r"|LB|RB|LT|RT|LS|RS|L[1-3]|R[1-3]|DPad\s*(?:Up|Down|Left|Right)"
    r"|[A-Za-z0-9]"
    r")"
)
_KEY_GROUP = rf"\[?(?P<key>{_SINGLE_KEY}(?:\s*\+\s*{_SINGLE_KEY})?)\]?"
_ACTION_GROUP = r"(?P<action>[A-Za-z][A-Za-z0-9\s'\-]{0,45}?)"

_PROMPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "press_hold",
        re.compile(
            rf"^(?:press\s+and\s+hold|hold(?:\s+down)?)\s+{_KEY_GROUP}\s+to\s+{_ACTION_GROUP}[.!]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "tap_mash",
        re.compile(
            rf"^(?:mash|tap(?:\s+repeatedly)?)\s+{_KEY_GROUP}\s+to\s+{_ACTION_GROUP}[.!]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "release",
        re.compile(
            rf"^release\s+{_KEY_GROUP}\s+to\s+{_ACTION_GROUP}[.!]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "press",
        re.compile(
            rf"^(?:press|hit|push|use)\s+{_KEY_GROUP}\s+to\s+{_ACTION_GROUP}[.!]?$",
            re.IGNORECASE,
        ),
    ),
    (
        "bracket_prefix",
        re.compile(
            rf"^\[(?P<key>{_SINGLE_KEY}(?:\s*\+\s*{_SINGLE_KEY})?)\]\s*[:\-]?\s*(?:to\s+)?{_ACTION_GROUP}[.!]?$",
            re.IGNORECASE,
        ),
    ),
)

_PROMPT_TEMPLATES_TR: dict[str, str] = {
    "press": "{action} için [{key}] tuşuna bas",
    "press_hold": "{action} için [{key}] tuşuna basılı tut",
    "tap_mash": "{action} için [{key}] tuşuna art arda bas",
    "release": "{action} için [{key}] tuşunu bırak",
    "bracket_prefix": "[{key}] {action}",
}


class FilterLayer(str, Enum):
    REGEX_TEMPLATE = "L1:regex"
    EXACT_MASKED = "L2:masked"
    FUZZY_CACHE = "L3:fuzzy"


@dataclass(frozen=True)
class FilterHit:
    translation: str
    layer: FilterLayer
    score: float
    elapsed_ms: float
    matched_key: str
    missing_verb: str | None = None


def normalize_key(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip()).lower()


def mask_numbers(text: str) -> tuple[str, list[str]]:
    """Replace standalone numeric literals with <NUM> and return (masked_text, numbers)."""
    numbers: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        numbers.append(match.group(0))
        return NUM_TOKEN

    return _NUM_REGEX.sub(_replace, text.strip()), numbers


def unmask_numbers(template_tr: str, numbers: list[str]) -> str:
    """Substitute extracted numbers back into <NUM> placeholders sequentially."""
    if not numbers:
        return template_tr
    iterator = iter(numbers)
    return _NUM_RESTORE_REGEX.sub(lambda _: next(iterator, NUM_TOKEN), template_tr)


def _table_name_for_profile(profile: str) -> str:
    cleaned = _SAFE_PROFILE_RE.sub("_", profile.strip().lower()).strip("_") or DEFAULT_PROFILE
    return f"cache_{cleaned}"


def _capitalize_first(text: str) -> str:
    if not text:
        return text
    first = text[0]
    first_upper = "İ" if first == "i" else ("I" if first == "ı" else first.upper())
    return first_upper + text[1:]


class _AsyncSqlitePersistence:
    """Single background worker thread that persists RAM cache mutations into SQLite."""

    def __init__(self, db_path: Path, table_name: str, max_entries: int) -> None:
        self._db_path = db_path
        self._table = table_name
        self._max_entries = max_entries
        self._queue: queue.Queue[tuple[str, tuple] | None] = queue.Queue()
        self._closed = False
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"sqlite-writer-{table_name}", daemon=True
        )
        self._thread.start()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        from contextlib import closing

        with closing(self._connect()) as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    norm_key TEXT PRIMARY KEY,
                    source_template TEXT NOT NULL,
                    target_template TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def load_all(self) -> list[tuple[str, str, str]]:
        """Load up to max_entries ordered oldest -> newest so OrderedDict ends in LRU order."""
        from contextlib import closing

        with closing(self._connect()) as conn:
            cursor = conn.execute(
                f"""
                SELECT norm_key, source_template, target_template
                FROM (
                    SELECT norm_key, source_template, target_template, updated_at
                    FROM {self._table}
                    ORDER BY updated_at DESC
                    LIMIT ?
                )
                ORDER BY updated_at ASC
                """,
                (self._max_entries,),
            )
            return list(cursor.fetchall())

    def enqueue_upsert(
        self, norm_key: str, source_template: str, target_template: str, updated_at: float
    ) -> None:
        if not self._closed:
            self._queue.put(("upsert", (norm_key, source_template, target_template, updated_at)))

    def enqueue_delete(self, norm_key: str) -> None:
        if not self._closed:
            self._queue.put(("delete", (norm_key,)))

    def flush_and_close(self, timeout: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        conn = self._connect()
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    conn.commit()
                    break
                op, params = item
                try:
                    if op == "upsert":
                        conn.execute(
                            f"""
                            INSERT INTO {self._table} (norm_key, source_template, target_template, updated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(norm_key) DO UPDATE SET
                                source_template = excluded.source_template,
                                target_template = excluded.target_template,
                                updated_at = excluded.updated_at
                            """,
                            params,
                        )
                    elif op == "delete":
                        conn.execute(f"DELETE FROM {self._table} WHERE norm_key = ?", params)
                    if self._queue.empty():
                        conn.commit()
                except sqlite3.Error as exc:
                    logger.warning("SQLite cache write error (%s): %s", op, exc)
        finally:
            conn.close()


class ZeroCostFilter:
    """3-Layer Zero-Cost Pre-Filter operating purely in RAM during lookups (<2 ms)."""

    def __init__(
        self,
        game_profile: str = DEFAULT_PROFILE,
        actions_path: Path = DEFAULT_ACTIONS_PATH,
        db_path: Path = DEFAULT_CACHE_DB_PATH,
        max_entries: int = MAX_CACHE_ENTRIES,
        max_learn_words: int = MAX_LEARN_WORDS,
        fuzzy_threshold: float = FUZZY_MIN_SCORE,
    ) -> None:
        self.game_profile = game_profile
        self._actions_path = actions_path
        self._max_entries = max_entries
        self._max_learn_words = max_learn_words
        self._fuzzy_threshold = fuzzy_threshold

        self._actions: dict[str, str] = {}
        self._keys: dict[str, str] = {}
        self._seed_templates: dict[str, str] = {}
        self._load_actions_file()

        # OrderedDict[norm_key, tuple[source_template, target_template]]
        self._cache: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._table_name = _table_name_for_profile(game_profile)
        self._store = _AsyncSqlitePersistence(db_path, self._table_name, max_entries)
        self._warm_ram_cache()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def _load_actions_file(self) -> None:
        if not self._actions_path.is_file():
            logger.warning("Actions dictionary not found at %s", self._actions_path)
            return
        try:
            data = json.loads(self._actions_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse %s: %s", self._actions_path, exc)
            return
        if not isinstance(data, dict):
            return
        self._actions = {
            normalize_key(k): str(v).strip()
            for k, v in (data.get("actions") or {}).items()
            if k and v
        }
        self._keys = {
            normalize_key(k): str(v).strip()
            for k, v in (data.get("keys") or {}).items()
            if k and v
        }
        self._seed_templates = {
            str(k).strip(): str(v).strip()
            for k, v in (data.get("seed_templates") or {}).items()
            if k and v
        }

    def _warm_ram_cache(self) -> None:
        for src_tpl, tgt_tpl in self._seed_templates.items():
            masked_src, _ = mask_numbers(src_tpl)
            nkey = normalize_key(masked_src)
            self._cache[nkey] = (masked_src, tgt_tpl)

        for nkey, src_tpl, tgt_tpl in self._store.load_all():
            if nkey in self._cache:
                self._cache.move_to_end(nkey)
            self._cache[nkey] = (src_tpl, tgt_tpl)

        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

        logger.info(
            "ZeroCostFilter ready: profile=%s table=%s entries=%d verbs=%d",
            self.game_profile, self._table_name, len(self._cache), len(self._actions),
        )

    def lookup(self, text: str) -> FilterHit | None:
        """Short-circuit lookup across Layer 1 (Regex), Layer 2 (Masked Exact), Layer 3 (RapidFuzz)."""
        started = time.perf_counter()
        cleaned = text.strip()
        if not cleaned:
            return None

        # Layer 1: Regex Prompt Template Engine ("Press [Key] to [Action]", etc.)
        l1 = self._match_layer1_regex(cleaned, started)
        if l1 is not None and l1.missing_verb is None:
            return l1

        # Mask numbers once for Layer 2 & Layer 3
        masked_text, numbers = mask_numbers(cleaned)
        nkey = normalize_key(masked_text)

        # Layer 2: Automatic Number Masking + O(1) RAM dictionary lookup
        entry = self._cache.get(nkey)
        if entry is not None:
            self._cache.move_to_end(nkey)
            _, target_tpl = entry
            return FilterHit(
                translation=unmask_numbers(target_tpl, numbers),
                layer=FilterLayer.EXACT_MASKED,
                score=100.0,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                matched_key=nkey,
            )

        # Layer 3: RapidFuzz >=90% similarity over masked RAM keys
        if self._cache:
            match = process.extractOne(
                nkey,
                self._cache.keys(),
                scorer=fuzz.ratio,
                score_cutoff=self._fuzzy_threshold,
            )
            if match is not None:
                best_key, score, _ = match
                self._cache.move_to_end(best_key)
                _, target_tpl = self._cache[best_key]
                return FilterHit(
                    translation=unmask_numbers(target_tpl, numbers),
                    layer=FilterLayer.FUZZY_CACHE,
                    score=float(score),
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    matched_key=best_key,
                )

        return None

    def _match_layer1_regex(self, text: str, started: float) -> FilterHit | None:
        for kind, pattern in _PROMPT_PATTERNS:
            m = pattern.match(text)
            if m is None:
                continue
            raw_key = m.group("key").strip()
            raw_action = m.group("action").strip()
            norm_action = normalize_key(raw_action)
            # Strip leading article "the " if exact action isn't found
            action_tr = self._actions.get(norm_action)
            if action_tr is None and norm_action.startswith("the "):
                action_tr = self._actions.get(norm_action[4:])

            key_norm = normalize_key(raw_key)
            key_display = self._keys.get(key_norm, raw_key.upper() if len(raw_key) <= 4 else raw_key)
            if action_tr is None:
                return FilterHit(
                    translation="",
                    layer=FilterLayer.REGEX_TEMPLATE,
                    score=0.0,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    matched_key=norm_action,
                    missing_verb=norm_action,
                )
            template = _PROMPT_TEMPLATES_TR[kind]
            rendered = _capitalize_first(template.format(key=key_display, action=action_tr))
            if text.endswith(".") and not rendered.endswith("."):
                rendered += "."
            elif text.endswith("!") and not rendered.endswith("!"):
                rendered += "!"
            return FilterHit(
                translation=rendered,
                layer=FilterLayer.REGEX_TEMPLATE,
                score=100.0,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                matched_key=f"{kind}:{key_norm}:{norm_action}",
            )
        return None

    def learn(self, source_text: str, translated_text: str, *, force: bool = False) -> bool:
        """Auto-learn short UI/notification strings (<= 8 words) with number masking and LRU eviction."""
        src_clean = source_text.strip()
        tgt_clean = translated_text.strip()
        if not src_clean or not tgt_clean:
            return False

        word_count = len(_WHITESPACE_RE.split(src_clean))
        if not force and word_count > self._max_learn_words:
            return False

        masked_src, src_nums = mask_numbers(src_clean)
        masked_tgt = tgt_clean
        for num in src_nums:
            masked_tgt = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(num)}(?![A-Za-z0-9_])",
                NUM_TOKEN,
                masked_tgt,
                count=1,
            )

        nkey = normalize_key(masked_src)
        now = time.time()
        if nkey in self._cache:
            self._cache.move_to_end(nkey)
        self._cache[nkey] = (masked_src, masked_tgt)
        self._store.enqueue_upsert(nkey, masked_src, masked_tgt, now)

        while len(self._cache) > self._max_entries:
            evicted_key, _ = self._cache.popitem(last=False)
            self._store.enqueue_delete(evicted_key)

        return True

    def register_action_verb(self, verb_en: str, verb_tr: str, *, persist: bool = True) -> None:
        """Add a newly translated action verb to the Layer 1 dictionary and optionally persist JSON."""
        norm_v = normalize_key(verb_en)
        clean_tr = verb_tr.strip()
        if not norm_v or not clean_tr:
            return
        self._actions[norm_v] = clean_tr
        if not persist or not self._actions_path.parent.exists():
            return
        try:
            data = {}
            if self._actions_path.is_file():
                data = json.loads(self._actions_path.read_text(encoding="utf-8"))
            actions = data.setdefault("actions", {})
            actions[norm_v] = clean_tr
            fd, tmp = tempfile.mkstemp(dir=str(self._actions_path.parent), prefix=".act_", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, self._actions_path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not persist verb '%s' to %s: %s", norm_v, self._actions_path, exc)

    def close(self) -> None:
        self._store.flush_and_close()
