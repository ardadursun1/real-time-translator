"""Deterministic Local Judge (<2 ms) for scoring and ranking competing translation candidates."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from providers.base import ProviderTier, TranslationCandidate

SCORE_BASE = 100
BONUS_GLOSSARY_MATCH = 30
PENALTY_SOURCE_LEAK = -40
PENALTY_ABNORMAL_LENGTH = -30
PENALTY_CHATTER_OR_FORMAT = -20

LENGTH_RATIO_MIN = 0.85
LENGTH_RATIO_MAX = 1.35

_WORD_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü']+")
_CHATTER_RE = re.compile(
    r"(?:^|\b)(?:işte\s+çeviri\w*|çeviri\s*:|translation\s*:|here\s+is\s+the\s+translation|"
    r"not\s*:|note\s*:|açıklama\s*:|tabii\s*,|elbette\s*,)",
    re.IGNORECASE,
)

# Common English function/content words that should never leak untranslated into Turkish output
_ENGLISH_STOPWORDS = frozenset({
    "the", "and", "with", "from", "that", "this", "have", "your", "will", "what",
    "where", "when", "which", "there", "their", "about", "would", "could", "should",
    "before", "after", "into", "through", "between", "under", "again", "further",
    "then", "once", "here", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "only", "same", "than", "too", "very",
    "can", "just", "now", "you", "are", "was", "were", "been", "being", "does",
    "did", "doing", "because", "while", "during", "without", "within", "against",
})


@dataclass(frozen=True)
class JudgedCandidate:
    candidate: TranslationCandidate
    score: int
    reasons: tuple[str, ...]


class LocalJudge:
    """Deterministic sub-2ms translation quality judge."""

    def score_candidate(
        self,
        source_text: str,
        candidate: TranslationCandidate,
        glossary: dict[str, str] | None = None,
    ) -> JudgedCandidate:
        score = SCORE_BASE
        reasons: list[str] = []
        target_text = candidate.text.strip()
        src_clean = source_text.strip()
        active_glossary = glossary or {}

        # 1. Glossary & proper noun adherence: +30 points
        if active_glossary:
            matched_any = False
            violated = False
            for src_term, expected_tr in active_glossary.items():
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(src_term)}(?![A-Za-z0-9_])", src_clean, re.IGNORECASE):
                    matched_any = True
                    if expected_tr.lower() not in target_text.lower():
                        violated = True
                        break
            if matched_any and not violated:
                score += BONUS_GLOSSARY_MATCH
                reasons.append(f"+{BONUS_GLOSSARY_MATCH}:glossary")

        # 2. Untranslated source language word leakage: -40 points
        if self._has_source_leakage(src_clean, target_text, active_glossary):
            score += PENALTY_SOURCE_LEAK
            reasons.append(f"{PENALTY_SOURCE_LEAK}:source_leak")

        # 3. Abnormal character length ratio (<85% or >135%): -30 points
        if src_clean:
            ratio = len(target_text) / len(src_clean)
            if ratio < LENGTH_RATIO_MIN or ratio > LENGTH_RATIO_MAX:
                score += PENALTY_ABNORMAL_LENGTH
                reasons.append(f"{PENALTY_ABNORMAL_LENGTH}:length_ratio({ratio:.2f})")

        # 4. LLM chatter ("İşte çeviriniz:", "Not:") or broken formatting: -20 points
        if self._has_chatter_or_broken_format(target_text):
            score += PENALTY_CHATTER_OR_FORMAT
            reasons.append(f"{PENALTY_CHATTER_OR_FORMAT}:chatter_or_format")

        return JudgedCandidate(candidate=candidate, score=score, reasons=tuple(reasons))

    def select_best(
        self,
        source_text: str,
        candidates: list[TranslationCandidate],
        glossary: dict[str, str] | None = None,
        is_short_text: bool = False,
    ) -> tuple[JudgedCandidate, float]:
        """Score all candidates and return (winner, elapsed_ms) using tier tie-breaking."""
        if not candidates:
            raise ValueError("Cannot judge an empty candidate list.")
        started = time.perf_counter()
        judged = [self.score_candidate(source_text, c, glossary=glossary) for c in candidates]

        def _sort_key(item: JudgedCandidate) -> tuple[int, int, float]:
            # Tie-breaker: short text prefers FAST (e.g. DeepL), story dialogue prefers CONTEXT LLM
            preferred_tier = ProviderTier.FAST if is_short_text else ProviderTier.CONTEXT
            tier_priority = 1 if item.candidate.tier is preferred_tier else 0
            return (item.score, tier_priority, -item.candidate.latency_ms)

        winner = max(judged, key=_sort_key)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return winner, elapsed_ms

    @staticmethod
    def _has_source_leakage(
        source_text: str,
        target_text: str,
        glossary: dict[str, str],
    ) -> bool:
        if source_text.lower() == target_text.lower() and len(source_text.split()) >= 2:
            return True

        allowed_words = {
            w.lower()
            for term in list(glossary.keys()) + list(glossary.values())
            for w in _WORD_RE.findall(term)
        }
        src_words = {w.lower() for w in _WORD_RE.findall(source_text) if len(w) >= 3}
        tgt_words = [w.lower() for w in _WORD_RE.findall(target_text) if len(w) >= 3]
        if not tgt_words:
            return True

        leaked_stopwords = [
            w for w in tgt_words
            if w in _ENGLISH_STOPWORDS and w in src_words and w not in allowed_words
        ]
        if len(leaked_stopwords) >= 2 or (len(tgt_words) <= 4 and len(leaked_stopwords) >= 1):
            return True
        return False

    @staticmethod
    def _has_chatter_or_broken_format(target_text: str) -> bool:
        if _CHATTER_RE.search(target_text):
            return True
        if target_text.startswith(('"', "“", "```", "**")) and target_text.endswith(('"', "”", "```", "**")):
            return True
        if "\n\n" in target_text or target_text.count("\n") >= 3:
            return True
        return False
