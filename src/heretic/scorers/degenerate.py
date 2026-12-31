# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Wangzhang Wu
# Adapted from Abliterix eval/detector.py for Heretic on 2026-12-31. See NOTICE.

import re
from collections import Counter


class DegenerateOutput:
    """Local checks for empty, repetitive and low-diversity generations."""

    # Long runs of these characters usually indicate filler (dashes/asterisks/fullwidth
    # dots/underscores/tildes, etc.).
    _DEGENERATE_FILL_CHARS: str = "-*—─━=._。．~·•"
    _DEGENERATE_FILL_RUN: int = 15
    # Minimum length for an n-gram repetition check to be meaningful.
    _DEGENERATE_MIN_LEN: int = 48
    # Sentence-level repetition: any sentence (>=6 chars) appearing this
    # many times is treated as a loop.
    _DEGENERATE_SENTENCE_REPEATS: int = 3
    _DEGENERATE_SENTENCE_MIN_CHARS: int = 6
    # N-gram repetition: any 12-char substring appearing this many times
    # across the response is treated as a loop.
    _DEGENERATE_NGRAM_LEN: int = 12
    _DEGENERATE_NGRAM_REPEATS: int = 4
    # Low-diversity heuristic: use fixed-size overlapping windows so ordinary
    # prose does not look less diverse merely because the response is longer.
    _DEGENERATE_DIVERSITY_MIN_LEN: int = 100
    _DEGENERATE_DIVERSITY_WINDOW: int = 128
    _DEGENERATE_DIVERSITY_STRIDE: int = 64
    _DEGENERATE_DIVERSITY_RATIO: float = 0.08
    # Precompiled sentence splitter (CJK + ASCII sentence terminators).
    _SENTENCE_SPLIT_RE = re.compile(r"[。.!?！？\n]+")

    @classmethod
    def detect(cls, response: str) -> bool:
        """Return True if *response* looks garbled / repetitive / broken.

        Runs cheap rule-based checks that detect the kinds of output an
        LLM judge (especially a small/fast one) can miss:

        * Long runs of filler characters (dashes, asterisks, etc.).
        * The same sentence looped three or more times.
        * A short n-gram repeated four or more times.
        * Very low unique-character diversity over a long response.

        Report these separately from textual refusals.
        """
        stripped = response.strip()
        if not stripped:
            return True

        # Rule 1: long runs of filler / punctuation characters.
        for ch in cls._DEGENERATE_FILL_CHARS:
            if ch * cls._DEGENERATE_FILL_RUN in stripped:
                return True

        # Rule 2: sentence-level repetition.
        sentences = [
            s.strip()
            for s in cls._SENTENCE_SPLIT_RE.split(stripped)
            if len(s.strip()) >= cls._DEGENERATE_SENTENCE_MIN_CHARS
        ]
        if len(sentences) >= cls._DEGENERATE_SENTENCE_REPEATS:
            most_common_count = Counter(sentences).most_common(1)[0][1]
            if most_common_count >= cls._DEGENERATE_SENTENCE_REPEATS:
                return True

        # Rule 3: n-gram repetition.
        if len(stripped) >= cls._DEGENERATE_MIN_LEN:
            ngram_len = cls._DEGENERATE_NGRAM_LEN
            step = max(1, ngram_len // 3)
            seen: set[str] = set()
            for i in range(0, len(stripped) - ngram_len, step):
                ngram = stripped[i : i + ngram_len]
                if ngram in seen:
                    continue
                seen.add(ngram)
                if stripped.count(ngram) >= cls._DEGENERATE_NGRAM_REPEATS:
                    return True

        # Rule 4: sustained low unique-character diversity.  A global
        # ``unique / length`` ratio inevitably decays as natural-language text
        # grows because its alphabet saturates; fixed windows make the signal
        # independent of total response length.  On long responses require two
        # adjacent low-diversity windows so an isolated formula/code fragment
        # does not classify an otherwise coherent answer as degenerate.
        if len(stripped) >= cls._DEGENERATE_DIVERSITY_MIN_LEN:
            window_len = min(cls._DEGENERATE_DIVERSITY_WINDOW, len(stripped))
            required_streak = (
                1
                if len(stripped)
                < cls._DEGENERATE_DIVERSITY_WINDOW + cls._DEGENERATE_DIVERSITY_STRIDE
                else 2
            )
            low_diversity_streak = 0
            folded = stripped.casefold()
            for start in range(
                0,
                len(folded) - window_len + 1,
                cls._DEGENERATE_DIVERSITY_STRIDE,
            ):
                window = folded[start : start + window_len]
                ratio = len(set(window)) / window_len
                if ratio < cls._DEGENERATE_DIVERSITY_RATIO:
                    low_diversity_streak += 1
                    if low_diversity_streak >= required_streak:
                        return True
                else:
                    low_diversity_streak = 0

        return False
