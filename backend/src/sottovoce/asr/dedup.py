"""Overlap deduplication between consecutive force-cut ASR transcripts (SPEC §4 WP5).

When the segmenter force-cuts a long monologue (``pipeline.py``, ADR-1 /
MAX_SEGMENT_SECONDS), the continuation segment's raw audio re-transcribes a
short tail already covered by the previous segment's final transcript.
``dedup_overlap`` finds the longest word-level match between the end of the
previous transcript and the start of the new one and strips it from the new
transcript, so the two texts can be concatenated without a duplicated tail.
"""

_STRIP_CHARS = ".,;:!?…'\""


def _normalize(word: str) -> str:
    """Lowercase ``word`` and strip leading/trailing comparison punctuation."""
    return word.strip(_STRIP_CHARS).lower()


def dedup_overlap(prev: str, new: str, *, max_overlap_words: int = 12) -> str:
    """Return ``new`` with its longest overlap against the tail of ``prev`` removed.

    The overlap is the longest run of words such that the last N words of
    ``prev`` equal the first N words of ``new``, compared case- and
    punctuation-insensitively (see ``_normalize``); N is capped at
    ``max_overlap_words``. The removed prefix comes off ``new``'s own word
    list, so the returned text keeps ``new``'s original casing and
    punctuation for every surviving word. Empty ``prev`` or ``new`` yields no
    overlap.
    """
    prev_words = prev.split()
    new_words = new.split()
    if not prev_words or not new_words:
        return new.strip()

    prev_normalized = [_normalize(word) for word in prev_words]
    new_normalized = [_normalize(word) for word in new_words]

    max_k = min(len(prev_words), len(new_words), max_overlap_words)
    best_k = 0
    for k in range(max_k, 0, -1):
        if prev_normalized[-k:] == new_normalized[:k]:
            best_k = k
            break

    return " ".join(new_words[best_k:]).strip()
