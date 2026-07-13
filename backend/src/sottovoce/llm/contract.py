"""LLM JSON contract: parse REFINE output into a TranslationPair (SPEC §4 WP6).

The refine prompt instructs the model to emit strict JSON ``{"it": "...", "en":
"..."}`` and nothing else, but a small instruct model sometimes wraps that in
code fences, prepends chatter, or emits near-miss JSON (trailing comma, stray
prose after the object). ``parse_translation_json`` recovers a
``TranslationPair`` whenever reasonably possible and returns ``None`` on total
failure. It never raises and never logs above DEBUG — the caller (``LLMEngine
.refine``) decides how to react to a parse failure.
"""

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_FENCE_MARKER_RE = re.compile(r"```(?:json)?", re.IGNORECASE)
_STRING_FIELD = r'"((?:[^"\\]|\\.)*)"'
_IT_FIELD_RE = re.compile(r'"it"\s*:\s*' + _STRING_FIELD)
_EN_FIELD_RE = re.compile(r'"en"\s*:\s*' + _STRING_FIELD)


@dataclass(frozen=True)
class TranslationPair:
    """One refined (it, en) subtitle pair."""

    it: str
    en: str


def parse_translation_json(raw: str) -> TranslationPair | None:
    """Best-effort recovery of a ``TranslationPair`` from raw model output.

    Strategy: strip code fences, locate the first balanced ``{...}`` object
    (respecting quoted strings and escapes) and ``json.loads`` it; if that
    fails or the parsed object is missing non-empty "it"/"en" string fields,
    fall back to a regex field extractor. Returns ``None`` on any failure;
    never raises.
    """
    try:
        cleaned = _FENCE_MARKER_RE.sub("", raw).strip()
        balanced = _find_balanced_object(cleaned)
        if balanced is not None:
            pair = _parse_balanced(balanced)
            if pair is not None:
                return pair
        return _parse_regex_fallback(cleaned)
    except Exception:
        logger.debug("parse_translation_json: unexpected failure", exc_info=True)
        return None


def _find_balanced_object(text: str) -> str | None:
    """Return the first top-level ``{...}`` substring, scanning with a depth
    counter that ignores braces inside quoted strings (respecting ``\\``
    escapes), or ``None`` if no balanced object exists."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_balanced(candidate: str) -> TranslationPair | None:
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    it = data.get("it")
    en = data.get("en")
    if not isinstance(it, str) or not isinstance(en, str):
        return None
    return _validated_pair(it, en)


def _parse_regex_fallback(text: str) -> TranslationPair | None:
    it_match = _IT_FIELD_RE.search(text)
    en_match = _EN_FIELD_RE.search(text)
    if it_match is None or en_match is None:
        return None
    it = _unescape_json_string(it_match.group(1))
    en = _unescape_json_string(en_match.group(1))
    if it is None or en is None:
        return None
    return _validated_pair(it, en)


def _unescape_json_string(fragment: str) -> str | None:
    """Decode JSON string escapes (quotes, newlines, unicode code points, ...)
    in a raw field capture by re-wrapping it as a JSON string literal and
    parsing it — this handles the full JSON escape grammar (and non-ASCII
    text) correctly, unlike a hand-rolled replace table."""
    try:
        result = json.loads(f'"{fragment}"')
    except json.JSONDecodeError:
        return None
    return result if isinstance(result, str) else None


def _validated_pair(it: str, en: str) -> TranslationPair | None:
    it_stripped = it.strip()
    en_stripped = en.strip()
    if not it_stripped or not en_stripped:
        return None
    return TranslationPair(it=it_stripped, en=en_stripped)
