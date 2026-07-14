"""Chat-message builders for the two-tier LLM translation engine (SPEC §4 WP6).

Both tiers translate Italian to English with a small instruct model driven at
``temp=0`` (ADR-14), so prompts are written for deterministic, short,
on-contract output rather than conversational quality: FAST wants a single
bare translation line; REFINE wants strict JSON and nothing else. Prompts are
kept compact — the fixed instruction text targets a ≤120-token system prompt
for FAST and a ≤250-token system prompt for REFINE (rough English estimate of
~4 chars/token); glossary and context lines added on top scale with the
caller's own data (the number of context pairs is the caller's windowing
choice — ADR-13 already shrinks context on memory pressure). Each interpolated
field is flattened and length-capped by ``_sanitize`` before it enters the
SYSTEM message: context pairs originate from transcribed room audio and prior
LLM output, so an unescaped newline could otherwise spoof a ``Glossary:``-style
instruction line.
"""

from sottovoce.glossary import GlossaryEntry
from sottovoce.llm.contract import TranslationPair

_FAST_SYSTEM_BASE = (
    "You are a professional simultaneous interpreter working live. "
    "Translate the following Italian utterance fragment into natural, fluent "
    "English. Output ONLY the English translation - no quotes, no preamble, "
    "no explanation."
)

_REFINE_SYSTEM_BASE = (
    "You are a professional simultaneous interpreter refining a live "
    "Italian-to-English subtitle feed. Given the raw Italian ASR fragment: "
    "(1) minimally fix its punctuation and grammar without changing its "
    "meaning; (2) translate it into fluent, natural English consistent with "
    "the conversation context and glossary below. "
    'Respond with STRICT JSON only, in exactly this shape: {"it": "...", '
    '"en": "..."}. No code fences, no extra keys, no commentary - JSON only.'
)

# Max chars kept per interpolated field (glossary term or context line side).
_MAX_FIELD_CHARS = 200


def _sanitize(text: str) -> str:
    """Flatten a caller-supplied field for safe interpolation into the system prompt.

    Collapses every whitespace run (newlines and tabs included) to a single
    space and strips the ends, then length-caps — so one field can neither
    inject a new prompt line (spoofing a ``Glossary:``/``context``-style
    instruction) nor blow the token budget.
    """
    return " ".join(text.split())[:_MAX_FIELD_CHARS]


def _glossary_lines(glossary_terms: list[GlossaryEntry]) -> list[str]:
    """Render each glossary entry as a one-line instruction.

    ``target is None`` entries are a never-translate list; entries with a
    ``target`` are forced terminology.
    """
    lines = []
    for entry in glossary_terms:
        if entry.target is None:
            lines.append(f"keep verbatim: {_sanitize(entry.source)}")
        else:
            lines.append(f"translate {_sanitize(entry.source)} as {_sanitize(entry.target)}")
    return lines


def _glossary_block(glossary_terms: list[GlossaryEntry]) -> str:
    lines = _glossary_lines(glossary_terms)
    if not lines:
        return ""
    return "Glossary:\n" + "\n".join(lines)


def _context_block(context: list[TranslationPair]) -> str:
    if not context:
        return ""
    numbered = [
        f"{i}. IT: {_sanitize(pair.it)} | EN: {_sanitize(pair.en)}"
        for i, pair in enumerate(context, start=1)
    ]
    return "Conversation context, oldest first:\n" + "\n".join(numbered)


def fast_messages(it_text: str, glossary_terms: list[GlossaryEntry]) -> list[dict[str, str]]:
    """Build the FAST-tier chat messages: bare-translation output, no JSON."""
    sections = [_FAST_SYSTEM_BASE]
    glossary_block = _glossary_block(glossary_terms)
    if glossary_block:
        sections.append(glossary_block)
    return [
        {"role": "system", "content": "\n\n".join(sections)},
        {"role": "user", "content": it_text},
    ]


def refine_messages(
    it_text: str,
    context: list[TranslationPair],
    glossary_terms: list[GlossaryEntry],
) -> list[dict[str, str]]:
    """Build the REFINE-tier chat messages: strict-JSON output.

    ``context`` must already be the window the caller wants injected (last N
    pairs), ordered oldest first — this function renders it as given.
    """
    sections = [_REFINE_SYSTEM_BASE]
    context_block = _context_block(context)
    if context_block:
        sections.append(context_block)
    glossary_block = _glossary_block(glossary_terms)
    if glossary_block:
        sections.append(glossary_block)
    return [
        {"role": "system", "content": "\n\n".join(sections)},
        {"role": "user", "content": it_text},
    ]
