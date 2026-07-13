/**
 * Transcript export formats (SPEC §6, WP10). Both functions are pure and
 * dual-agnostic: they always render the English (`en`) field only, sorted by
 * `seq` (the wire order of `subtitle` events is not guaranteed monotonic —
 * see SPEC §5, "raw" tier may repeat for a seq before "refined" lands).
 */

import type { Subtitle } from "./types";

/** SRT requires every cue to span a non-zero duration; force at least this much. */
const MIN_DURATION_SECONDS = 0.3;

function pad(value: number, width: number): string {
  return value.toString().padStart(width, "0");
}

function sortBySeq(subs: readonly Subtitle[]): Subtitle[] {
  return [...subs].sort((a, b) => a.seq - b.seq);
}

/** `HH:MM:SS,mmm` — hours always zero-padded to 2 digits (SRT convention, unlike the .txt format). */
function srtTimestamp(totalSeconds: number): string {
  const totalMs = Math.round(Math.max(0, totalSeconds) * 1000);
  const ms = totalMs % 1000;
  const wholeSeconds = Math.floor(totalMs / 1000);
  const s = wholeSeconds % 60;
  const totalMinutes = Math.floor(wholeSeconds / 60);
  const m = totalMinutes % 60;
  const h = Math.floor(totalMinutes / 60);
  return `${pad(h, 2)}:${pad(m, 2)}:${pad(s, 2)},${pad(ms, 3)}`;
}

/**
 * `subs` → SubRip (.srt) text: sequential 1-based block numbering (independent
 * of the `seq` field), `HH:MM:SS,mmm --> HH:MM:SS,mmm` cue timing clamped so
 * the end is always at least `MIN_DURATION_SECONDS` after the start, blocks
 * separated by a single blank line, English text only. Empty input → `""`.
 */
export function toSrt(subs: readonly Subtitle[]): string {
  const ordered = sortBySeq(subs);
  const blocks = ordered.map((sub, index) => {
    const start = Math.max(0, sub.t_start);
    const end = Math.max(sub.t_end, start + MIN_DURATION_SECONDS);
    const timing = `${srtTimestamp(start)} --> ${srtTimestamp(end)}`;
    return `${index + 1}\n${timing}\n${sub.en}`;
  });
  return blocks.join("\n\n");
}

/** `MM:SS` below an hour, `H:MM:SS` (hour not zero-padded) at/past an hour. */
function txtTimestamp(totalSeconds: number): string {
  const wholeSeconds = Math.max(0, Math.floor(totalSeconds));
  const s = wholeSeconds % 60;
  const totalMinutes = Math.floor(wholeSeconds / 60);
  const m = totalMinutes % 60;
  const h = Math.floor(totalMinutes / 60);
  return h > 0 ? `${h}:${pad(m, 2)}:${pad(s, 2)}` : `${pad(m, 2)}:${pad(s, 2)}`;
}

/**
 * `subs` → plain-text lines `[MM:SS] EN-text` (`[H:MM:SS]` past an hour),
 * one per subtitle, English text only. Empty input → `""`.
 */
export function toTxt(subs: readonly Subtitle[]): string {
  const ordered = sortBySeq(subs);
  return ordered.map((sub) => `[${txtTimestamp(sub.t_start)}] ${sub.en}`).join("\n");
}
