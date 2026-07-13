import type { Subtitle } from "./types";

export const MAX_SUBTITLES = 200;

/**
 * Applies one incoming subtitle event to the running list: unseen `seq` is
 * appended (list capped at `MAX_SUBTITLES`, dropping the oldest); an
 * existing `seq` is replaced in place, except a `refined` (terminal per
 * protocol) is never overwritten by a later `raw` for the same seq.
 */
export function mergeSubtitle(prev: Subtitle[], incoming: Subtitle): Subtitle[] {
  const index = prev.findIndex((sub) => sub.seq === incoming.seq);
  if (index === -1) {
    const next = [...prev, incoming];
    return next.length > MAX_SUBTITLES ? next.slice(-MAX_SUBTITLES) : next;
  }
  const existing = prev[index];
  if (existing.tier === "refined" && incoming.tier === "raw") {
    return prev;
  }
  const next = [...prev];
  next[index] = incoming;
  return next;
}
