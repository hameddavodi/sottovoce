import type { Subtitle } from "./types";

export const MAX_SUBTITLES = 200;

/**
 * One display slot per `seq`: the latest raw text is retained alongside the
 * refined text once it lands, so the crossfade has real outgoing text to fade
 * *from* — a refined arriving must not blank the raw span in the same render
 * (SPEC §6, 150 ms opacity crossfade). `refined` is terminal per protocol:
 * once set, a later `raw` for the same seq is ignored.
 */
export interface MergedSubtitle {
  seq: number;
  latestRaw: Subtitle | null;
  refined: Subtitle | null;
}

/**
 * Applies one incoming subtitle event to the running list: an unseen `seq` is
 * appended (list capped at `MAX_SUBTITLES`, dropping the oldest); an existing
 * `seq` updates its `latestRaw` (a newer raw) or `refined` (keeping the last
 * raw for the crossfade), except a `refined` is never overwritten by a later
 * `raw` for the same seq.
 */
export function mergeSubtitle(prev: MergedSubtitle[], incoming: Subtitle): MergedSubtitle[] {
  const index = prev.findIndex((entry) => entry.seq === incoming.seq);
  if (index === -1) {
    const entry: MergedSubtitle =
      incoming.tier === "refined"
        ? { seq: incoming.seq, latestRaw: null, refined: incoming }
        : { seq: incoming.seq, latestRaw: incoming, refined: null };
    const next = [...prev, entry];
    return next.length > MAX_SUBTITLES ? next.slice(-MAX_SUBTITLES) : next;
  }
  const existing = prev[index];
  // `refined` is terminal per protocol: ignore a later raw for the same seq.
  if (existing.refined && incoming.tier === "raw") {
    return prev;
  }
  const updated: MergedSubtitle =
    incoming.tier === "refined"
      ? { ...existing, refined: incoming } // keep latestRaw so the crossfade has outgoing text
      : { ...existing, latestRaw: incoming };
  const next = [...prev];
  next[index] = updated;
  return next;
}
