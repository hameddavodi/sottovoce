import { useMemo } from "react";
import type { Subtitle } from "../lib/types";

export interface SubtitleBarProps {
  subtitles: Subtitle[];
  dual: boolean;
  fontSize: number;
}

interface SeqEntry {
  seq: number;
  latestRaw: Subtitle | null;
  refined: Subtitle | null;
}

/**
 * Reduces the raw event stream down to the last two `seq` slots, each
 * holding both the latest raw text (kept around so the crossfade has
 * something to fade *from*) and the refined text once it arrives.
 */
function selectDisplayLines(subtitles: Subtitle[]): SeqEntry[] {
  const bySeq = new Map<number, SeqEntry>();
  for (const sub of subtitles) {
    const entry = bySeq.get(sub.seq) ?? { seq: sub.seq, latestRaw: null, refined: null };
    if (sub.tier === "refined") {
      entry.refined = sub;
    } else {
      entry.latestRaw = sub;
    }
    bySeq.set(sub.seq, entry);
  }
  const seqs = [...bySeq.keys()].sort((a, b) => a - b);
  return seqs.slice(-2).map((seq) => bySeq.get(seq) ?? { seq, latestRaw: null, refined: null });
}

interface CrossfadeBlockProps {
  heightPx: number;
  active: "raw" | "refined";
  rawContent: string;
  refinedContent: string | undefined;
  textClassName: string;
}

/**
 * Two absolutely-stacked spans occupying a fixed TWO-line-high box: the raw
 * and refined text both live in the DOM simultaneously (the refined span is
 * always mounted, even empty, so its *first* real appearance is a genuine
 * opacity transition rather than an instant pop-in), and only their opacity
 * toggles on tier change, giving a 150ms crossfade with no layout jump. Long
 * sentences wrap onto the second line (`line-clamp-2`) instead of
 * truncating mid-stream.
 */
function CrossfadeBlock({
  heightPx,
  active,
  rawContent,
  refinedContent,
  textClassName,
}: CrossfadeBlockProps) {
  return (
    <div className="relative w-full overflow-hidden" style={{ height: heightPx }}>
      <span
        className={`absolute inset-0 line-clamp-2 transition-opacity duration-150 ease-linear ${textClassName} ${
          active === "raw" ? "opacity-100" : "opacity-0"
        }`}
      >
        {rawContent}
      </span>
      <span
        className={`absolute inset-0 line-clamp-2 transition-opacity duration-150 ease-linear ${textClassName} ${
          active === "refined" ? "opacity-100" : "opacity-0"
        }`}
      >
        {refinedContent ?? ""}
      </span>
    </div>
  );
}

interface SubtitleLineProps extends SeqEntry {
  dual: boolean;
  fontSize: number;
}

function SubtitleLine({ latestRaw, refined, dual, fontSize }: SubtitleLineProps) {
  const active: "raw" | "refined" = refined ? "refined" : "raw";
  // Fixed two-line-high slot per entry: long sentences wrap instead of
  // truncating, and the slot's height never changes as text grows/refines.
  const lineHeight = Math.round(fontSize * 1.3) * 2;

  // The raw tier now arrives twice per seq: IT filled first, EN following
  // ~0.5s later on the same seq (SubtitleBar's own raw-replaces-raw
  // semantics already handle that as a normal update — this is purely a
  // rendering guard). Until EN lands, there is nothing to show on the EN
  // line for whichever tier is currently active.
  const activeSubtitle = active === "refined" ? refined : latestRaw;
  const hasEn = (activeSubtitle?.en ?? "") !== "";

  if (!hasEn && !dual) {
    // EN-only mode with nothing to show yet: no empty pill/slot for this
    // seq at all (rather than a blank box that pops once EN arrives).
    return null;
  }

  return (
    <div className="w-full">
      {dual && (
        <CrossfadeBlock
          heightPx={Math.round(lineHeight * 0.85)}
          active={active}
          rawContent={latestRaw?.it ?? ""}
          refinedContent={refined?.it}
          textClassName="text-[0.8em] italic text-white/70"
        />
      )}
      {hasEn && (
        <CrossfadeBlock
          heightPx={lineHeight}
          active={active}
          rawContent={latestRaw?.en ?? ""}
          refinedContent={refined?.en}
          textClassName="font-medium text-white"
        />
      )}
    </div>
  );
}

/**
 * Live subtitle pill for the overlay window. Renders the last two `seq`
 * slots; a slot shows its refined text once available, else the latest raw
 * text, crossfading between the two (SPEC §6).
 */
export function SubtitleBar({ subtitles, dual, fontSize }: SubtitleBarProps) {
  const lines = useMemo(() => selectDisplayLines(subtitles), [subtitles]);

  return (
    <div
      data-tauri-drag-region
      className="flex w-full flex-col items-center justify-center gap-1 rounded-2xl bg-black/70 px-6 py-3 text-center shadow-lg backdrop-blur select-none"
      style={{ fontSize: `${fontSize}px` }}
    >
      {lines.length === 0 ? (
        <span className="text-sm text-white/50">Waiting for speech…</span>
      ) : (
        lines.map((line) => (
          <SubtitleLine
            key={line.seq}
            seq={line.seq}
            latestRaw={line.latestRaw}
            refined={line.refined}
            dual={dual}
            fontSize={fontSize}
          />
        ))
      )}
    </div>
  );
}
