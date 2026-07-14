import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { SubtitleBar } from "../src/components/SubtitleBar";
import { mergeSubtitle, type MergedSubtitle } from "../src/lib/subtitles";
import type { Subtitle } from "../src/lib/types";

afterEach(() => {
  cleanup();
});

function makeSubtitle(overrides: Partial<Subtitle> = {}): Subtitle {
  return {
    seq: 0,
    tier: "raw",
    it: "ciao",
    en: "hello",
    t_start: 0,
    t_end: 1,
    speaker_energy: 0.5,
    ...overrides,
  };
}

/** Folds raw subtitle events through the real mergeSubtitle, matching what Overlay feeds the bar. */
function merged(...subs: Subtitle[]): MergedSubtitle[] {
  return subs.reduce<MergedSubtitle[]>((list, sub) => mergeSubtitle(list, sub), []);
}

describe("SubtitleBar", () => {
  it("renders only the last two seqs", () => {
    const subtitles = merged(
      makeSubtitle({ seq: 1, en: "first" }),
      makeSubtitle({ seq: 2, en: "second" }),
      makeSubtitle({ seq: 3, en: "third" }),
    );
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={24} />);
    expect(screen.queryByText("first")).toBeNull();
    expect(screen.getByText("second")).toBeTruthy();
    expect(screen.getByText("third")).toBeTruthy();
  });

  it("shows refined text over raw text for the same seq, keeping the raw span for the crossfade", () => {
    // Fold through the real merge: after refined lands the raw text must still
    // be present (fix 5) so the fade has genuine outgoing content.
    const subtitles = merged(
      makeSubtitle({ seq: 1, tier: "raw", en: "raw text" }),
      makeSubtitle({ seq: 1, tier: "refined", en: "refined text" }),
    );
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={24} />);
    const refined = screen.getByText("refined text");
    expect(refined.className).toMatch(/opacity-100/);
    const raw = screen.getByText("raw text");
    expect(raw.className).toMatch(/opacity-0\b/);
  });

  it("keeps the last raw text visible (opacity-100) until a refined tier arrives", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, tier: "raw", en: "growing…" }));
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={24} />);
    const raw = screen.getByText("growing…");
    expect(raw.className).toMatch(/opacity-100/);
  });

  it("renders both IT (dimmed) and EN lines in dual mode", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, it: "ciao mondo", en: "hello world" }));
    render(<SubtitleBar subtitles={subtitles} dual={true} fontSize={24} />);
    const it = screen.getByText("ciao mondo");
    expect(it.className).toMatch(/text-\[0\.8em\]/);
    expect(screen.getByText("hello world")).toBeTruthy();
  });

  it("does not render the IT line when dual is false", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, it: "ciao mondo", en: "hello world" }));
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={24} />);
    expect(screen.queryByText("ciao mondo")).toBeNull();
    expect(screen.getByText("hello world")).toBeTruthy();
  });

  it("renders nothing for a seq whose active text has empty en in EN-only mode (raw phase 1: IT first)", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "" }));
    const { container } = render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={24} />);
    expect(screen.queryByText("ciao mondo")).toBeNull();
    // No empty pill/slot for this seq at all -- the outer pill has zero children.
    const pill = container.querySelector('[data-testid="subtitle-pill"]');
    expect(pill).not.toBeNull();
    expect(pill?.children.length).toBe(0);
  });

  it("renders only the IT line (no empty EN line) when en is not yet filled in dual mode", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "" }));
    render(<SubtitleBar subtitles={subtitles} dual={true} fontSize={24} />);
    const itText = screen.getByText("ciao mondo");
    const heightBox = itText.parentElement as HTMLElement;
    const lineWrapper = heightBox.parentElement as HTMLElement;
    expect(lineWrapper.children.length).toBe(1); // only the IT crossfade block, no EN block
  });

  it("resumes normal EN-only rendering once a same-seq raw update fills en", () => {
    let list = merged(makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "" }));
    const { container, rerender } = render(
      <SubtitleBar subtitles={list} dual={false} fontSize={24} />,
    );
    expect(container.querySelector('[data-testid="subtitle-pill"]')?.children.length).toBe(0);

    list = mergeSubtitle(list, makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "hello world" }));
    rerender(<SubtitleBar subtitles={list} dual={false} fontSize={24} />);
    const enText = screen.getByText("hello world");
    expect(enText.className).toMatch(/opacity-100/);

    // A later refined for the same seq still crossfades normally.
    list = mergeSubtitle(list, makeSubtitle({ seq: 1, tier: "refined", it: "Ciao, mondo.", en: "Hello, world." }));
    rerender(<SubtitleBar subtitles={list} dual={false} fontSize={24} />);
    expect(screen.getByText("Hello, world.").className).toMatch(/opacity-100/);
    expect(screen.getByText("hello world").className).toMatch(/opacity-0\b/);
  });

  it("resumes normal dual-mode rendering (both lines) once a same-seq raw update fills en", () => {
    let list = merged(makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "" }));
    const { rerender } = render(<SubtitleBar subtitles={list} dual={true} fontSize={24} />);
    expect(screen.getByText("ciao mondo")).toBeTruthy();
    expect(screen.queryByText("hello world")).toBeNull();

    list = mergeSubtitle(list, makeSubtitle({ seq: 1, tier: "raw", it: "ciao mondo", en: "hello world" }));
    rerender(<SubtitleBar subtitles={list} dual={true} fontSize={24} />);
    expect(screen.getByText("ciao mondo")).toBeTruthy();
    const enRaw = screen.getByText("hello world");
    expect(enRaw.className).toMatch(/opacity-100/);

    // A later refined for the same seq still crossfades normally on both lines.
    list = mergeSubtitle(list, makeSubtitle({ seq: 1, tier: "refined", it: "Ciao, mondo.", en: "Hello, world." }));
    rerender(<SubtitleBar subtitles={list} dual={true} fontSize={24} />);
    expect(screen.getByText("Ciao, mondo.").className).toMatch(/opacity-100/);
    expect(screen.getByText("ciao mondo").className).toMatch(/opacity-0\b/);
    expect(screen.getByText("Hello, world.").className).toMatch(/opacity-100/);
    expect(screen.getByText("hello world").className).toMatch(/opacity-0\b/);
  });

  it("gives each entry a fixed two-line-high slot (fontSize*1.3*2) instead of single-line truncation", () => {
    const subtitles = merged(makeSubtitle({ seq: 1, en: "a long sentence that may wrap" }));
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={20} />);
    const text = screen.getByText("a long sentence that may wrap");

    // line-clamp-2 wraps onto a second line instead of truncating mid-stream.
    expect(text.className).toMatch(/line-clamp-2/);
    expect(text.className).not.toMatch(/whitespace-nowrap/);
    expect(text.className).not.toMatch(/text-ellipsis/);

    // The fixed-height wrapper (both raw/refined spans absolutely stacked
    // inside it) is two lines tall: round(fontSize*1.3)*2.
    const heightBox = text.parentElement as HTMLElement;
    expect(heightBox.style.height).toBe(`${Math.round(20 * 1.3) * 2}px`);
  });

  it("keeps the same two-line-high slot height for both raw and refined spans (no layout jump)", () => {
    const subtitles = merged(
      makeSubtitle({ seq: 1, tier: "raw", en: "raw text" }),
      makeSubtitle({ seq: 1, tier: "refined", en: "refined text" }),
    );
    render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={20} />);
    const rawHeightBox = screen.getByText("raw text").parentElement as HTMLElement;
    const refinedHeightBox = screen.getByText("refined text").parentElement as HTMLElement;
    expect(rawHeightBox).toBe(refinedHeightBox); // literally the same fixed-height box
    expect(rawHeightBox.style.height).toBe(`${Math.round(20 * 1.3) * 2}px`);
  });

  it("applies fontSize as an inline pixel style on the container", () => {
    const subtitles = merged(makeSubtitle({ seq: 1 }));
    const { container } = render(<SubtitleBar subtitles={subtitles} dual={false} fontSize={32} />);
    const pill = container.querySelector('[data-testid="subtitle-pill"]');
    expect(pill).not.toBeNull();
    expect((pill as HTMLElement).style.fontSize).toBe("32px");
  });

  it("renders a placeholder inside the pill when there are no subtitles yet", () => {
    const { container } = render(<SubtitleBar subtitles={[]} dual={false} fontSize={24} />);
    expect(container.querySelector('[data-testid="subtitle-pill"]')).not.toBeNull();
    expect(screen.getByText("Waiting for speech…")).toBeTruthy();
  });
});
