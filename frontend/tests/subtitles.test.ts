import { describe, expect, it } from "vitest";
import { MAX_SUBTITLES, mergeSubtitle } from "../src/lib/subtitles";
import type { Subtitle } from "../src/lib/types";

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

describe("mergeSubtitle", () => {
  it("appends an unseen seq as a raw slot (latestRaw set, refined null)", () => {
    const result = mergeSubtitle([], makeSubtitle({ seq: 1 }));
    expect(result).toHaveLength(1);
    expect(result[0].seq).toBe(1);
    expect(result[0].latestRaw?.en).toBe("hello");
    expect(result[0].refined).toBeNull();
  });

  it("appends an unseen seq that arrives already refined (refined set, no raw)", () => {
    const result = mergeSubtitle([], makeSubtitle({ seq: 1, tier: "refined", en: "refined" }));
    expect(result).toHaveLength(1);
    expect(result[0].refined?.en).toBe("refined");
    expect(result[0].latestRaw).toBeNull();
  });

  it("replaces the latest raw with a newer raw for the same seq", () => {
    const prev = mergeSubtitle([], makeSubtitle({ seq: 1, en: "partial" }));
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, en: "partial two" }));
    expect(result).toHaveLength(1);
    expect(result[0].latestRaw?.en).toBe("partial two");
  });

  it("keeps the last raw alongside the refined so the crossfade has outgoing text", () => {
    const prev = mergeSubtitle([], makeSubtitle({ seq: 1, tier: "raw", en: "raw text" }));
    const result = mergeSubtitle(
      prev,
      makeSubtitle({ seq: 1, tier: "refined", en: "refined text" }),
    );
    expect(result).toHaveLength(1);
    expect(result[0].refined?.en).toBe("refined text");
    // Regression (fix 5): the raw text must survive the refined landing.
    expect(result[0].latestRaw?.en).toBe("raw text");
  });

  it("ignores a later raw for a seq that already has a refined (terminal per protocol)", () => {
    const prev = mergeSubtitle([], makeSubtitle({ seq: 1, tier: "refined", en: "refined text" }));
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, tier: "raw", en: "stale raw" }));
    expect(result).toHaveLength(1);
    expect(result[0].refined?.en).toBe("refined text");
    expect(result[0].latestRaw).toBeNull();
  });

  it("leaves other seqs untouched when updating one", () => {
    let prev = mergeSubtitle([], makeSubtitle({ seq: 1, en: "one" }));
    prev = mergeSubtitle(prev, makeSubtitle({ seq: 2, en: "two" }));
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, en: "one updated" }));
    expect(result).toHaveLength(2);
    expect(result.find((s) => s.seq === 2)?.latestRaw?.en).toBe("two");
    expect(result.find((s) => s.seq === 1)?.latestRaw?.en).toBe("one updated");
  });

  it("caps the list at MAX_SUBTITLES, dropping the oldest", () => {
    let list = mergeSubtitle([], makeSubtitle({ seq: 0, en: "line 0" }));
    for (let seq = 1; seq < MAX_SUBTITLES + 10; seq++) {
      list = mergeSubtitle(list, makeSubtitle({ seq, en: `line ${seq}` }));
    }
    expect(list).toHaveLength(MAX_SUBTITLES);
    expect(list[0].seq).toBe(10);
    expect(list[list.length - 1].seq).toBe(MAX_SUBTITLES + 9);
  });

  it("does not grow the list past the cap when replacing an existing seq", () => {
    let list = mergeSubtitle([], makeSubtitle({ seq: 0 }));
    for (let seq = 1; seq < MAX_SUBTITLES; seq++) {
      list = mergeSubtitle(list, makeSubtitle({ seq }));
    }
    expect(list).toHaveLength(MAX_SUBTITLES);
    list = mergeSubtitle(list, makeSubtitle({ seq: 0, en: "updated" }));
    expect(list).toHaveLength(MAX_SUBTITLES);
    expect(list[0].latestRaw?.en).toBe("updated");
  });
});
