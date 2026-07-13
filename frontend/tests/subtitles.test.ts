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
  it("appends an unseen seq", () => {
    const result = mergeSubtitle([], makeSubtitle({ seq: 1 }));
    expect(result).toHaveLength(1);
    expect(result[0].seq).toBe(1);
  });

  it("replaces an existing raw entry with a newer raw for the same seq", () => {
    const prev = [makeSubtitle({ seq: 1, en: "partial" })];
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, en: "partial two" }));
    expect(result).toHaveLength(1);
    expect(result[0].en).toBe("partial two");
  });

  it("replaces raw with refined for the same seq", () => {
    const prev = [makeSubtitle({ seq: 1, tier: "raw", en: "raw text" })];
    const result = mergeSubtitle(
      prev,
      makeSubtitle({ seq: 1, tier: "refined", en: "refined text" }),
    );
    expect(result).toHaveLength(1);
    expect(result[0].tier).toBe("refined");
    expect(result[0].en).toBe("refined text");
  });

  it("ignores a later raw for a seq that already has a refined (terminal per protocol)", () => {
    const prev = [makeSubtitle({ seq: 1, tier: "refined", en: "refined text" })];
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, tier: "raw", en: "stale raw" }));
    expect(result).toHaveLength(1);
    expect(result[0].tier).toBe("refined");
    expect(result[0].en).toBe("refined text");
  });

  it("leaves other seqs untouched when updating one", () => {
    const prev = [makeSubtitle({ seq: 1, en: "one" }), makeSubtitle({ seq: 2, en: "two" })];
    const result = mergeSubtitle(prev, makeSubtitle({ seq: 1, en: "one updated" }));
    expect(result).toHaveLength(2);
    expect(result.find((s) => s.seq === 2)?.en).toBe("two");
    expect(result.find((s) => s.seq === 1)?.en).toBe("one updated");
  });

  it("caps the list at MAX_SUBTITLES, dropping the oldest", () => {
    let list: Subtitle[] = [];
    for (let seq = 0; seq < MAX_SUBTITLES + 10; seq++) {
      list = mergeSubtitle(list, makeSubtitle({ seq, en: `line ${seq}` }));
    }
    expect(list).toHaveLength(MAX_SUBTITLES);
    expect(list[0].seq).toBe(10);
    expect(list[list.length - 1].seq).toBe(MAX_SUBTITLES + 9);
  });

  it("does not grow the list past the cap when replacing an existing seq", () => {
    let list: Subtitle[] = [];
    for (let seq = 0; seq < MAX_SUBTITLES; seq++) {
      list = mergeSubtitle(list, makeSubtitle({ seq }));
    }
    expect(list).toHaveLength(MAX_SUBTITLES);
    list = mergeSubtitle(list, makeSubtitle({ seq: 0, en: "updated" }));
    expect(list).toHaveLength(MAX_SUBTITLES);
    expect(list[0].en).toBe("updated");
  });
});
