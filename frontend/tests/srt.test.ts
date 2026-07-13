import { describe, expect, it } from "vitest";
import { toSrt, toTxt } from "../src/lib/srt";
import type { Subtitle } from "../src/lib/types";

function makeSubtitle(overrides: Partial<Subtitle> = {}): Subtitle {
  return {
    seq: 0,
    tier: "refined",
    it: "ciao",
    en: "hello",
    t_start: 0,
    t_end: 1,
    speaker_energy: 0.5,
    ...overrides,
  };
}

describe("toSrt", () => {
  it("returns an empty string for an empty array", () => {
    expect(toSrt([])).toBe("");
  });

  it("renders a single block with zero-padded HH:MM:SS,mmm timing and English text", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Hello there", t_start: 1.2, t_end: 3.45 })];
    expect(toSrt(subs)).toBe("1\n00:00:01,200 --> 00:00:03,450\nHello there");
  });

  it("numbers blocks sequentially 1-based, independent of seq value, and sorts by seq", () => {
    const subs = [
      makeSubtitle({ seq: 9, en: "Three", t_start: 10, t_end: 12 }),
      makeSubtitle({ seq: 2, en: "One", t_start: 0, t_end: 2 }),
      makeSubtitle({ seq: 5, en: "Two", t_start: 5, t_end: 7 }),
    ];
    expect(toSrt(subs)).toBe(
      [
        "1",
        "00:00:00,000 --> 00:00:02,000",
        "One",
        "",
        "2",
        "00:00:05,000 --> 00:00:07,000",
        "Two",
        "",
        "3",
        "00:00:10,000 --> 00:00:12,000",
        "Three",
      ].join("\n"),
    );
  });

  it("clamps the end timestamp so duration is at least 300ms when t_end - t_start is too short", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Clamped", t_start: 5, t_end: 5.05 })];
    expect(toSrt(subs)).toBe("1\n00:00:05,000 --> 00:00:05,300\nClamped");
  });

  it("clamps the end timestamp when t_end is before t_start", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Reversed", t_start: 8, t_end: 7.9 })];
    expect(toSrt(subs)).toBe("1\n00:00:08,000 --> 00:00:08,300\nReversed");
  });

  it("does not clamp when the duration already meets the 300ms minimum", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Fine", t_start: 2, t_end: 2.3 })];
    expect(toSrt(subs)).toBe("1\n00:00:02,000 --> 00:00:02,300\nFine");
  });

  it("zero-pads hours past the first hour (HH always 2 digits in SRT)", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Hour text", t_start: 3661.5, t_end: 3662.5 })];
    expect(toSrt(subs)).toBe("1\n01:01:01,500 --> 01:01:02,500\nHour text");
  });

  it("joins multiple blocks with exactly one blank line, no trailing CR", () => {
    const subs = [
      makeSubtitle({ seq: 1, en: "First", t_start: 0, t_end: 1 }),
      makeSubtitle({ seq: 2, en: "Second", t_start: 2, t_end: 3 }),
    ];
    const result = toSrt(subs);
    expect(result).not.toContain("\r");
    expect(result.split("\n\n")).toHaveLength(2);
  });
});

describe("toTxt", () => {
  it("returns an empty string for an empty array", () => {
    expect(toTxt([])).toBe("");
  });

  it("renders a zero-padded [MM:SS] line below an hour", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Hello there", t_start: 1.2, t_end: 3.45 })];
    expect(toTxt(subs)).toBe("[00:01] Hello there");
  });

  it("zero-pads both minutes and seconds", () => {
    const subs = [makeSubtitle({ seq: 1, en: "text", t_start: 65, t_end: 66 })];
    expect(toTxt(subs)).toBe("[01:05] text");
  });

  it("uses [H:MM:SS] past an hour, with the hour NOT zero-padded", () => {
    const subs = [makeSubtitle({ seq: 1, en: "Hour text", t_start: 3661.5, t_end: 3662.5 })];
    expect(toTxt(subs)).toBe("[1:01:01] Hour text");
  });

  it("sorts by seq before rendering (non-monotonic input order)", () => {
    const subs = [
      makeSubtitle({ seq: 9, en: "Three", t_start: 10, t_end: 12 }),
      makeSubtitle({ seq: 2, en: "One", t_start: 0, t_end: 2 }),
      makeSubtitle({ seq: 5, en: "Two", t_start: 5, t_end: 7 }),
    ];
    expect(toTxt(subs)).toBe(["[00:00] One", "[00:05] Two", "[00:10] Three"].join("\n"));
  });

  it("joins lines with \\n only, no CRLF", () => {
    const subs = [
      makeSubtitle({ seq: 1, en: "First", t_start: 0, t_end: 1 }),
      makeSubtitle({ seq: 2, en: "Second", t_start: 2, t_end: 3 }),
    ];
    const result = toTxt(subs);
    expect(result).not.toContain("\r");
    expect(result.split("\n")).toHaveLength(2);
  });
});
