import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { vi } from "vitest";
import { createTranscriptRecorder, type TranscriptStore } from "../src/lib/transcript";
import type { Subtitle } from "../src/lib/types";

/** A functional fake: actually stores what's written so the persisted shape can be asserted, not a no-op mock. */
class FakeStore implements TranscriptStore {
  data = new Map<string, unknown>();
  saveCount = 0;

  async set(key: string, value: unknown): Promise<void> {
    this.data.set(key, value);
  }

  async save(): Promise<void> {
    this.saveCount += 1;
  }
}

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

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("createTranscriptRecorder", () => {
  it("records entries and persists them to the injected store once the throttle timer fires", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1, en: "first" }));
    expect(store.saveCount).toBe(0); // scheduled, not yet flushed

    await vi.advanceTimersByTimeAsync(0);
    expect(store.saveCount).toBe(1);
    expect(store.data.get("entries")).toEqual([makeSubtitle({ seq: 1, en: "first" })]);
    expect(recorder.entries).toEqual([makeSubtitle({ seq: 1, en: "first" })]);
  });

  it("batches records made within the same tick into a single save", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1 }));
    recorder.record(makeSubtitle({ seq: 2 }));
    recorder.record(makeSubtitle({ seq: 3 }));
    expect(store.saveCount).toBe(0);

    await vi.advanceTimersByTimeAsync(0);
    expect(store.saveCount).toBe(1);
    expect((store.data.get("entries") as Subtitle[]).length).toBe(3);
  });

  it("throttles subsequent saves to at most one per second", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1 }));
    await vi.advanceTimersByTimeAsync(0);
    expect(store.saveCount).toBe(1); // first save flushes immediately (nothing to throttle against yet)

    recorder.record(makeSubtitle({ seq: 2 }));
    await vi.advanceTimersByTimeAsync(999);
    expect(store.saveCount).toBe(1); // still within the 1s window since the last save

    await vi.advanceTimersByTimeAsync(1);
    expect(store.saveCount).toBe(2);
    expect((store.data.get("entries") as Subtitle[]).length).toBe(2);
  });

  it("does not schedule a second timer while one is already pending", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1 }));
    await vi.advanceTimersByTimeAsync(0); // flush the first save so lastSaveAt is set

    recorder.record(makeSubtitle({ seq: 2 }));
    recorder.record(makeSubtitle({ seq: 3 })); // must not push the pending save further out
    await vi.advanceTimersByTimeAsync(1000);
    expect(store.saveCount).toBe(2);
    expect((store.data.get("entries") as Subtitle[]).length).toBe(3);
  });

  it("reset() clears entries and persists immediately, bypassing the throttle", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1 }));
    await vi.advanceTimersByTimeAsync(0);
    expect(store.saveCount).toBe(1);

    await recorder.reset();
    expect(store.saveCount).toBe(2);
    expect(store.data.get("entries")).toEqual([]);
    expect(recorder.entries).toEqual([]);
  });

  it("reset() cancels a pending scheduled save instead of letting it fire afterward", async () => {
    const store = new FakeStore();
    const recorder = createTranscriptRecorder({ loadStore: async () => store });

    recorder.record(makeSubtitle({ seq: 1 }));
    await vi.advanceTimersByTimeAsync(0); // flush so a subsequent record() is throttled

    recorder.record(makeSubtitle({ seq: 2 })); // schedules a save ~1s out
    await recorder.reset(); // must cancel that pending timer and flush the empty state now
    expect(store.saveCount).toBe(2);
    expect(store.data.get("entries")).toEqual([]);

    await vi.advanceTimersByTimeAsync(2000);
    expect(store.saveCount).toBe(2); // the cancelled timer never fired a stale extra save
  });
});
