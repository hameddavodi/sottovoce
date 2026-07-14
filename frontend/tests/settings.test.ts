import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_SETTINGS,
  getSettings,
  resetSettingsCache,
  updateSettings,
  type StoreLike,
} from "../src/lib/settings";

class FakeStore implements StoreLike {
  data = new Map<string, unknown>();
  saveCount = 0;

  async get<T>(key: string): Promise<T | undefined> {
    return this.data.get(key) as T | undefined;
  }

  async set(key: string, value: unknown): Promise<void> {
    this.data.set(key, value);
  }

  async save(): Promise<void> {
    this.saveCount += 1;
  }
}

beforeEach(() => {
  resetSettingsCache();
});

describe("settings", () => {
  it("returns defaults when the store is empty", async () => {
    const store = new FakeStore();
    const settings = await getSettings({ loadStore: async () => store });
    expect(settings).toEqual(DEFAULT_SETTINGS);
  });

  it("clamps an out-of-range fontSize read from disk", async () => {
    const low = new FakeStore();
    low.data.set("settings", { ...DEFAULT_SETTINGS, fontSize: 5 });
    expect((await getSettings({ loadStore: async () => low })).fontSize).toBe(14);

    resetSettingsCache();
    const high = new FakeStore();
    high.data.set("settings", { ...DEFAULT_SETTINGS, fontSize: 100 });
    expect((await getSettings({ loadStore: async () => high })).fontSize).toBe(48);
  });

  it("clamps fontSize passed to updateSettings", async () => {
    const store = new FakeStore();
    const emit = vi.fn(async () => {});
    const result = await updateSettings(
      { fontSize: 999 },
      { loadStore: async () => store, emit },
    );
    expect(result.fontSize).toBe(48);

    const result2 = await updateSettings(
      { fontSize: -10 },
      { loadStore: async () => store, emit },
    );
    expect(result2.fontSize).toBe(14);
  });

  it("falls back to defaults for corrupt/unrecognized field values", async () => {
    const store = new FakeStore();
    store.data.set("settings", { theme: "purple", sourceKind: "webcam", dual: "yes" });
    const settings = await getSettings({ loadStore: async () => store });
    expect(settings).toEqual(DEFAULT_SETTINGS);
  });

  it("coerces a non-integer or negative deviceIndex to null (the backend rejects those as bad_command)", async () => {
    const float = new FakeStore();
    float.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "device", deviceIndex: 2.5 });
    expect((await getSettings({ loadStore: async () => float })).deviceIndex).toBeNull();

    resetSettingsCache();
    const negative = new FakeStore();
    negative.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "device", deviceIndex: -1 });
    expect((await getSettings({ loadStore: async () => negative })).deviceIndex).toBeNull();

    resetSettingsCache();
    const nan = new FakeStore();
    nan.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "device", deviceIndex: Number.NaN });
    expect((await getSettings({ loadStore: async () => nan })).deviceIndex).toBeNull();
  });

  it("keeps a valid non-negative integer deviceIndex", async () => {
    const store = new FakeStore();
    store.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "device", deviceIndex: 3 });
    expect((await getSettings({ loadStore: async () => store })).deviceIndex).toBe(3);
  });

  it("accepts the 'system' source kind (SPEC §3.3)", async () => {
    const store = new FakeStore();
    store.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "system" });
    expect((await getSettings({ loadStore: async () => store })).sourceKind).toBe("system");
  });

  it("nulls deviceIndex whenever the source kind is not 'device' (system)", async () => {
    const store = new FakeStore();
    store.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "system", deviceIndex: 3 });
    const settings = await getSettings({ loadStore: async () => store });
    expect(settings.sourceKind).toBe("system");
    expect(settings.deviceIndex).toBeNull();
  });

  it("nulls a stale deviceIndex persisted alongside the 'mic' source kind", async () => {
    const store = new FakeStore();
    store.data.set("settings", { ...DEFAULT_SETTINGS, sourceKind: "mic", deviceIndex: 5 });
    expect((await getSettings({ loadStore: async () => store })).deviceIndex).toBeNull();
  });

  it("updateSettings persists via store.set + store.save and emits the full settings object", async () => {
    const store = new FakeStore();
    const emit = vi.fn(async () => {});
    const result = await updateSettings(
      { dual: true, fontSize: 30, sourceKind: "device", deviceIndex: 2 },
      { loadStore: async () => store, emit },
    );

    expect(result).toEqual({
      ...DEFAULT_SETTINGS,
      dual: true,
      fontSize: 30,
      sourceKind: "device",
      deviceIndex: 2,
    });
    expect(store.data.get("settings")).toEqual(result);
    expect(store.saveCount).toBe(1);
    expect(emit).toHaveBeenCalledTimes(1);
    expect(emit).toHaveBeenCalledWith("settings-changed", result);
  });

  it("caches settings in-module so a second getSettings call does not re-read the store", async () => {
    const store = new FakeStore();
    const getSpy = vi.spyOn(store, "get");
    await getSettings({ loadStore: async () => store });
    await getSettings({ loadStore: async () => store });
    expect(getSpy).toHaveBeenCalledTimes(1);
  });
});
