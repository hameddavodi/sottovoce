import { load } from "@tauri-apps/plugin-store";
import type { Subtitle } from "./types";

const TRANSCRIPT_STORE_PATH = "session-transcript.json";
const TRANSCRIPT_KEY = "entries";
const DEFAULT_SAVE_INTERVAL_MS = 1000;

/** Minimal store surface the recorder depends on (satisfied by `@tauri-apps/plugin-store`'s `Store`). */
export interface TranscriptStore {
  set(key: string, value: unknown): Promise<void>;
  save(): Promise<void>;
}

export type TranscriptStoreFactory = () => Promise<TranscriptStore>;

async function defaultLoadTranscriptStore(): Promise<TranscriptStore> {
  // `defaults` is a required StoreOptions field in the pinned plugin-store
  // version; the transcript file has no meaningful default beyond "empty".
  return load(TRANSCRIPT_STORE_PATH, { autoSave: false, defaults: {} });
}

export interface TranscriptRecorderDeps {
  loadStore?: TranscriptStoreFactory;
  saveIntervalMs?: number;
  now?: () => number;
}

export interface TranscriptRecorder {
  readonly entries: readonly Subtitle[];
  /** Appends `subtitle`; persistence is scheduled, throttled to at most one save per `saveIntervalMs`. */
  record(subtitle: Subtitle): void;
  /** Clears entries and persists immediately (bypassing the throttle) — a fresh session starting. */
  reset(): Promise<void>;
}

/**
 * Accumulates the session's refined subtitles and persists them to a
 * plugin-store file so the main window can export mid-session (SPEC §6).
 * Saves are throttled to at most one per second; `reset()` (a new session
 * starting) always flushes immediately so the exported file never shows a
 * stale previous session.
 */
export function createTranscriptRecorder(deps: TranscriptRecorderDeps = {}): TranscriptRecorder {
  const loadStore = deps.loadStore ?? defaultLoadTranscriptStore;
  const saveIntervalMs = deps.saveIntervalMs ?? DEFAULT_SAVE_INTERVAL_MS;
  const now = deps.now ?? Date.now;

  let entries: Subtitle[] = [];
  let storePromise: Promise<TranscriptStore> | null = null;
  let saveTimer: ReturnType<typeof setTimeout> | null = null;
  let lastSaveAt = 0;

  function getStore(): Promise<TranscriptStore> {
    if (!storePromise) {
      storePromise = loadStore();
    }
    return storePromise;
  }

  async function persistNow(): Promise<void> {
    const store = await getStore();
    await store.set(TRANSCRIPT_KEY, entries);
    await store.save();
  }

  function schedulePersist(): void {
    if (saveTimer) return;
    const elapsed = now() - lastSaveAt;
    const wait = Math.max(0, saveIntervalMs - elapsed);
    saveTimer = setTimeout(() => {
      saveTimer = null;
      lastSaveAt = now();
      void persistNow();
    }, wait);
  }

  return {
    get entries() {
      return entries;
    },
    record(subtitle: Subtitle): void {
      entries = [...entries, subtitle];
      schedulePersist();
    },
    reset(): Promise<void> {
      entries = [];
      if (saveTimer) {
        clearTimeout(saveTimer);
        saveTimer = null;
      }
      lastSaveAt = now();
      return persistNow();
    },
  };
}
