import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { load as loadPluginStore } from "@tauri-apps/plugin-store";
import type { Subtitle } from "../lib/types";
import { toSrt, toTxt } from "../lib/srt";

/**
 * Export tab (SPEC §6, WP10). Reads the session transcript the overlay
 * window accumulates in the plugin-store file `session-transcript.json`
 * (key `entries`, written by `lib/transcript.ts` — WP8-owned, read-only
 * here) and offers `.txt`/`.srt` export via the Rust `export_transcript`
 * command (dialog save; `null` result = user cancelled).
 */
const TRANSCRIPT_STORE_PATH = "session-transcript.json";
const TRANSCRIPT_KEY = "entries";

interface TranscriptReadStore {
  get<T>(key: string): Promise<T | undefined>;
}

function isSubtitleArray(value: unknown): value is Subtitle[] {
  return Array.isArray(value);
}

/** Pure fetch, no component state touched here — keeps the mount effect's setState calls confined to its own `.then()`/`.catch()` continuations. */
async function fetchTranscriptEntries(): Promise<Subtitle[]> {
  // `defaults` is a required StoreOptions field in the pinned plugin-store
  // version (mirrors lib/transcript.ts's own store-open call).
  const store: TranscriptReadStore = await loadPluginStore(TRANSCRIPT_STORE_PATH, {
    autoSave: false,
    defaults: {},
  });
  const raw = await store.get<unknown>(TRANSCRIPT_KEY);
  return isSubtitleArray(raw) ? raw : [];
}

type LoadState = "loading" | "ready" | "error";

function formatDuration(totalSeconds: number): string {
  const total = Math.max(0, Math.round(totalSeconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function ExportPanel() {
  const [entries, setEntries] = useState<Subtitle[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);

  // Mount load: relies on the "loading" initial state above rather than
  // setting it again synchronously here, so every setState call below runs
  // from the resumed (post-await) `.then()`/`.catch()` continuation, not
  // synchronously from the effect body itself.
  useEffect(() => {
    let cancelled = false;
    void fetchTranscriptEntries()
      .then((result) => {
        if (cancelled) return;
        setEntries(result);
        setLoadState("ready");
      })
      .catch(() => {
        if (cancelled) return;
        setEntries([]);
        setLoadState("error");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function refresh(): void {
    setLoadState("loading");
    void fetchTranscriptEntries()
      .then((result) => {
        setEntries(result);
        setLoadState("ready");
      })
      .catch(() => {
        setEntries([]);
        setLoadState("error");
      });
  }

  const count = entries.length;
  const duration =
    count === 0
      ? 0
      : Math.max(...entries.map((entry) => entry.t_end)) -
        Math.min(...entries.map((entry) => entry.t_start));

  async function handleExport(format: "txt" | "srt"): Promise<void> {
    setExporting(true);
    setExportNotice(null);
    try {
      const content = format === "srt" ? toSrt(entries) : toTxt(entries);
      const path = await invoke<string | null>("export_transcript", { content, format });
      setExportNotice(path ? `Saved to ${path}` : "Export cancelled.");
    } catch (err) {
      setExportNotice(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExporting(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
            {count} subtitle{count === 1 ? "" : "s"} captured
          </p>
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            Session duration: {formatDuration(duration)}
          </p>
        </div>
        <button
          type="button"
          onClick={refresh}
          className="rounded border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-900 dark:border-neutral-600 dark:text-neutral-100"
        >
          Refresh
        </button>
      </div>

      {loadState === "loading" && (
        <p className="text-sm text-neutral-500 dark:text-neutral-400">Loading transcript…</p>
      )}
      {loadState === "error" && (
        <p
          role="alert"
          className="rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
        >
          Could not read the session transcript.
        </p>
      )}
      {loadState === "ready" && count === 0 && (
        <p className="text-sm text-neutral-500 dark:text-neutral-400">
          No transcript yet — start a session from the tray to capture subtitles.
        </p>
      )}

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => void handleExport("txt")}
          disabled={count === 0 || exporting}
          className="rounded bg-blue-600 px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
        >
          Export .txt
        </button>
        <button
          type="button"
          onClick={() => void handleExport("srt")}
          disabled={count === 0 || exporting}
          className="rounded bg-blue-600 px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
        >
          Export .srt
        </button>
      </div>

      {exportNotice && <p className="text-sm text-neutral-700 dark:text-neutral-300">{exportNotice}</p>}
    </div>
  );
}
