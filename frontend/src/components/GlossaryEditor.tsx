import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";

/**
 * Glossary editor (SPEC §6, ADR-8, WP10). Persists via the Rust
 * `load_glossary`/`save_glossary` commands (glossary lives on disk, read
 * directly by the backend daemon — not over the WebSocket). `onSaved` is
 * wired by `Main` to send `{"type":"reload_glossary"}` on its own
 * `BackendSocket` after every successful save (amended SPEC §6 ruling: no
 * cross-window relay).
 */
export interface GlossaryEditorProps {
  onSaved: () => void;
}

interface GlossaryEntry {
  source: string;
  target: string | null;
}

interface StoredGlossary {
  entries: GlossaryEntry[];
}

function isGlossaryEntry(value: unknown): value is GlossaryEntry {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return typeof record.source === "string" && (record.target === null || typeof record.target === "string");
}

/** Parses the raw `load_glossary` result (SPEC §4 glossary.py schema). Empty string → empty list; throws on any other malformed shape. */
function parseStoredGlossary(raw: string): GlossaryEntry[] {
  const trimmed = raw.trim();
  if (trimmed === "") return [];
  const parsed: unknown = JSON.parse(trimmed);
  if (typeof parsed !== "object" || parsed === null) {
    throw new Error("glossary file is not a JSON object");
  }
  const entries = (parsed as Record<string, unknown>).entries;
  if (!Array.isArray(entries) || !entries.every(isGlossaryEntry)) {
    throw new Error("glossary 'entries' must be an array of {source, target}");
  }
  return entries;
}

type LoadState = "loading" | "ready" | "error";

export function GlossaryEditor({ onSaved }: GlossaryEditorProps) {
  const [entries, setEntries] = useState<GlossaryEntry[]>([]);
  const [loadState, setLoadState] = useState<LoadState>("loading");
  const [loadErrorMessage, setLoadErrorMessage] = useState<string | null>(null);
  const [newSource, setNewSource] = useState("");
  const [newTarget, setNewTarget] = useState("");
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [saveErrorMessage, setSaveErrorMessage] = useState<string | null>(null);

  // Retry re-runs the load by bumping this counter (the effect keys off it).
  const [reloadCount, setReloadCount] = useState(0);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const raw = await invoke<string>("load_glossary");
        if (cancelled) return;
        setEntries(parseStoredGlossary(raw));
        setLoadState("ready");
      } catch (err) {
        if (cancelled) return;
        // Do NOT fall back to an editable empty list: a Save from that state
        // would overwrite the real on-disk glossary we merely failed to read.
        // Keep the table hidden until the user retries or explicitly opts into
        // starting over empty.
        setLoadErrorMessage(err instanceof Error ? err.message : String(err));
        setLoadState("error");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [reloadCount]);

  function handleRetry(): void {
    setLoadState("loading");
    setLoadErrorMessage(null);
    setReloadCount((count) => count + 1);
  }

  function handleStartEmpty(): void {
    setEntries([]);
    setLoadErrorMessage(null);
    setLoadState("ready");
  }

  function markDirty(next: GlossaryEntry[]): void {
    setEntries(next);
    setSaved(false);
  }

  function handleAdd(): void {
    const source = newSource.trim();
    if (source === "") return;
    const target = newTarget.trim();
    markDirty([...entries, { source, target: target === "" ? null : target }]);
    setNewSource("");
    setNewTarget("");
  }

  function handleSourceChange(index: number, value: string): void {
    markDirty(entries.map((entry, i) => (i === index ? { ...entry, source: value } : entry)));
  }

  function handleTargetChange(index: number, value: string): void {
    markDirty(
      entries.map((entry, i) => (i === index ? { ...entry, target: value === "" ? null : value } : entry)),
    );
  }

  function handleDelete(index: number): void {
    markDirty(entries.filter((_, i) => i !== index));
  }

  const hasInvalidRow = entries.some((entry) => entry.source.trim() === "");

  async function handleSave(): Promise<void> {
    setSaving(true);
    setSaveErrorMessage(null);
    try {
      const payload: StoredGlossary = { entries };
      await invoke("save_glossary", { json: JSON.stringify(payload) });
      setSaved(true);
      onSaved();
    } catch (err) {
      setSaveErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="flex flex-col gap-4">
      <p className="text-sm text-neutral-600 dark:text-neutral-400">
        Terms the translator should keep verbatim, or replace with a specific English target. Leave the
        target blank to never translate a term.
      </p>

      {loadState === "loading" && (
        <p className="text-sm text-neutral-500 dark:text-neutral-400">Loading glossary…</p>
      )}
      {loadState === "error" && (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
        >
          <p>
            Could not load the saved glossary ({loadErrorMessage}). Editing now would overwrite the file
            on disk when you save, so it stays locked until you retry or choose to start over.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={handleRetry}
              className="rounded border border-red-300 bg-white px-3 py-1.5 text-sm font-medium text-red-800 dark:border-red-700 dark:bg-red-950 dark:text-red-200"
            >
              Retry
            </button>
            <button
              type="button"
              onClick={handleStartEmpty}
              className="rounded border border-red-300 bg-white px-3 py-1.5 text-sm font-medium text-red-800 dark:border-red-700 dark:bg-red-950 dark:text-red-200"
            >
              Start with an empty glossary
            </button>
          </div>
        </div>
      )}

      {loadState === "ready" && (
        <>
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-neutral-200 text-xs tracking-wide text-neutral-500 uppercase dark:border-neutral-700 dark:text-neutral-400">
                <th className="py-1.5 pr-2 font-medium">Source (Italian)</th>
                <th className="py-1.5 pr-2 font-medium">Target (English)</th>
                <th className="py-1.5 font-medium">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {entries.length === 0 ? (
                <tr>
                  <td colSpan={3} className="py-3 text-sm text-neutral-500 dark:text-neutral-400">
                    No glossary entries yet.
                  </td>
                </tr>
              ) : (
                entries.map((entry, index) => (
                  <tr key={index} className="border-b border-neutral-100 dark:border-neutral-800">
                    <td className="py-1.5 pr-2">
                      <input
                        aria-label={`Source term ${index + 1}`}
                        value={entry.source}
                        onChange={(e) => handleSourceChange(index, e.target.value)}
                        className="w-full rounded border border-neutral-300 px-2 py-1 dark:border-neutral-600 dark:bg-neutral-800"
                      />
                    </td>
                    <td className="py-1.5 pr-2">
                      <input
                        aria-label={`Target term ${index + 1}`}
                        title="Leave blank to never translate this term"
                        value={entry.target ?? ""}
                        onChange={(e) => handleTargetChange(index, e.target.value)}
                        className="w-full rounded border border-neutral-300 px-2 py-1 dark:border-neutral-600 dark:bg-neutral-800"
                      />
                    </td>
                    <td className="py-1.5 text-right">
                      <button
                        type="button"
                        aria-label={`Delete row ${index + 1}`}
                        onClick={() => handleDelete(index)}
                        className="rounded border border-neutral-300 px-2 py-1 text-xs font-medium text-neutral-700 dark:border-neutral-600 dark:text-neutral-300"
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>

          <div className="flex flex-wrap items-end gap-2 border-t border-neutral-200 pt-3 dark:border-neutral-700">
            <div className="flex flex-col gap-1">
              <label htmlFor="glossary-new-source" className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
                Source
              </label>
              <input
                id="glossary-new-source"
                value={newSource}
                onChange={(e) => setNewSource(e.target.value)}
                className="rounded border border-neutral-300 px-2 py-1 text-sm dark:border-neutral-600 dark:bg-neutral-800"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="glossary-new-target" className="text-xs font-medium text-neutral-600 dark:text-neutral-400">
                Target (blank = never translate)
              </label>
              <input
                id="glossary-new-target"
                value={newTarget}
                onChange={(e) => setNewTarget(e.target.value)}
                className="rounded border border-neutral-300 px-2 py-1 text-sm dark:border-neutral-600 dark:bg-neutral-800"
              />
            </div>
            <button
              type="button"
              onClick={handleAdd}
              disabled={newSource.trim() === ""}
              className="rounded bg-neutral-800 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-900"
            >
              Add row
            </button>
          </div>

          {hasInvalidRow && (
            <p className="text-xs text-amber-600 dark:text-amber-400">
              Every row needs a source term before saving.
            </p>
          )}
          {saveErrorMessage && (
            <p
              role="alert"
              className="rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
            >
              Save failed: {saveErrorMessage}
            </p>
          )}

          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => void handleSave()}
              disabled={saving || hasInvalidRow}
              className="rounded bg-blue-600 px-4 py-1.5 text-sm font-medium text-white disabled:opacity-50"
            >
              {saving ? "Saving…" : "Save glossary"}
            </button>
            {saved && (
              <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">Saved</span>
            )}
          </div>
        </>
      )}
    </div>
  );
}
