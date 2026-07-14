import { emit } from "@tauri-apps/api/event";
import { load } from "@tauri-apps/plugin-store";

/** Overlay/UI settings schema (SPEC §6). Lives in the frontend only (ADR-8). */
export interface Settings {
  fontSize: number;
  dual: boolean;
  theme: "auto" | "light" | "dark";
  clickThrough: boolean;
  sourceKind: "mic" | "device" | "system";
  deviceIndex: number | null;
}

export const MIN_FONT_SIZE = 14;
export const MAX_FONT_SIZE = 48;

export const DEFAULT_SETTINGS: Settings = {
  fontSize: 24,
  dual: false,
  theme: "auto",
  clickThrough: false,
  sourceKind: "mic",
  deviceIndex: null,
};

const SETTINGS_STORE_PATH = "settings.json";
const SETTINGS_KEY = "settings";
const SETTINGS_CHANGED_EVENT = "settings-changed";

/** Minimal store surface `settings.ts` depends on (satisfied by `@tauri-apps/plugin-store`'s `Store`). */
export interface StoreLike {
  get<T>(key: string): Promise<T | undefined>;
  set(key: string, value: unknown): Promise<void>;
  save(): Promise<void>;
}

export type StoreFactory = () => Promise<StoreLike>;
export type EmitFn = <T>(event: string, payload?: T) => Promise<void>;

export interface SettingsDeps {
  loadStore?: StoreFactory;
  emit?: EmitFn;
}

async function defaultStoreFactory(): Promise<StoreLike> {
  // `defaults` is a required StoreOptions field in the pinned plugin-store
  // version; left empty because normalizeSettings() below is the single
  // source of truth for default values (also covers a corrupt/partial file).
  return load(SETTINGS_STORE_PATH, { autoSave: false, defaults: {} });
}

let cachedStore: StoreLike | null = null;
let cachedSettings: Settings | null = null;

function clampFontSize(value: number): number {
  if (Number.isNaN(value)) return DEFAULT_SETTINGS.fontSize;
  return Math.min(MAX_FONT_SIZE, Math.max(MIN_FONT_SIZE, value));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/**
 * Coerces a persisted device index to a non-negative integer or `null`. The
 * backend addresses devices by a non-negative integer index and rejects
 * anything else as `bad_command`, so floats, negatives, NaN and non-numbers
 * (including a missing/unset choice) all normalize to `null` (= no device).
 */
function normalizeDeviceIndex(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0) return null;
  return value;
}

/** Merges `raw` (untrusted, possibly partial/corrupt on-disk data) onto defaults, clamping/validating every field. */
function normalizeSettings(raw: unknown): Settings {
  if (!isRecord(raw)) return { ...DEFAULT_SETTINGS };
  const { fontSize, dual, theme, clickThrough, sourceKind, deviceIndex } = raw;
  const normalizedKind: Settings["sourceKind"] =
    sourceKind === "mic" || sourceKind === "device" || sourceKind === "system"
      ? sourceKind
      : DEFAULT_SETTINGS.sourceKind;
  return {
    fontSize: typeof fontSize === "number" ? clampFontSize(fontSize) : DEFAULT_SETTINGS.fontSize,
    dual: typeof dual === "boolean" ? dual : DEFAULT_SETTINGS.dual,
    theme:
      theme === "auto" || theme === "light" || theme === "dark" ? theme : DEFAULT_SETTINGS.theme,
    clickThrough: typeof clickThrough === "boolean" ? clickThrough : DEFAULT_SETTINGS.clickThrough,
    sourceKind: normalizedKind,
    // A device index only addresses a "device" source; mic/system always
    // normalize to null (SPEC §3.3), even if a stale value is on disk.
    deviceIndex: normalizedKind === "device" ? normalizeDeviceIndex(deviceIndex) : null,
  };
}

async function getStore(deps: SettingsDeps): Promise<StoreLike> {
  if (!cachedStore) {
    const factory = deps.loadStore ?? defaultStoreFactory;
    cachedStore = await factory();
  }
  return cachedStore;
}

/** Loads settings once (in-module cache); subsequent calls return the cached value. */
export async function getSettings(deps: SettingsDeps = {}): Promise<Settings> {
  if (cachedSettings) return cachedSettings;
  const store = await getStore(deps);
  const raw = await store.get<unknown>(SETTINGS_KEY);
  cachedSettings = normalizeSettings(raw);
  return cachedSettings;
}

/** Persists `partial` merged onto the current settings and broadcasts the full result via `settings-changed`. */
export async function updateSettings(
  partial: Partial<Settings>,
  deps: SettingsDeps = {},
): Promise<Settings> {
  const current = await getSettings(deps);
  const next = normalizeSettings({ ...current, ...partial });
  const store = await getStore(deps);
  await store.set(SETTINGS_KEY, next);
  await store.save();
  cachedSettings = next;
  const emitFn = deps.emit ?? emit;
  await emitFn(SETTINGS_CHANGED_EVENT, next);
  return next;
}

/** Clears the in-module cache. Test-only: production code never needs to re-load a fresh store instance. */
export function resetSettingsCache(): void {
  cachedStore = null;
  cachedSettings = null;
}
