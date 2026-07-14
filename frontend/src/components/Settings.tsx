import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  DEFAULT_SETTINGS,
  MAX_FONT_SIZE,
  MIN_FONT_SIZE,
  getSettings,
  updateSettings,
  type Settings as SettingsSchema,
} from "../lib/settings";
import type { AudioDevice } from "../lib/types";

/**
 * Settings tab (SPEC §6, WP10). Every control persists through
 * `lib/settings.ts#updateSettings`, which itself emits `settings-changed`
 * (the overlay window listens for that) — this component never emits that
 * event a second time. Device listing is owned by `Main`'s `BackendSocket`
 * (amended SPEC §6 ruling: no cross-window relay), so the device list and
 * the refresh trigger arrive as props.
 */
export interface SettingsProps {
  devices: AudioDevice[];
  onRefreshDevices: () => void;
  /** macOS 14.4+ AND the bundled helper is resolvable (from `hello.system_audio`). */
  systemAudioOk: boolean;
}

export function Settings({ devices, onRefreshDevices, systemAudioOk }: SettingsProps) {
  const [settings, setSettings] = useState<SettingsSchema>(DEFAULT_SETTINGS);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void getSettings().then((loadedSettings) => {
      if (cancelled) return;
      setSettings(loadedSettings);
      setLoaded(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  async function apply(partial: Partial<SettingsSchema>): Promise<void> {
    const next = await updateSettings(partial);
    setSettings(next);
  }

  async function handleClickThroughChange(enabled: boolean): Promise<void> {
    await invoke("set_click_through", { enabled });
    await apply({ clickThrough: enabled });
  }

  function handleSourceKindChange(kind: SettingsSchema["sourceKind"]): void {
    void apply({ sourceKind: kind, deviceIndex: kind === "device" ? settings.deviceIndex : null });
  }

  return (
    <div className="flex flex-col gap-6">
      {!loaded && <p className="text-sm text-neutral-500 dark:text-neutral-400">Loading settings…</p>}

      <fieldset className="flex flex-col gap-2">
        <label htmlFor="font-size" className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Subtitle font size — {settings.fontSize}px
        </label>
        <input
          id="font-size"
          type="range"
          min={MIN_FONT_SIZE}
          max={MAX_FONT_SIZE}
          value={settings.fontSize}
          onChange={(e) => void apply({ fontSize: Number(e.target.value) })}
          className="w-full max-w-sm accent-blue-600"
        />
      </fieldset>

      <fieldset className="flex items-center gap-2">
        <input
          id="dual-mode"
          type="checkbox"
          checked={settings.dual}
          onChange={(e) => void apply({ dual: e.target.checked })}
          className="h-4 w-4 accent-blue-600"
        />
        <label htmlFor="dual-mode" className="text-sm text-neutral-900 dark:text-neutral-100">
          Show Italian + English (dual subtitles). Unchecked shows English only.
        </label>
      </fieldset>

      <fieldset className="flex flex-col gap-2">
        <label htmlFor="theme" className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Theme
        </label>
        <select
          id="theme"
          value={settings.theme}
          onChange={(e) => void apply({ theme: e.target.value as SettingsSchema["theme"] })}
          className="w-full max-w-xs rounded border border-neutral-300 bg-white px-2 py-1.5 text-sm dark:border-neutral-600 dark:bg-neutral-800 dark:text-neutral-100"
        >
          <option value="auto">Match system</option>
          <option value="light">Light</option>
          <option value="dark">Dark</option>
        </select>
      </fieldset>

      <fieldset className="flex items-center gap-2">
        <input
          id="click-through"
          type="checkbox"
          checked={settings.clickThrough}
          onChange={(e) => void handleClickThroughChange(e.target.checked)}
          className="h-4 w-4 accent-blue-600"
        />
        <label htmlFor="click-through" className="text-sm text-neutral-900 dark:text-neutral-100">
          Click-through overlay (mouse clicks pass through the subtitle overlay)
        </label>
      </fieldset>

      <fieldset className="flex flex-col gap-2">
        <label htmlFor="source-kind" className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Audio input source
        </label>
        <div className="flex flex-wrap items-center gap-2">
          <select
            id="source-kind"
            value={settings.sourceKind}
            onChange={(e) => handleSourceKindChange(e.target.value as SettingsSchema["sourceKind"])}
            className="rounded border border-neutral-300 bg-white px-2 py-1.5 text-sm dark:border-neutral-600 dark:bg-neutral-800 dark:text-neutral-100"
          >
            <option value="mic">Microphone (default)</option>
            <option value="device">Specific device</option>
            <option value="system" disabled={!systemAudioOk}>
              System audio (macOS 14.4+)
            </option>
          </select>
          {settings.sourceKind === "device" && (
            <select
              aria-label="Input device"
              value={settings.deviceIndex ?? ""}
              onChange={(e) => void apply({ deviceIndex: Number(e.target.value) })}
              className="rounded border border-neutral-300 bg-white px-2 py-1.5 text-sm dark:border-neutral-600 dark:bg-neutral-800 dark:text-neutral-100"
            >
              <option value="" disabled>
                Select a device…
              </option>
              {devices.map((device) => (
                <option key={device.index} value={device.index}>
                  {device.name}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            onClick={onRefreshDevices}
            className="rounded border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-900 dark:border-neutral-600 dark:text-neutral-100"
          >
            Refresh devices
          </button>
        </div>
        {settings.sourceKind === "device" && devices.length === 0 && (
          <p className="text-xs text-neutral-500 dark:text-neutral-400">
            No devices found yet — click Refresh devices.
          </p>
        )}
        {settings.sourceKind === "system" && !systemAudioOk ? (
          <p
            role="alert"
            className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800 dark:border-amber-800 dark:bg-amber-950 dark:text-amber-200"
          >
            The saved source “System audio” isn’t available on this Mac (it needs macOS 14.4 or
            later). Switch to Microphone or a specific device, or use the BlackHole fallback in
            Setup.
          </p>
        ) : (
          !systemAudioOk && (
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              System audio capture needs macOS 14.4 or later.
            </p>
          )
        )}
      </fieldset>
    </div>
  );
}
