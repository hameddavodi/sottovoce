import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { resetSettingsCache } from "../src/lib/settings";

// Settings loads/persists through lib/settings.ts, which talks to the Tauri
// plugin-store (getSettings) and the event bus (updateSettings emits
// settings-changed), plus invoke() for click-through. Mock that IPC surface at
// the module level, same pattern as tests/Overlay.test.tsx; `vi.hoisted` holds
// the resettable persisted-settings the store mock returns.
const hoisted = vi.hoisted(() => ({
  settingsOverride: {
    fontSize: 24,
    dual: false,
    theme: "auto",
    clickThrough: false,
    sourceKind: "mic",
    deviceIndex: null,
  } as {
    fontSize: number;
    dual: boolean;
    theme: "auto" | "light" | "dark";
    clickThrough: boolean;
    sourceKind: "mic" | "device" | "system";
    deviceIndex: number | null;
  },
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async () => null,
}));

vi.mock("@tauri-apps/api/event", () => ({
  emit: async () => {},
}));

vi.mock("@tauri-apps/plugin-store", () => ({
  load: async () => ({
    get: async (key: string) => (key === "settings" ? hoisted.settingsOverride : undefined),
    set: async () => {},
    save: async () => {},
  }),
}));

import { Settings } from "../src/components/Settings";

function renderSettings(systemAudioOk: boolean): void {
  render(<Settings devices={[]} onRefreshDevices={() => {}} systemAudioOk={systemAudioOk} />);
}

function systemOption(): HTMLOptionElement {
  return screen.getByRole("option", { name: /system audio/i }) as HTMLOptionElement;
}

beforeEach(() => {
  resetSettingsCache();
  hoisted.settingsOverride = {
    fontSize: 24,
    dual: false,
    theme: "auto",
    clickThrough: false,
    sourceKind: "mic",
    deviceIndex: null,
  };
});

afterEach(() => {
  cleanup();
});

describe("Settings — audio source picker (system audio)", () => {
  it("enables the System audio option and shows no hint when supported", async () => {
    renderSettings(true);
    await waitFor(() => expect(screen.queryByText(/loading settings/i)).toBeNull());

    expect(systemOption().disabled).toBe(false);
    expect(screen.queryByText(/needs macOS 14\.4/i)).toBeNull();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("disables the System audio option and shows a hint when unsupported", async () => {
    renderSettings(false);
    await waitFor(() => expect(screen.queryByText(/loading settings/i)).toBeNull());

    expect(systemOption().disabled).toBe(true);
    expect(screen.getByText(/needs macOS 14\.4/i)).toBeTruthy();
    // Not the stronger warning — the persisted source is still mic here.
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("warns when the persisted source is 'system' but the Mac is unsupported", async () => {
    hoisted.settingsOverride = { ...hoisted.settingsOverride, sourceKind: "system" };
    renderSettings(false);

    await waitFor(() => expect(screen.getByRole("alert")).toBeTruthy());
    expect(screen.getByRole("alert").textContent).toMatch(/available on this Mac/i);
    // The plain "needs macOS 14.4" hint gives way to the stronger warning.
    expect(screen.queryByText(/^System audio capture needs macOS 14\.4/i)).toBeNull();
  });

  it("keeps the System audio option enabled and selected when persisted and supported", async () => {
    hoisted.settingsOverride = { ...hoisted.settingsOverride, sourceKind: "system" };
    renderSettings(true);
    await waitFor(() => expect(screen.queryByText(/loading settings/i)).toBeNull());

    expect(systemOption().disabled).toBe(false);
    expect(screen.queryByRole("alert")).toBeNull();
    const select = screen.getByLabelText(/audio input source/i) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe("system"));
  });
});
