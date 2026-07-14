import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import type { AudioDevice } from "../src/lib/types";
import type { DownloadProgressInfo } from "../src/components/Onboarding";

// Onboarding is props-driven for the models/devices state machine, but talks
// directly to Tauri for the BlackHole installer flow (install_blackhole +
// check_blackhole_installed + blackhole-install-output/blackhole-terminal-opened)
// — mock that IPC surface at the module level, same pattern as
// tests/Overlay.test.tsx.
const hoisted = vi.hoisted(() => ({
  listenHandlers: new Map<string, (event: { payload: unknown }) => void>(),
  invokeCalls: [] as { cmd: string; args?: Record<string, unknown> }[],
  installBlackholeImpl: async () => {},
  checkBlackholeInstalledImpl: async () => false as boolean,
  microphoneStatusImpl: async () => "not_determined" as string,
  openMicSettingsImpl: async () => {},
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args?: Record<string, unknown>) => {
    hoisted.invokeCalls.push({ cmd, args });
    if (cmd === "install_blackhole") {
      return hoisted.installBlackholeImpl();
    }
    if (cmd === "check_blackhole_installed") {
      return hoisted.checkBlackholeInstalledImpl();
    }
    if (cmd === "microphone_status") {
      return hoisted.microphoneStatusImpl();
    }
    if (cmd === "open_mic_settings") {
      return hoisted.openMicSettingsImpl();
    }
    return null;
  },
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: async (event: string, handler: (e: { payload: unknown }) => void) => {
    hoisted.listenHandlers.set(event, handler);
    return () => {
      hoisted.listenHandlers.delete(event);
    };
  },
}));

import { Onboarding, type OnboardingProps } from "../src/components/Onboarding";

function makeProps(overrides: Partial<OnboardingProps> = {}): OnboardingProps {
  return {
    modelsReady: false,
    isDownloading: false,
    progress: {},
    downloadErrorMessage: null,
    onDownloadModels: vi.fn(),
    devices: [],
    onListDevices: vi.fn(),
    systemAudioOk: true,
    ...overrides,
  };
}

beforeEach(() => {
  hoisted.listenHandlers.clear();
  hoisted.invokeCalls.length = 0;
  hoisted.installBlackholeImpl = async () => {};
  hoisted.checkBlackholeInstalledImpl = async () => false;
  hoisted.microphoneStatusImpl = async () => "not_determined";
  hoisted.openMicSettingsImpl = async () => {};
});

afterEach(() => {
  cleanup();
});

describe("Onboarding — model download step", () => {
  it("shows the download button when models are not ready and calls onDownloadModels when clicked", () => {
    const onDownloadModels = vi.fn();
    render(<Onboarding {...makeProps({ onDownloadModels })} />);

    const button = screen.getByRole("button", { name: /download models/i });
    button.click();
    expect(onDownloadModels).toHaveBeenCalledTimes(1);
  });

  it("renders per-model progress bars from the progress prop", () => {
    const progress: Record<string, DownloadProgressInfo> = {
      asr: { model: "asr", pct: 42.5, bytes_done: 400_000_000, bytes_total: 864_000_000 },
      llm: { model: "llm", pct: 10, bytes_done: 226_000_000, bytes_total: 2_260_000_000 },
    };
    render(<Onboarding {...makeProps({ progress, isDownloading: true })} />);

    expect(screen.getByText("asr")).toBeTruthy();
    expect(screen.getByText("llm")).toBeTruthy();
    expect(screen.getByText(/42%|43%/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /downloading/i })).toBeTruthy();
  });

  it("shows the error message and a retry affordance when downloadErrorMessage is set", () => {
    render(<Onboarding {...makeProps({ downloadErrorMessage: "model download failed: disk full" })} />);

    expect(screen.getByRole("alert").textContent).toContain("disk full");
    expect(screen.getByRole("button", { name: /retry download/i })).toBeTruthy();
  });

  it("shows the ready state and hides the download button once modelsReady is true", () => {
    render(<Onboarding {...makeProps({ modelsReady: true })} />);

    expect(screen.getByText(/all models are downloaded/i)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /download models/i })).toBeNull();
  });
});

describe("Onboarding — audio / BlackHole step", () => {
  it("calls onListDevices once on mount", () => {
    const onListDevices = vi.fn();
    render(<Onboarding {...makeProps({ onListDevices })} />);
    expect(onListDevices).toHaveBeenCalledTimes(1);
  });

  it("detects BlackHole from the devices prop and hides the numbered instructions", () => {
    const devices: AudioDevice[] = [{ index: 0, name: "BlackHole 2ch" }];
    render(<Onboarding {...makeProps({ devices })} />);

    expect(screen.getByText(/blackhole detected/i)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^install blackhole$/i })).toBeNull();
  });

  it("shows numbered install instructions when BlackHole is not present", () => {
    const devices: AudioDevice[] = [{ index: 0, name: "MacBook Pro Microphone" }];
    render(<Onboarding {...makeProps({ devices })} />);

    expect(screen.queryByText(/blackhole detected/i)).toBeNull();
    expect(screen.getByRole("button", { name: /^install blackhole$/i })).toBeTruthy();
    expect(screen.getByText(/audio midi setup/i)).toBeTruthy();
    expect(screen.getAllByText(/multi-output device/i).length).toBeGreaterThanOrEqual(2);
  });

  it("re-check devices button calls onListDevices again", () => {
    const onListDevices = vi.fn();
    render(<Onboarding {...makeProps({ onListDevices })} />);
    onListDevices.mockClear();

    screen.getByRole("button", { name: /re-check devices/i }).click();
    expect(onListDevices).toHaveBeenCalledTimes(1);
  });

  it("streams output, awaits Verify after Terminal opens, and shows Installed only after check_blackhole_installed passes", async () => {
    render(<Onboarding {...makeProps()} />);

    await waitFor(() => expect(hoisted.listenHandlers.has("blackhole-install-output")).toBe(true));
    await waitFor(() => expect(hoisted.listenHandlers.has("blackhole-terminal-opened")).toBe(true));

    await act(async () => {
      screen.getByRole("button", { name: /^install blackhole$/i }).click();
    });
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "install_blackhole")).toBe(true));

    act(() => {
      hoisted.listenHandlers.get("blackhole-install-output")?.({ payload: "==> Downloading blackhole-2ch" });
    });
    expect(screen.getByText(/downloading blackhole-2ch/i)).toBeTruthy();

    // Terminal opened is NOT "installed": the user must finish in Terminal and
    // click Verify. No Installed badge yet.
    act(() => {
      hoisted.listenHandlers.get("blackhole-terminal-opened")?.({ payload: { success: true } });
    });
    expect(screen.getByText(/finish the install in terminal/i)).toBeTruthy();
    expect(screen.queryByText(/^installed$/i)).toBeNull();

    // Verify is the only path to success: it runs check_blackhole_installed.
    hoisted.checkBlackholeInstalledImpl = async () => true;
    await act(async () => {
      screen.getByRole("button", { name: /^verify$/i }).click();
    });
    await waitFor(() =>
      expect(hoisted.invokeCalls.some((c) => c.cmd === "check_blackhole_installed")).toBe(true),
    );
    await waitFor(() => expect(screen.getByText(/^installed$/i)).toBeTruthy());
  });

  it("shows manual instructions with the brew command when Terminal could not be opened (success=false)", async () => {
    render(<Onboarding {...makeProps()} />);
    await waitFor(() => expect(hoisted.listenHandlers.has("blackhole-terminal-opened")).toBe(true));

    await act(async () => {
      screen.getByRole("button", { name: /^install blackhole$/i }).click();
    });
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "install_blackhole")).toBe(true));

    act(() => {
      hoisted.listenHandlers.get("blackhole-terminal-opened")?.({ payload: { success: false } });
    });
    expect(screen.getByText(/could not open terminal/i)).toBeTruthy();
    expect(screen.getAllByText(/brew install --cask blackhole-2ch/i).length).toBeGreaterThanOrEqual(1);
    // Verify is still offered so the user can confirm after a manual install.
    expect(screen.getByRole("button", { name: /^verify$/i })).toBeTruthy();
  });

  it("Verify with BlackHole still not installed shows a try-again note and no Installed badge", async () => {
    render(<Onboarding {...makeProps()} />);
    await waitFor(() => expect(hoisted.listenHandlers.has("blackhole-terminal-opened")).toBe(true));

    await act(async () => {
      screen.getByRole("button", { name: /^install blackhole$/i }).click();
    });
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "install_blackhole")).toBe(true));

    act(() => {
      hoisted.listenHandlers.get("blackhole-terminal-opened")?.({ payload: { success: true } });
    });

    hoisted.checkBlackholeInstalledImpl = async () => false;
    await act(async () => {
      screen.getByRole("button", { name: /^verify$/i }).click();
    });
    await waitFor(() => expect(screen.getByText(/isn't installed yet/i)).toBeTruthy());
    expect(screen.queryByText(/^installed$/i)).toBeNull();
  });
});

describe("Onboarding — native system-audio (primary path)", () => {
  it("shows the native system-audio path and a manual-settings button when supported", () => {
    render(<Onboarding {...makeProps({ systemAudioOk: true })} />);

    expect(screen.getByText(/system audio recording/i)).toBeTruthy();
    expect(screen.getByRole("button", { name: /open system audio settings/i })).toBeTruthy();
    // No unavailable note when it's supported.
    expect(screen.queryByText(/available on this Mac/i)).toBeNull();
  });

  it("invokes open_system_audio_settings when the manual-settings button is clicked", async () => {
    render(<Onboarding {...makeProps({ systemAudioOk: true })} />);

    await act(async () => {
      screen.getByRole("button", { name: /open system audio settings/i }).click();
    });
    expect(hoisted.invokeCalls.some((c) => c.cmd === "open_system_audio_settings")).toBe(true);
  });

  it("shows the unavailable note and no manual-settings button when unsupported", () => {
    render(<Onboarding {...makeProps({ systemAudioOk: false })} />);

    expect(screen.getByText(/available on this Mac/i)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /open system audio settings/i })).toBeNull();
  });

  it("demotes the BlackHole wizard under a 'Fallback for macOS 14.0–14.3' disclosure", () => {
    render(<Onboarding {...makeProps({ systemAudioOk: true, devices: [{ index: 0, name: "MacBook Pro Microphone" }] })} />);

    expect(screen.getByText(/fallback for macOS 14\.0/i)).toBeTruthy();
    // The wizard internals still render inside the disclosure (untouched).
    expect(screen.getByRole("button", { name: /^install blackhole$/i })).toBeTruthy();
  });
});

describe("Onboarding — microphone permission", () => {
  it("checks microphone_status on mount and shows nothing when authorized", async () => {
    hoisted.microphoneStatusImpl = async () => "authorized";
    render(<Onboarding {...makeProps()} />);

    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "microphone_status")).toBe(true));
    expect(screen.queryByText(/microphone access is denied/i)).toBeNull();
  });

  it("shows the denied warning and settings button when microphone_status is denied", async () => {
    hoisted.microphoneStatusImpl = async () => "denied";
    render(<Onboarding {...makeProps()} />);

    await waitFor(() => expect(screen.getByText(/microphone access is denied/i)).toBeTruthy());
    expect(screen.getByText(/privacy & security → microphone/i)).toBeTruthy();
    expect(screen.getByRole("button", { name: /open microphone settings/i })).toBeTruthy();
  });

  it("invokes open_mic_settings when the settings button is clicked", async () => {
    hoisted.microphoneStatusImpl = async () => "denied";
    render(<Onboarding {...makeProps()} />);

    await waitFor(() => expect(screen.getByRole("button", { name: /open microphone settings/i })).toBeTruthy());

    await act(async () => {
      screen.getByRole("button", { name: /open microphone settings/i }).click();
    });
    expect(hoisted.invokeCalls.some((c) => c.cmd === "open_mic_settings")).toBe(true);
  });

  it("does not show the denied warning for not_determined or restricted", async () => {
    hoisted.microphoneStatusImpl = async () => "not_determined";
    render(<Onboarding {...makeProps()} />);
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "microphone_status")).toBe(true));
    expect(screen.queryByText(/microphone access is denied/i)).toBeNull();
  });

  it("re-checks microphone_status when the Re-check devices button is clicked", async () => {
    const onListDevices = vi.fn();
    render(<Onboarding {...makeProps({ onListDevices })} />);
    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "microphone_status")).toBe(true));
    hoisted.invokeCalls.length = 0;

    hoisted.microphoneStatusImpl = async () => "denied";
    await act(async () => {
      screen.getByRole("button", { name: /re-check devices/i }).click();
    });

    await waitFor(() => expect(hoisted.invokeCalls.some((c) => c.cmd === "microphone_status")).toBe(true));
    await waitFor(() => expect(screen.getByText(/microphone access is denied/i)).toBeTruthy());
  });
});
