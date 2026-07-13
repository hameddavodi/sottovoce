import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { resetSettingsCache } from "../src/lib/settings";

// Overlay owns its own BackendSocket/settings store with no test-facing
// dependency-injection seam (by design, per SPEC §6 as amended: each window
// owns its own socket), so the Tauri IPC surface it calls into — plus the
// global `WebSocket` constructor BackendSocket's default adapter wraps — is
// mocked/stubbed at the module level here. `vi.hoisted` holds the shared,
// resettable state the mocks close over, since `vi.mock` factories are
// hoisted above regular `const` declarations (and can't reference them).
interface SettingsOverride {
  fontSize: number;
  dual: boolean;
  theme: "auto" | "light" | "dark";
  clickThrough: boolean;
  sourceKind: "mic" | "device";
  deviceIndex: number | null;
}

const hoisted = vi.hoisted(() => {
  const settingsOverride: SettingsOverride = {
    fontSize: 24,
    dual: false,
    theme: "auto",
    clickThrough: false,
    sourceKind: "mic",
    deviceIndex: null,
  };
  return {
    listenHandlers: new Map<string, (event: { payload: unknown }) => void>(),
    invokeCalls: [] as { cmd: string; args?: Record<string, unknown> }[],
    settingsOverride,
  };
});

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args?: Record<string, unknown>) => {
    hoisted.invokeCalls.push({ cmd, args });
    if (cmd === "get_backend_info") {
      return { port: 4000, token: "tok" };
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
  emit: async () => {},
}));

vi.mock("@tauri-apps/plugin-store", () => ({
  load: async () => ({
    get: async (key: string) => (key === "settings" ? hoisted.settingsOverride : undefined),
    set: async () => {},
    save: async () => {},
  }),
}));

import Overlay from "../src/windows/Overlay";

/**
 * Stands in for the *global* `WebSocket` constructor (via `vi.stubGlobal`),
 * which ws.ts's `BrowserSocket` adapter wraps internally — so, like a real
 * DOM WebSocket, `onmessage` must be invoked with a `{ data }`-shaped event,
 * not the raw payload directly (that convention belongs to `SocketLike`,
 * one layer up, which `BrowserSocket` translates into). Auto-opens on the
 * next microtask (like a real connection succeeding quickly) and records
 * sent frames.
 */
class FakeSocket {
  static instances: FakeSocket[] = [];

  readonly url: string;
  readyState = 0; // CONNECTING
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((event: { data: unknown }) => void) | null = null;
  sent: string[] = [];

  constructor(url: string) {
    this.url = url;
    FakeSocket.instances.push(this);
    queueMicrotask(() => {
      if (this.readyState === 3) return; // closed before it had a chance to open
      this.readyState = 1; // OPEN
      this.onopen?.();
    });
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = 3; // CLOSED
  }
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

beforeEach(() => {
  FakeSocket.instances = [];
  hoisted.listenHandlers.clear();
  hoisted.invokeCalls.length = 0;
  hoisted.settingsOverride = {
    fontSize: 24,
    dual: false,
    theme: "auto",
    clickThrough: false,
    sourceKind: "mic",
    deviceIndex: null,
  };
  resetSettingsCache();
  vi.stubGlobal("WebSocket", FakeSocket);
});

describe("Overlay", () => {
  it("renders the subtitle pill and an unobtrusive status strip without crashing", () => {
    const { container } = render(<Overlay />);
    const dragRegions = container.querySelectorAll("[data-tauri-drag-region]");
    expect(dragRegions.length).toBeGreaterThan(0);
    expect(screen.getByText("Waiting for speech…")).toBeTruthy();
    expect(screen.getByText("Idle")).toBeTruthy();
  });

  it("no longer listens for glossary-saved (each window owns its own socket per the amended SPEC §6)", async () => {
    render(<Overlay />);
    await waitFor(() => expect(hoisted.listenHandlers.has("tray-toggle-run")).toBe(true));
    expect(hoisted.listenHandlers.has("glossary-saved")).toBe(false);
    // Sanity: Overlay still owns the listeners it's supposed to.
    expect(hoisted.listenHandlers.has("settings-changed")).toBe(true);
  });

  it("StrictMode double-mount ends with exactly one live socket (no duplicate/leaked connection)", async () => {
    render(
      <StrictMode>
        <Overlay />
      </StrictMode>,
    );

    await waitFor(() => {
      const alive = FakeSocket.instances.filter((s) => s.readyState !== 3);
      expect(alive.length).toBe(1);
    });
  });

  it("tray-toggle-run sends stop while running (isRunningRef reflects the latest status, not a stale value)", async () => {
    render(<Overlay />);

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));
    await waitFor(() => expect(hoisted.listenHandlers.has("tray-toggle-run")).toBe(true));

    await act(async () => {
      socket.onmessage?.({ data: JSON.stringify({ type: "status", state: "running" }) });
    });
    await waitFor(() => expect(screen.getByText("Recording")).toBeTruthy());

    socket.sent = [];
    await act(async () => {
      hoisted.listenHandlers.get("tray-toggle-run")?.({ payload: undefined });
    });
    expect(socket.sent).toEqual([JSON.stringify({ type: "stop" })]);
  });

  it("tray-toggle-run sends start with the current settings while idle (settingsRef reflects the latest load)", async () => {
    hoisted.settingsOverride = {
      fontSize: 24,
      dual: false,
      theme: "auto",
      clickThrough: false,
      sourceKind: "device",
      deviceIndex: 3,
    };
    render(<Overlay />);

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));
    await waitFor(() => expect(hoisted.listenHandlers.has("tray-toggle-run")).toBe(true));
    // Settings load resolves asynchronously; wait for it to land in
    // settingsRef (signalled by the initial set_click_through call) before
    // toggling, so the test actually exercises "not stale" rather than
    // racing ahead of the load.
    await waitFor(() =>
      expect(hoisted.invokeCalls.some((c) => c.cmd === "set_click_through")).toBe(true),
    );

    socket.sent = [];
    await act(async () => {
      hoisted.listenHandlers.get("tray-toggle-run")?.({ payload: undefined });
    });
    expect(socket.sent).toEqual([
      JSON.stringify({ type: "start", source: { kind: "device", index: 3 } }),
    ]);
  });

  it("tray-toggle-run defaults to mic when idle and sourceKind is mic", async () => {
    render(<Overlay />);

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));
    await waitFor(() => expect(hoisted.listenHandlers.has("tray-toggle-run")).toBe(true));
    await waitFor(() =>
      expect(hoisted.invokeCalls.some((c) => c.cmd === "set_click_through")).toBe(true),
    );

    socket.sent = [];
    await act(async () => {
      hoisted.listenHandlers.get("tray-toggle-run")?.({ payload: undefined });
    });
    expect(socket.sent).toEqual([JSON.stringify({ type: "start", source: { kind: "mic" } })]);
  });
});
