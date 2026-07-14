import { StrictMode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { resetSettingsCache } from "../src/lib/settings";

// Main owns its own BackendSocket + settings store with no test-facing
// dependency-injection seam (by design, mirroring tests/Overlay.test.tsx),
// so the Tauri IPC surface it calls into — plus the global `WebSocket`
// constructor BackendSocket's default adapter wraps — is mocked/stubbed at
// the module level here.
const hoisted = vi.hoisted(() => ({
  listenHandlers: new Map<string, (event: { payload: unknown }) => void>(),
  invokeCalls: [] as { cmd: string; args?: Record<string, unknown> }[],
  settingsOverride: {
    fontSize: 24,
    dual: false,
    theme: "auto" as "auto" | "light" | "dark",
    clickThrough: false,
    sourceKind: "mic" as "mic" | "device",
    deviceIndex: null as number | null,
  },
}));

function defaultSettingsOverride(): typeof hoisted.settingsOverride {
  return {
    fontSize: 24,
    dual: false,
    theme: "auto",
    clickThrough: false,
    sourceKind: "mic",
    deviceIndex: null,
  };
}

vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args?: Record<string, unknown>) => {
    hoisted.invokeCalls.push({ cmd, args });
    if (cmd === "get_backend_info") {
      return { port: 4000, token: "tok" };
    }
    if (cmd === "load_glossary") {
      return "";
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

import Main from "../src/windows/Main";

/** Stands in for the DOM `matchMedia` API (unimplemented in jsdom) so "auto" theme resolution is testable. */
function stubMatchMedia(matches: boolean): void {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
}

/** Mirrors tests/Overlay.test.tsx's FakeSocket: stands in for the global `WebSocket` ctor. */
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

function sendServerEvent(socket: FakeSocket, event: unknown): void {
  socket.onmessage?.({ data: JSON.stringify(event) });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  delete document.documentElement.dataset.theme;
});

beforeEach(() => {
  FakeSocket.instances = [];
  hoisted.listenHandlers.clear();
  hoisted.invokeCalls.length = 0;
  hoisted.settingsOverride = defaultSettingsOverride();
  resetSettingsCache();
  vi.stubGlobal("WebSocket", FakeSocket);
  stubMatchMedia(false); // default: system prefers light, overridden per-test where relevant
});

describe("Main", () => {
  it("renders all four tabs and defaults to the Setup tab", async () => {
    render(<Main />);

    expect(screen.getByRole("tab", { name: "Setup" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Settings" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Glossary" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Export" })).toBeTruthy();

    // Setup tab (Onboarding's model-download step) is the default content.
    await waitFor(() => expect(screen.getByRole("button", { name: /download models/i })).toBeTruthy());
    expect(screen.getByRole("tab", { name: "Setup" }).getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tab", { name: "Settings" }).getAttribute("aria-selected")).toBe("false");
  });

  it("StrictMode double-mount ends with exactly one live socket (no duplicate/leaked connection)", async () => {
    render(
      <StrictMode>
        <Main />
      </StrictMode>,
    );

    await waitFor(() => {
      const alive = FakeSocket.instances.filter((s) => s.readyState !== 3);
      expect(alive.length).toBe(1);
    });
  });

  it("shows a disconnected banner initially, then hides it once the socket opens", async () => {
    render(<Main />);
    expect(screen.getByRole("status").textContent).toMatch(/connecting/i);

    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    await waitFor(() => expect(FakeSocket.instances[0].readyState).toBe(1));
    await waitFor(() => expect(screen.queryByRole("status")).toBeNull());
  });

  it("auto-switches from Setup to Settings once onboarding completes (models ready + a devices listing)", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "hello", version: "1.0.0", models_ready: false, state: "idle", system_audio: false });
    });
    expect(screen.getByRole("tab", { name: "Setup" }).getAttribute("aria-selected")).toBe("true");

    // Success path per the current backend semantics: download_models only
    // downloads to disk (it no longer warms engines — engines warm lazily on
    // first start via a separate loading_models status), so a successful
    // download goes straight from downloading to idle with no loading_models
    // step in between. Don't bake the old "download_models warms engines"
    // assumption back into this test.
    await act(async () => {
      sendServerEvent(socket, { type: "status", state: "downloading" });
    });
    await act(async () => {
      sendServerEvent(socket, { type: "status", state: "idle" });
    });
    await act(async () => {
      sendServerEvent(socket, {
        type: "devices",
        devices: [{ index: 0, name: "MacBook Pro Microphone" }],
      });
    });

    await waitFor(() =>
      expect(screen.getByRole("tab", { name: "Settings" }).getAttribute("aria-selected")).toBe("true"),
    );
  });

  it("a model_download_failed error keeps modelsReady false even after a following idle status (engine-load failure)", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "hello", version: "1.0.0", models_ready: false, state: "idle", system_audio: false });
    });
    await act(async () => {
      sendServerEvent(socket, { type: "status", state: "downloading" });
    });
    await act(async () => {
      // Engines warm lazily on first start, reported via loading_models —
      // this can still fail even after a successful download, and the WS
      // protocol has no separate error code for it, so it's reported via
      // the same model_download_failed code.
      sendServerEvent(socket, { type: "status", state: "loading_models" });
    });
    await act(async () => {
      sendServerEvent(socket, {
        type: "error",
        code: "model_download_failed",
        message: "engine failed to load",
      });
    });
    await act(async () => {
      // This idle frame follows the error on the ordered WS connection; it
      // must NOT be misread as "models are now ready".
      sendServerEvent(socket, { type: "status", state: "idle" });
    });

    expect(screen.getByRole("tab", { name: "Setup" }).getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("alert").textContent).toContain("engine failed to load");
    expect(screen.getByRole("button", { name: /retry download/i })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^download models/i })).toBeNull();
  });

  it("does not auto-switch tabs on a devices listing alone, without models_ready", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "hello", version: "1.0.0", models_ready: false, state: "idle", system_audio: false });
    });
    await act(async () => {
      sendServerEvent(socket, {
        type: "devices",
        devices: [{ index: 0, name: "MacBook Pro Microphone" }],
      });
    });

    expect(screen.getByRole("tab", { name: "Setup" }).getAttribute("aria-selected")).toBe("true");
  });

  it("sends list_devices (from Onboarding's mount) and download_models on Main's own socket", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await waitFor(() =>
      expect(socket.sent).toContainEqual(JSON.stringify({ type: "list_devices" })),
    );

    socket.sent = [];
    await act(async () => {
      screen.getByRole("button", { name: /download models/i }).click();
    });
    expect(socket.sent).toEqual([JSON.stringify({ type: "download_models" })]);
  });

  it("manually switching to the Glossary tab shows the glossary panel", async () => {
    render(<Main />);

    await act(async () => {
      screen.getByRole("tab", { name: "Glossary" }).click();
    });

    await waitFor(() => expect(screen.getByText(/no glossary entries yet/i)).toBeTruthy());
    expect(screen.getByRole("tab", { name: "Glossary" }).getAttribute("aria-selected")).toBe("true");
  });

  it("surfaces a non-model-download error event as a banner", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "error", code: "ffmpeg_missing", message: "ffmpeg not found" });
    });

    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("ffmpeg not found"));
  });

  it("clears the general error banner once a later status reaches running (fix 8)", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "error", code: "ffmpeg_missing", message: "ffmpeg not found" });
    });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("ffmpeg not found"));

    await act(async () => {
      sendServerEvent(socket, { type: "status", state: "running" });
    });
    await waitFor(() => expect(screen.queryByText("ffmpeg not found")).toBeNull());
  });

  it("dismisses the general error banner via the × control (fix 8)", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    await act(async () => {
      sendServerEvent(socket, { type: "error", code: "ffmpeg_missing", message: "ffmpeg not found" });
    });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("ffmpeg not found"));

    await act(async () => {
      screen.getByRole("button", { name: /dismiss error/i }).click();
    });
    await waitFor(() => expect(screen.queryByText("ffmpeg not found")).toBeNull());
  });

  it("passes hello.system_audio down to the Setup tab (native system-audio path)", async () => {
    render(<Main />);
    await waitFor(() => expect(FakeSocket.instances.length).toBe(1));
    const socket = FakeSocket.instances[0];
    await waitFor(() => expect(socket.readyState).toBe(1));

    // Capability defaults to false until a hello lands → the unavailable note shows.
    await waitFor(() => expect(screen.getByText(/available on this Mac/i)).toBeTruthy());

    await act(async () => {
      sendServerEvent(socket, {
        type: "hello",
        version: "1.0.0",
        models_ready: false,
        state: "idle",
        system_audio: true,
      });
    });

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /open system audio settings/i })).toBeTruthy(),
    );
    expect(screen.queryByText(/available on this Mac/i)).toBeNull();
  });

  describe("theme resolution written to document.documentElement.dataset.theme", () => {
    it("an explicit light override wins even when the system prefers dark", async () => {
      hoisted.settingsOverride = { ...defaultSettingsOverride(), theme: "light" };
      stubMatchMedia(true); // system prefers dark
      render(<Main />);

      await waitFor(() => expect(document.documentElement.dataset.theme).toBe("light"));
    });

    it("an explicit dark override wins even when the system prefers light", async () => {
      hoisted.settingsOverride = { ...defaultSettingsOverride(), theme: "dark" };
      stubMatchMedia(false); // system prefers light
      render(<Main />);

      await waitFor(() => expect(document.documentElement.dataset.theme).toBe("dark"));
    });

    it("'auto' follows the system preference", async () => {
      hoisted.settingsOverride = { ...defaultSettingsOverride(), theme: "auto" };
      stubMatchMedia(true); // system prefers dark
      render(<Main />);

      await waitFor(() => expect(document.documentElement.dataset.theme).toBe("dark"));
    });
  });
});
