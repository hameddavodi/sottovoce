import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { Onboarding, type DownloadProgressInfo } from "../components/Onboarding";
import { Settings as SettingsPanel } from "../components/Settings";
import { GlossaryEditor } from "../components/GlossaryEditor";
import { ExportPanel } from "../components/ExportPanel";
import { DEFAULT_SETTINGS, getSettings, type Settings as SettingsSchema } from "../lib/settings";
import type { AudioDevice, BackendState, ConnState, ErrorCode, ServerEvent } from "../lib/types";
import { BackendSocket } from "../lib/ws";

function assertNever(value: never): never {
  throw new Error(`Main: unhandled ServerEvent type ${JSON.stringify(value)}`);
}

type TabId = "setup" | "settings" | "glossary" | "export";

const TABS: { id: TabId; label: string }[] = [
  { id: "setup", label: "Setup" },
  { id: "settings", label: "Settings" },
  { id: "glossary", label: "Glossary" },
  { id: "export", label: "Export" },
];

interface SessionError {
  code: ErrorCode;
  message: string;
}

/** States reachable only once the pipeline has models loaded (SPEC §4 pipeline.py state machine). */
function stateImpliesModelsLoaded(state: BackendState): boolean {
  return state === "idle" || state === "running" || state === "stopped";
}

function useSystemPrefersDark(): boolean {
  const [systemDark, setSystemDark] = useState<boolean>(() =>
    typeof window !== "undefined" && typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-color-scheme: dark)").matches
      : false,
  );

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mql = window.matchMedia("(prefers-color-scheme: dark)");
    const handler = (event: MediaQueryListEvent) => setSystemDark(event.matches);
    mql.addEventListener("change", handler);
    return () => mql.removeEventListener("change", handler);
  }, []);

  return systemDark;
}

/**
 * Main window (SPEC §6, WP10 — full replacement of WP4's shell). Owns its
 * own `BackendSocket` (amended SPEC §6 ruling: each window owns its own
 * socket, no cross-window WS relay) and consumes
 * status/download_progress/devices/error, sending
 * download_models/list_devices/reload_glossary itself. Tabs: Setup is
 * auto-selected until onboarding completes (models ready AND a successful
 * devices listing landed at least once); afterwards Settings becomes the
 * default, but the user may still freely navigate any tab.
 */
export default function Main() {
  const [connState, setConnState] = useState<ConnState>("connecting");
  const [backendState, setBackendState] = useState<BackendState>("idle");
  const [modelsReady, setModelsReady] = useState(false);
  const [systemAudioOk, setSystemAudioOk] = useState(false);
  const [devices, setDevices] = useState<AudioDevice[]>([]);
  const [devicesListed, setDevicesListed] = useState(false);
  const [progress, setProgress] = useState<Record<string, DownloadProgressInfo>>({});
  const [downloadErrorMessage, setDownloadErrorMessage] = useState<string | null>(null);
  const [generalError, setGeneralError] = useState<SessionError | null>(null);
  const [theme, setTheme] = useState<SettingsSchema["theme"]>(DEFAULT_SETTINGS.theme);
  const [activeTab, setActiveTab] = useState<TabId>("setup");

  const socketRef = useRef<BackendSocket | null>(null);
  const downloadStartedRef = useRef(false);
  const prevOnboardingCompleteRef = useRef(false);

  const systemPrefersDark = useSystemPrefersDark();
  const dark = theme === "dark" ? true : theme === "light" ? false : systemPrefersDark;

  // Single BackendSocket owner for this window (mirrors Overlay.tsx):
  // created on mount, closed on unmount, StrictMode-safe via BackendSocket's
  // own re-entrancy guard on connect()/close().
  useEffect(() => {
    const socket = new BackendSocket((event: ServerEvent) => {
      switch (event.type) {
        case "hello": {
          setBackendState(event.state);
          setModelsReady(event.models_ready);
          setSystemAudioOk(event.system_audio);
          if (event.state === "downloading" || event.state === "loading_models") {
            downloadStartedRef.current = true;
          }
          break;
        }
        case "status": {
          setBackendState(event.state);
          // A session that reaches "running" clears any stale general error —
          // otherwise generalError, set on an earlier failure, never goes away.
          if (event.state === "running") {
            setGeneralError(null);
          }
          if (event.state === "downloading" || event.state === "loading_models") {
            downloadStartedRef.current = true;
          } else if (downloadStartedRef.current && stateImpliesModelsLoaded(event.state)) {
            setModelsReady(true);
          }
          break;
        }
        case "download_progress": {
          setDownloadErrorMessage(null);
          setProgress((prev) => ({
            ...prev,
            [event.model]: {
              model: event.model,
              pct: event.pct,
              bytes_done: event.bytes_done,
              bytes_total: event.bytes_total,
            },
          }));
          break;
        }
        case "devices": {
          setDevices(event.devices);
          setDevicesListed(true);
          break;
        }
        case "subtitle":
        case "memory":
          // Owned by the overlay window (SPEC §6 amended); nothing to do here.
          break;
        case "error": {
          if (event.code === "model_download_failed") {
            setDownloadErrorMessage(event.message);
            // The error frame precedes the following status frame on the
            // ordered WS connection (e.g. downloading/loading_models ->
            // error -> idle after a failed download or a failed lazy
            // engine warm-up on first start — both report through this
            // same code, the protocol has no separate one). Without this
            // reset, that trailing idle/running/stopped would satisfy
            // stateImpliesModelsLoaded()'s "we saw a download/load phase,
            // now we're at a terminal state" check and wrongly flip
            // modelsReady to true, stranding onboarding on a dead end with
            // no visible retry path.
            downloadStartedRef.current = false;
          } else {
            setGeneralError({ code: event.code, message: event.message });
          }
          break;
        }
        case "pong":
          break;
        default:
          assertNever(event);
      }
    }, setConnState);

    socketRef.current = socket;
    void socket.connect();
    // Send the initial device listing directly off the local `socket`
    // (rather than relying on a child's mount effect to read
    // `socketRef.current`): React fires child effects before parent effects,
    // so Onboarding's own "list devices on mount" call can otherwise run
    // before this effect has assigned the ref, silently dropping the very
    // first request. Onboarding still calls `onListDevices` itself for
    // later mounts/re-checks; this just guarantees the first one lands.
    socket.send({ type: "list_devices" });

    return () => {
      socket.close();
      socketRef.current = null;
    };
  }, []);

  // Initial theme load, then stay in sync with changes made from within this
  // same Settings tab (updateSettings persists + emits settings-changed;
  // this is the one listener, not a second emit — SPEC §6).
  useEffect(() => {
    let cancelled = false;
    void getSettings().then((settings) => {
      if (!cancelled) setTheme(settings.theme);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    // Cancelled-flag cleanup (mirrors ws.ts's connect/close): dispose the
    // listener even if the effect unmounts before listen() resolves, instead
    // of leaking it when the promise settles after cleanup ran.
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    void listen<SettingsSchema>("settings-changed", (event) => {
      setTheme(event.payload.theme);
    }).then((fn) => {
      if (cancelled) {
        fn();
        return;
      }
      unlisten = fn;
    });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  // `styles.css` declares `@custom-variant dark (&:where([data-theme="dark"], ...))`
  // (Directive-approved WP10 exception), so every `dark:` utility in this
  // window's own DOM subtree — this file and the four tab components —
  // resolves off this attribute, not `prefers-color-scheme` directly. `dark`
  // above already resolves "auto" against the OS preference, so this is the
  // one place that resolution gets written down for CSS to key off.
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }, [dark]);

  const onboardingComplete = modelsReady && devicesListed;
  useEffect(() => {
    if (!prevOnboardingCompleteRef.current && onboardingComplete) {
      setActiveTab((current) => (current === "setup" ? "settings" : current));
    }
    prevOnboardingCompleteRef.current = onboardingComplete;
  }, [onboardingComplete]);

  const sendDownloadModels = useCallback(() => {
    setDownloadErrorMessage(null);
    socketRef.current?.send({ type: "download_models" });
  }, []);

  const sendListDevices = useCallback(() => {
    socketRef.current?.send({ type: "list_devices" });
  }, []);

  const sendReloadGlossary = useCallback(() => {
    socketRef.current?.send({ type: "reload_glossary" });
  }, []);

  return (
    <main className="flex h-full w-full flex-col bg-white text-neutral-900 dark:bg-neutral-900 dark:text-neutral-100">
      <header
        data-tauri-drag-region
        className="border-b border-neutral-200 px-4 py-3 dark:border-neutral-700"
      >
        <h1 className="text-sm font-semibold">SottoVoce</h1>
      </header>

      {connState !== "open" && (
        <div
          role="status"
          className="bg-amber-50 px-4 py-2 text-xs font-medium text-amber-800 dark:bg-amber-950 dark:text-amber-200"
        >
          {connState === "connecting"
            ? "Connecting to the SottoVoce backend…"
            : "Disconnected from the backend — retrying…"}
        </div>
      )}

      {generalError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-2 bg-red-50 px-4 py-2 text-xs font-medium text-red-800 dark:bg-red-950 dark:text-red-200"
        >
          <span>{generalError.message}</span>
          <button
            type="button"
            aria-label="Dismiss error"
            onClick={() => setGeneralError(null)}
            className="shrink-0 rounded px-1.5 leading-none text-red-800 hover:bg-red-100 dark:text-red-200 dark:hover:bg-red-900"
          >
            ×
          </button>
        </div>
      )}

      <nav
        role="tablist"
        aria-label="Main sections"
        className="flex gap-1 border-b border-neutral-200 px-4 dark:border-neutral-700"
      >
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`border-b-2 px-3 py-2 text-sm font-medium ${
              activeTab === tab.id
                ? "border-blue-600 text-blue-600 dark:border-blue-500 dark:text-blue-400"
                : "border-transparent text-neutral-500 hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <div className="flex-1 overflow-y-auto p-4">
        {activeTab === "setup" && (
          <Onboarding
            modelsReady={modelsReady}
            isDownloading={backendState === "downloading"}
            progress={progress}
            downloadErrorMessage={downloadErrorMessage}
            onDownloadModels={sendDownloadModels}
            devices={devices}
            onListDevices={sendListDevices}
            systemAudioOk={systemAudioOk}
          />
        )}
        {activeTab === "settings" && (
          <SettingsPanel
            devices={devices}
            onRefreshDevices={sendListDevices}
            systemAudioOk={systemAudioOk}
          />
        )}
        {activeTab === "glossary" && <GlossaryEditor onSaved={sendReloadGlossary} />}
        {activeTab === "export" && <ExportPanel />}
      </div>
    </main>
  );
}
