import { useCallback, useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { AudioDevice, DownloadProgressEvent } from "../lib/types";

const TOTAL_DOWNLOAD_LABEL = "~4.9 GB";
const BLACKHOLE_NAME_PATTERN = /blackhole/i;

/** Per-model download progress, keyed by model name (SPEC §5 `download_progress` fields, minus `type`). */
export type DownloadProgressInfo = Omit<DownloadProgressEvent, "type">;

/**
 * Onboarding tab (SPEC §6, ADR-10, WP10). Purely props-driven for the models
 * and audio-device steps — all WS traffic (`download_models`, `list_devices`)
 * is owned and sent by `Main`'s single `BackendSocket` (amended SPEC §6
 * ruling). The BlackHole installer is the one self-contained piece: it talks
 * directly to the Rust `install_blackhole`/`check_blackhole_installed`
 * commands and the `blackhole-install-output`/`blackhole-terminal-opened`
 * Tauri events, since that flow has nothing to do with the WS protocol.
 * `blackhole-terminal-opened(success)` means only that Terminal was opened
 * with the brew command — the install itself finishes in Terminal, so the
 * user must click Verify (which runs `check_blackhole_installed`) to confirm.
 */
export interface OnboardingProps {
  modelsReady: boolean;
  isDownloading: boolean;
  progress: Readonly<Record<string, DownloadProgressInfo>>;
  downloadErrorMessage: string | null;
  onDownloadModels: () => void;
  devices: AudioDevice[];
  onListDevices: () => void;
  /** macOS 14.4+ AND the bundled helper is resolvable (from `hello.system_audio`). */
  systemAudioOk: boolean;
}

function formatMb(bytes: number): string {
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

interface ModelDownloadStepProps {
  modelsReady: boolean;
  isDownloading: boolean;
  progress: Readonly<Record<string, DownloadProgressInfo>>;
  downloadErrorMessage: string | null;
  onDownloadModels: () => void;
}

function ModelDownloadStep({
  modelsReady,
  isDownloading,
  progress,
  downloadErrorMessage,
  onDownloadModels,
}: ModelDownloadStepProps) {
  const entries = useMemo(
    () => Object.values(progress).sort((a, b) => a.model.localeCompare(b.model)),
    [progress],
  );

  return (
    <section className="rounded-lg border border-neutral-200 p-4 dark:border-neutral-700">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">1. Download models</h2>
        {modelsReady && (
          <span className="text-xs font-medium text-emerald-600 dark:text-emerald-400">Ready</span>
        )}
      </div>

      {modelsReady ? (
        <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
          All models are downloaded and ready.
        </p>
      ) : (
        <>
          <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
            SottoVoce needs to download its speech and translation models once ({TOTAL_DOWNLOAD_LABEL},
            stored locally — no data leaves this Mac).
          </p>

          {downloadErrorMessage && (
            <p
              role="alert"
              className="mt-2 rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
            >
              {downloadErrorMessage}
            </p>
          )}

          {entries.length > 0 && (
            <ul className="mt-3 space-y-2">
              {entries.map((entry) => (
                <li key={entry.model}>
                  <div className="flex justify-between text-xs text-neutral-600 dark:text-neutral-400">
                    <span>{entry.model}</span>
                    <span>
                      {formatMb(entry.bytes_done)} / {formatMb(entry.bytes_total)} ({entry.pct.toFixed(0)}%)
                    </span>
                  </div>
                  <div className="mt-1 h-2 w-full overflow-hidden rounded bg-neutral-200 dark:bg-neutral-700">
                    <div
                      className="h-full bg-blue-600"
                      style={{ width: `${Math.min(100, Math.max(0, entry.pct))}%` }}
                    />
                  </div>
                </li>
              ))}
            </ul>
          )}

          <button
            type="button"
            onClick={onDownloadModels}
            disabled={isDownloading}
            className="mt-3 rounded bg-blue-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
          >
            {downloadErrorMessage
              ? "Retry download"
              : isDownloading
                ? "Downloading…"
                : `Download models (${TOTAL_DOWNLOAD_LABEL})`}
          </button>
        </>
      )}
    </section>
  );
}

/**
 * `installing`  → invoked `install_blackhole`, waiting for Terminal to open.
 * `awaiting_verify` → Terminal opened; the user finishes the brew install
 *   there, then clicks Verify.
 * `verifying`   → running `check_blackhole_installed`.
 * `success`     → verified installed (the ONLY path that reaches success).
 * `failed`      → Terminal could not be opened; show manual instructions.
 */
type BlackholeInstallState =
  | "idle"
  | "installing"
  | "awaiting_verify"
  | "verifying"
  | "success"
  | "failed";

/** Mirrors `permissions::microphone_status`'s Rust-side contract verbatim. */
type MicrophoneStatus = "authorized" | "denied" | "restricted" | "not_determined";

interface AudioStepProps {
  devices: AudioDevice[];
  onListDevices: () => void;
  systemAudioOk: boolean;
}

function AudioStep({ devices, onListDevices, systemAudioOk }: AudioStepProps) {
  const [installState, setInstallState] = useState<BlackholeInstallState>("idle");
  const [logLines, setLogLines] = useState<string[]>([]);
  const [verifyNote, setVerifyNote] = useState<string | null>(null);
  const [micStatus, setMicStatus] = useState<MicrophoneStatus | null>(null);

  const refreshMicStatus = useCallback(() => {
    invoke<string>("microphone_status")
      .then((status) => setMicStatus(status as MicrophoneStatus))
      .catch(() => {
        // Non-macOS dev builds or an IPC hiccup -- leave the mic status
        // section hidden rather than showing a misleading warning.
        setMicStatus(null);
      });
  }, []);

  useEffect(() => {
    onListDevices();
  }, [onListDevices]);

  useEffect(() => {
    refreshMicStatus();
  }, [refreshMicStatus]);

  async function handleOpenMicSettings(): Promise<void> {
    try {
      await invoke("open_mic_settings");
    } catch {
      // Best-effort -- the instructional text already tells the user the
      // manual path (System Settings → Privacy & Security → Microphone).
    }
  }

  async function handleOpenSystemAudioSettings(): Promise<void> {
    try {
      await invoke("open_system_audio_settings");
    } catch {
      // Best-effort -- the instructional text names the manual path (System
      // Settings → Privacy & Security → Screen & System Audio Recording).
    }
  }

  useEffect(() => {
    // Cancelled-flag cleanup (mirrors ws.ts's connect/close): AudioStep
    // remounts on every tab switch, so a `unlisten?.()`-only cleanup that runs
    // before listen() resolves would leak the listener. Dispose the handle the
    // moment it arrives if we were already cancelled.
    let cancelled = false;
    let unlistenOutput: (() => void) | undefined;
    let unlistenOpened: (() => void) | undefined;
    void listen<string>("blackhole-install-output", (event) => {
      setLogLines((prev) => [...prev, event.payload]);
    }).then((fn) => {
      if (cancelled) {
        fn();
        return;
      }
      unlistenOutput = fn;
    });
    // `success` here means ONLY that Terminal opened with the brew command —
    // NOT that the install finished. The user completes it in Terminal, then
    // clicks Verify (handleVerify) to confirm via check_blackhole_installed.
    void listen<{ success: boolean }>("blackhole-terminal-opened", (event) => {
      setInstallState(event.payload.success ? "awaiting_verify" : "failed");
    }).then((fn) => {
      if (cancelled) {
        fn();
        return;
      }
      unlistenOpened = fn;
    });
    return () => {
      cancelled = true;
      unlistenOutput?.();
      unlistenOpened?.();
    };
  }, []);

  const blackholeDetected = devices.some((device) => BLACKHOLE_NAME_PATTERN.test(device.name));

  async function handleInstall(): Promise<void> {
    setInstallState("installing");
    setLogLines([]);
    setVerifyNote(null);
    try {
      await invoke("install_blackhole");
    } catch (err) {
      setLogLines((prev) => [
        ...prev,
        `Failed to start installer: ${err instanceof Error ? err.message : String(err)}`,
      ]);
      setInstallState("failed");
    }
  }

  async function handleVerify(): Promise<void> {
    setInstallState("verifying");
    setVerifyNote(null);
    try {
      const installed = await invoke<boolean>("check_blackhole_installed");
      // Re-detect devices (and mic status) so the rest of the UI reflects the
      // freshly installed BlackHole; this verification is the only thing that
      // sets the success state.
      onListDevices();
      refreshMicStatus();
      if (installed) {
        setInstallState("success");
      } else {
        setInstallState("awaiting_verify");
        setVerifyNote(
          "BlackHole isn't installed yet — finish the steps in Terminal, then click Verify again.",
        );
      }
    } catch (err) {
      setInstallState("awaiting_verify");
      setVerifyNote(`Could not verify the install: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  return (
    <section className="rounded-lg border border-neutral-200 p-4 dark:border-neutral-700">
      <h2 className="text-sm font-semibold text-neutral-900 dark:text-neutral-100">2. Audio setup</h2>
      <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
        SottoVoce transcribes whatever audio device you select in Settings. For your own voice, use the
        built-in microphone — macOS will prompt for microphone access the first time you click Start.
      </p>

      {micStatus === "denied" && (
        <div
          role="alert"
          className="mt-3 rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
        >
          <p>
            Microphone access is denied. Open System Settings → Privacy &amp; Security → Microphone and
            enable SottoVoce.
          </p>
          <button
            type="button"
            onClick={() => void handleOpenMicSettings()}
            className="mt-2 rounded border border-red-300 bg-white px-3 py-1.5 text-sm font-medium text-red-800 dark:border-red-700 dark:bg-red-950 dark:text-red-200"
          >
            Open Microphone Settings
          </button>
        </div>
      )}

      <div className="mt-4 border-t border-neutral-200 pt-4 dark:border-neutral-700">
        <h3 className="text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Capturing system audio (Teams / Meet / Zoom)
        </h3>
        {systemAudioOk ? (
          <>
            <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
              On macOS 14.4 or later, open the <strong>Settings</strong> tab and set{" "}
              <strong>Audio input source</strong> to <strong>System audio</strong>. SottoVoce then
              captures whatever this Mac plays (Teams, Meet, Zoom, a browser tab) — no extra
              software or virtual audio driver needed.
            </p>
            <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
              The first time you click <strong>Start</strong>, macOS shows a one-time{" "}
              <strong>System Audio Recording</strong> prompt — allow it so SottoVoce can hear the
              meeting. If you don’t see the prompt, or denied it earlier, open the setting manually:
            </p>
            <button
              type="button"
              onClick={() => void handleOpenSystemAudioSettings()}
              className="mt-3 rounded border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-900 dark:border-neutral-600 dark:text-neutral-100"
            >
              Open System Audio Settings
            </button>
          </>
        ) : (
          <p className="mt-2 text-sm text-amber-600 dark:text-amber-400">
            Native system-audio capture isn’t available on this Mac (it needs macOS 14.4 or later).
            Use the BlackHole fallback below instead.
          </p>
        )}
      </div>

      <details className="mt-4 border-t border-neutral-200 pt-4 dark:border-neutral-700">
        <summary className="cursor-pointer text-sm font-medium text-neutral-900 dark:text-neutral-100">
          Fallback for macOS 14.0–14.3 (BlackHole)
        </summary>

        {blackholeDetected ? (
          <p className="mt-2 flex items-center gap-1.5 text-sm text-emerald-600 dark:text-emerald-400">
            <span aria-hidden="true">✓</span> BlackHole detected
          </p>
        ) : (
          <>
            <ol className="mt-2 list-decimal space-y-2 pl-5 text-sm text-neutral-600 dark:text-neutral-400">
              <li>
                Click <strong>Install BlackHole</strong> below (requires Homebrew; runs{" "}
                <code className="rounded bg-neutral-100 px-1 py-0.5 text-xs dark:bg-neutral-800">
                  brew install --cask blackhole-2ch
                </code>
                ).
              </li>
              <li>
                Open <strong>Audio MIDI Setup</strong> (Applications → Utilities). Click the{" "}
                <strong>+</strong> button and choose <strong>Create Multi-Output Device</strong>. Check both{" "}
                <strong>Built-in Output</strong> and <strong>BlackHole 2ch</strong>, enable{" "}
                <strong>Drift Correction</strong> on BlackHole 2ch, and keep <strong>Built-in Output</strong>{" "}
                at the top of the list so it drives the clock.
              </li>
              <li>
                Open <strong>System Settings → Sound → Output</strong> and select the new{" "}
                <strong>Multi-Output Device</strong>.
              </li>
              <li>
                Click <strong>Re-check devices</strong> below once BlackHole is installed and selected.
              </li>
            </ol>

            <div className="mt-3 flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleInstall()}
                disabled={installState === "installing" || installState === "verifying"}
                className="rounded bg-blue-600 px-3 py-1.5 text-sm font-medium text-white disabled:opacity-50"
              >
                {installState === "installing" ? "Opening Terminal…" : "Install BlackHole"}
              </button>
              {(installState === "awaiting_verify" ||
                installState === "verifying" ||
                installState === "failed") && (
                <button
                  type="button"
                  onClick={() => void handleVerify()}
                  disabled={installState === "verifying"}
                  className="rounded border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-900 disabled:opacity-50 dark:border-neutral-600 dark:text-neutral-100"
                >
                  {installState === "verifying" ? "Verifying…" : "Verify"}
                </button>
              )}
              {installState === "success" && (
                <span className="text-sm font-medium text-emerald-600 dark:text-emerald-400">Installed</span>
              )}
            </div>

            {installState === "awaiting_verify" && !verifyNote && (
              <p className="mt-2 text-sm text-neutral-600 dark:text-neutral-400">
                Finish the install in Terminal (it will ask for your password), then click Verify.
              </p>
            )}
            {verifyNote && <p className="mt-2 text-sm text-amber-600 dark:text-amber-400">{verifyNote}</p>}
            {installState === "failed" && (
              <div
                role="alert"
                className="mt-2 rounded border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200"
              >
                <p>Could not open Terminal to run the installer. Install BlackHole manually — open Terminal and run:</p>
                <code className="mt-1 block rounded bg-neutral-100 px-2 py-1 font-mono text-xs text-neutral-800 dark:bg-neutral-800 dark:text-neutral-100">
                  brew install --cask blackhole-2ch
                </code>
                <p className="mt-1">then click Verify.</p>
              </div>
            )}

            {logLines.length > 0 && (
              <pre className="mt-3 max-h-32 overflow-y-auto rounded bg-neutral-900 p-2 font-mono text-xs text-neutral-100">
                {logLines.join("\n")}
              </pre>
            )}
          </>
        )}

        <button
          type="button"
          onClick={() => {
            onListDevices();
            refreshMicStatus();
          }}
          className="mt-3 rounded border border-neutral-300 px-3 py-1.5 text-sm font-medium text-neutral-900 dark:border-neutral-600 dark:text-neutral-100"
        >
          Re-check devices
        </button>
      </details>
    </section>
  );
}

export function Onboarding({
  modelsReady,
  isDownloading,
  progress,
  downloadErrorMessage,
  onDownloadModels,
  devices,
  onListDevices,
  systemAudioOk,
}: OnboardingProps) {
  return (
    <div className="flex flex-col gap-4">
      <ModelDownloadStep
        modelsReady={modelsReady}
        isDownloading={isDownloading}
        progress={progress}
        downloadErrorMessage={downloadErrorMessage}
        onDownloadModels={onDownloadModels}
      />
      <AudioStep devices={devices} onListDevices={onListDevices} systemAudioOk={systemAudioOk} />
    </div>
  );
}
