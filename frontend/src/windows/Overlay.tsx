import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { SubtitleBar } from "../components/SubtitleBar";
import { DEFAULT_SETTINGS, getSettings, type Settings } from "../lib/settings";
import { mergeSubtitle } from "../lib/subtitles";
import { createTranscriptRecorder, type TranscriptRecorder } from "../lib/transcript";
import type {
  BackendState,
  ConnState,
  ErrorCode,
  MemoryLevel,
  ServerEvent,
  Subtitle,
} from "../lib/types";
import { BackendSocket } from "../lib/ws";

function assertNever(value: never): never {
  throw new Error(`Overlay: unhandled ServerEvent type ${JSON.stringify(value)}`);
}

interface SessionError {
  code: ErrorCode;
  message: string;
}

interface StatusStripProps {
  connState: ConnState;
  running: boolean;
  memoryLevel: MemoryLevel;
  error: SessionError | null;
}

function StatusStrip({ connState, running, memoryLevel, error }: StatusStripProps) {
  const dotColor =
    connState === "open"
      ? "bg-emerald-400"
      : connState === "connecting"
        ? "bg-amber-400"
        : "bg-red-500";

  return (
    <div
      data-tauri-drag-region
      className="flex h-3 items-center gap-1.5 rounded-full bg-black/40 px-2 text-[9px] leading-none text-white/70"
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dotColor}`} aria-hidden="true" />
      <span>{running ? "Recording" : "Idle"}</span>
      {memoryLevel !== "ok" && (
        <span role="img" aria-label="memory pressure warning" title="Memory pressure: degraded mode">
          ⚠
        </span>
      )}
      {error && (
        <span className="flex items-center gap-1" title={error.message}>
          <span className="h-1.5 w-1.5 rounded-full bg-red-500" aria-hidden="true" />
          <span className="max-w-[10rem] truncate">{error.message}</span>
        </span>
      )}
    </div>
  );
}

/**
 * Overlay window (SPEC §6, amended): each window owns its own `BackendSocket`
 * — the sidecar's WS server is multi-client and broadcasts to every
 * connection, so there is no cross-window relay surface. This window's
 * socket is created on mount and closed on unmount; it renders the live
 * subtitle feed and reacts to tray/settings events emitted by the Rust
 * shell and the main window.
 */
export default function Overlay() {
  const [subtitles, setSubtitles] = useState<Subtitle[]>([]);
  const [connState, setConnState] = useState<ConnState>("connecting");
  const [backendState, setBackendState] = useState<BackendState>("idle");
  const [memoryLevel, setMemoryLevel] = useState<MemoryLevel>("ok");
  const [sessionError, setSessionError] = useState<SessionError | null>(null);
  const [dual, setDual] = useState<boolean>(DEFAULT_SETTINGS.dual);
  const [fontSize, setFontSize] = useState<number>(DEFAULT_SETTINGS.fontSize);

  const socketRef = useRef<BackendSocket | null>(null);
  const isRunningRef = useRef(false);
  const settingsRef = useRef<Settings>(DEFAULT_SETTINGS);
  const prevBackendStateRef = useRef<BackendState>("idle");
  const transcriptRef = useRef<TranscriptRecorder | null>(null);

  useEffect(() => {
    isRunningRef.current = backendState === "running";
  }, [backendState]);

  function getTranscript(): TranscriptRecorder {
    if (!transcriptRef.current) {
      transcriptRef.current = createTranscriptRecorder();
    }
    return transcriptRef.current;
  }

  // Single BackendSocket owner for this window: created on mount, closed on
  // unmount (each window — overlay and main — owns its own socket; the
  // sidecar's WS server is multi-client and broadcasts to every connection).
  useEffect(() => {
    const socket = new BackendSocket((event: ServerEvent) => {
      switch (event.type) {
        case "hello":
          prevBackendStateRef.current = event.state;
          setBackendState(event.state);
          break;
        case "status": {
          const previous = prevBackendStateRef.current;
          prevBackendStateRef.current = event.state;
          setBackendState(event.state);
          if (event.state === "running" && previous === "stopped") {
            setSessionError(null);
            void getTranscript().reset();
          }
          break;
        }
        case "subtitle": {
          const subtitle: Subtitle = {
            seq: event.seq,
            tier: event.tier,
            it: event.it,
            en: event.en,
            t_start: event.t_start,
            t_end: event.t_end,
            speaker_energy: event.speaker_energy,
          };
          setSubtitles((prev) => mergeSubtitle(prev, subtitle));
          if (subtitle.tier === "refined") {
            getTranscript().record(subtitle);
          }
          break;
        }
        case "memory":
          setMemoryLevel(event.level);
          break;
        case "download_progress":
        case "devices":
          // Owned by the main window (WP10 onboarding); nothing to do here.
          break;
        case "error":
          // Keep the console.warn for debugging via log level even though
          // the UI now also surfaces in-session errors directly.
          console.warn("BackendSocket: server error event", event.code, event.message);
          if (isRunningRef.current) {
            setSessionError({ code: event.code, message: event.message });
          }
          break;
        case "pong":
          break;
        default:
          assertNever(event);
      }
    }, setConnState);

    socketRef.current = socket;
    void socket.connect();

    return () => {
      socket.close();
      socketRef.current = null;
    };
  }, []);

  // Initial settings load + sync the overlay window's click-through state
  // with whatever was persisted from a previous run.
  useEffect(() => {
    let cancelled = false;
    void getSettings().then((settings) => {
      if (cancelled) return;
      settingsRef.current = settings;
      setDual(settings.dual);
      setFontSize(settings.fontSize);
      void invoke("set_click_through", { enabled: settings.clickThrough });
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Settings changed from the main window: refresh local dual/fontSize and
  // re-apply click-through only when it actually changed.
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    void listen<Settings>("settings-changed", (event) => {
      const next = event.payload;
      const prevClickThrough = settingsRef.current.clickThrough;
      settingsRef.current = next;
      setDual(next.dual);
      setFontSize(next.fontSize);
      if (next.clickThrough !== prevClickThrough) {
        void invoke("set_click_through", { enabled: next.clickThrough });
      }
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      unlisten?.();
    };
  }, []);

  // Tray "Start/Stop Subtitles" toggle.
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    void listen("tray-toggle-run", () => {
      const socket = socketRef.current;
      if (!socket) return;
      if (isRunningRef.current) {
        socket.send({ type: "stop" });
        return;
      }
      const settings = settingsRef.current;
      const source =
        settings.sourceKind === "device"
          ? ({ kind: "device", index: settings.deviceIndex ?? 0 } as const)
          : ({ kind: "mic" } as const);
      socket.send({ type: "start", source });
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      unlisten?.();
    };
  }, []);

  return (
    <div className="flex h-full w-full flex-col items-center justify-end gap-2 bg-transparent p-3">
      <SubtitleBar subtitles={subtitles} dual={dual} fontSize={fontSize} />
      <StatusStrip
        connState={connState}
        running={backendState === "running"}
        memoryLevel={memoryLevel}
        error={backendState === "running" ? sessionError : null}
      />
    </div>
  );
}
