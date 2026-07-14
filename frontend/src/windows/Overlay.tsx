import { useEffect, useRef, useState, type MouseEvent } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { SubtitleBar } from "../components/SubtitleBar";
import { DEFAULT_SETTINGS, getSettings, type Settings } from "../lib/settings";
import { mergeSubtitle, type MergedSubtitle } from "../lib/subtitles";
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

/**
 * Window drag/resize are driven by explicit handlers rather than
 * `data-tauri-drag-region`: the injected attribute handler only fires when
 * the mousedown *target itself* carries the attribute, so any child element
 * (subtitle text, status dot) swallows the drag. A bubbling mousedown on the
 * overlay root covers the whole surface instead. Undecorated macOS windows
 * also expose no native resize edges, so resizing gets an explicit corner
 * grip via `startResizeDragging`.
 */
function onOverlayMouseDown(event: MouseEvent<HTMLDivElement>): void {
  if (event.button !== 0) return;
  event.preventDefault();
  void getCurrentWindow().startDragging();
}

function onResizeGripMouseDown(event: MouseEvent<HTMLDivElement>): void {
  if (event.button !== 0) return;
  event.preventDefault();
  event.stopPropagation();
  void getCurrentWindow().startResizeDragging("SouthEast");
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
    <div className="flex h-3 items-center gap-1.5 rounded-full bg-black/40 px-2 text-[9px] leading-none text-white/70">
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
  const [subtitles, setSubtitles] = useState<MergedSubtitle[]>([]);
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
          // A fresh session begins on ANY transition into "running" — not just
          // from "stopped". The backend restarts `seq` at 0 each session, and a
          // `hello` after a daemon restart/reconnect overwrites the previous
          // state with "idle", so a stopped-only guard would let the new
          // session's seqs collide with the retained old ones: mergeSubtitle
          // drops the new raw lines (old refined at the same seq wins) and the
          // exported transcript interleaves two sessions. Clear the subtitle
          // list, the session error, and the transcript on every such entry.
          if (event.state === "running" && previous !== "running") {
            setSubtitles([]);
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
          // Capture every backend error regardless of state: session-START
          // failures (capture_failed, ffmpeg_missing, models-not-ready
          // internal, bad_command) arrive while still idle/loading, and
          // dropping them unless running made tray Start look like a no-op.
          // The error is cleared once a session reaches "running" (status case).
          console.warn("BackendSocket: server error event", event.code, event.message);
          setSessionError({ code: event.code, message: event.message });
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
    // Cancelled-flag cleanup (mirrors ws.ts's connect/close): if the effect is
    // torn down before listen() resolves, dispose the handle the moment it
    // arrives instead of leaking the listener (a `unlisten?.()`-only cleanup
    // misses the still-pending promise).
    let cancelled = false;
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

  // Tray "Start/Stop Subtitles" toggle.
  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    void listen("tray-toggle-run", () => {
      const socket = socketRef.current;
      if (!socket) return;
      if (isRunningRef.current) {
        socket.send({ type: "stop" });
        return;
      }
      const { sourceKind, deviceIndex } = settingsRef.current;
      if (sourceKind === "mic") {
        socket.send({ type: "start", source: { kind: "mic" } });
        return;
      }
      if (sourceKind === "system") {
        // Backend re-validates capability and returns `system_audio_unavailable`
        // if the Mac can't do it (surfaced via the status-strip error path).
        socket.send({ type: "start", source: { kind: "system" } });
        return;
      }
      // Device mode with no chosen device: sending `index: 0` would silently
      // capture an arbitrary device, so surface a visible error instead (the
      // backend would otherwise reject a bad index as bad_command).
      if (deviceIndex === null) {
        setSessionError({
          code: "bad_command",
          message: "No capture device selected — choose one in Settings.",
        });
        return;
      }
      socket.send({ type: "start", source: { kind: "device", index: deviceIndex } });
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

  return (
    <div
      onMouseDown={onOverlayMouseDown}
      className="relative flex h-full w-full flex-col items-center justify-end gap-2 bg-transparent p-3"
    >
      <SubtitleBar subtitles={subtitles} dual={dual} fontSize={fontSize} />
      <StatusStrip
        connState={connState}
        running={backendState === "running"}
        memoryLevel={memoryLevel}
        error={sessionError}
      />
      <div
        aria-label="Resize overlay"
        onMouseDown={onResizeGripMouseDown}
        className="absolute bottom-1 right-1 h-3.5 w-3.5 cursor-nwse-resize text-white/40 hover:text-white/80"
      >
        <svg viewBox="0 0 12 12" className="h-full w-full" aria-hidden="true">
          <path
            d="M10 4 4 10M10 8 8 10"
            stroke="currentColor"
            strokeWidth="1.5"
            strokeLinecap="round"
            fill="none"
          />
        </svg>
      </div>
    </div>
  );
}
