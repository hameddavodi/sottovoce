/**
 * WebSocket protocol types (SPEC.md §5 — single source of truth). Field
 * names and shapes mirror the Python `server/protocol.py` JSON wire format
 * verbatim, including snake_case field names.
 */

export type BackendState =
  | "idle"
  | "downloading"
  | "loading_models"
  | "running"
  | "stopped"
  | "error";

export type SubtitleTier = "raw" | "refined";

export type MemoryLevel = "ok" | "degraded_context" | "degraded_model";

export type ErrorCode =
  | "ffmpeg_missing"
  | "capture_failed"
  | "bad_command"
  | "model_download_failed"
  | "system_audio_unavailable"
  | "internal";

/** BackendSocket connection lifecycle state (frontend-only concept, not on the wire). */
export type ConnState = "connecting" | "open" | "closed";

export interface AudioDevice {
  index: number;
  name: string;
}

export interface Subtitle {
  seq: number;
  tier: SubtitleTier;
  it: string;
  en: string;
  t_start: number;
  t_end: number;
  speaker_energy: number;
}

export interface HelloEvent {
  type: "hello";
  version: string;
  models_ready: boolean;
  state: BackendState;
  system_audio: boolean;
}

export interface StatusEvent {
  type: "status";
  state: BackendState;
  detail?: string;
}

export interface DownloadProgressEvent {
  type: "download_progress";
  model: string;
  pct: number;
  bytes_done: number;
  bytes_total: number;
}

export interface DevicesEvent {
  type: "devices";
  devices: AudioDevice[];
}

export type SubtitleEvent = Subtitle & { type: "subtitle" };

export interface MemoryEvent {
  type: "memory";
  rss_mb: number;
  level: MemoryLevel;
}

export interface ErrorEvent {
  type: "error";
  code: ErrorCode;
  message: string;
}

export interface PongEvent {
  type: "pong";
}

/** Server → client (SPEC §5). */
export type ServerEvent =
  | HelloEvent
  | StatusEvent
  | DownloadProgressEvent
  | DevicesEvent
  | SubtitleEvent
  | MemoryEvent
  | ErrorEvent
  | PongEvent;

export type StartSource =
  | { kind: "mic" }
  | { kind: "device"; index: number }
  | { kind: "system" };

export interface StartCommand {
  type: "start";
  source: StartSource;
}

export interface StopCommand {
  type: "stop";
}

export interface ListDevicesCommand {
  type: "list_devices";
}

export interface DownloadModelsCommand {
  type: "download_models";
}

export interface ReloadGlossaryCommand {
  type: "reload_glossary";
}

export interface PingCommand {
  type: "ping";
}

/** Client → server (SPEC §5). */
export type ClientCommand =
  | StartCommand
  | StopCommand
  | ListDevicesCommand
  | DownloadModelsCommand
  | ReloadGlossaryCommand
  | PingCommand;
