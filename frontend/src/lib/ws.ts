import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type { ClientCommand, ConnState, ServerEvent } from "./types";

/** Port + auth token the Rust side reports via `get_backend_info` / `backend-ready` (SPEC §6). */
export interface BackendInfo {
  port: number;
  token: string;
}

/**
 * Minimal socket surface `BackendSocket` depends on. Deliberately decoupled
 * from the DOM `WebSocket` type (rather than typed as `typeof WebSocket`) so
 * a fake test implementation only has to satisfy these five members instead
 * of the full browser WebSocket interface.
 */
export interface SocketLike {
  readyState: number;
  onopen: (() => void) | null;
  onclose: (() => void) | null;
  onerror: (() => void) | null;
  onmessage: ((data: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export type SocketConstructor = new (url: string) => SocketLike;

/** WHATWG WebSocket.OPEN — fixed at 1 by spec across every implementation. */
const WS_OPEN = 1;

/** Adapts the real browser `WebSocket` to `SocketLike`; the default ctor used outside tests. */
class BrowserSocket implements SocketLike {
  private readonly raw: WebSocket;
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((data: unknown) => void) | null = null;

  constructor(url: string) {
    this.raw = new WebSocket(url);
    this.raw.onopen = () => this.onopen?.();
    this.raw.onclose = () => this.onclose?.();
    this.raw.onerror = () => this.onerror?.();
    this.raw.onmessage = (event) => this.onmessage?.(event.data);
  }

  get readyState(): number {
    return this.raw.readyState;
  }

  send(data: string): void {
    this.raw.send(data);
  }

  close(): void {
    this.raw.close();
  }
}

// Concrete rather than generic: BackendSocket only ever fetches/listens for
// BackendInfo, so there is no need for callers to thread a type parameter
// through (and it keeps fake implementations in tests trivial to write).
type InvokeFn = (cmd: string, args?: Record<string, unknown>) => Promise<BackendInfo | null>;
type ListenFn = (
  event: string,
  handler: (event: { payload: BackendInfo }) => void,
) => Promise<() => void>;

export interface BackendSocketDeps {
  webSocketCtor?: SocketConstructor;
  invokeFn?: InvokeFn;
  listenFn?: ListenFn;
}

const BACKEND_INFO_RETRY_ATTEMPTS = 20;
const BACKEND_INFO_RETRY_DELAY_MS = 500;
const RECONNECT_BASE_DELAY_MS = 1000;
const RECONNECT_MAX_DELAY_MS = 8000;

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

const SERVER_EVENT_TYPES: ReadonlySet<string> = new Set([
  "hello",
  "status",
  "download_progress",
  "devices",
  "subtitle",
  "memory",
  "error",
  "pong",
]);

function isServerEvent(value: unknown): value is ServerEvent {
  if (!isRecord(value)) return false;
  const { type } = value;
  return typeof type === "string" && SERVER_EVENT_TYPES.has(type);
}

/**
 * Owns exactly one WebSocket connection to the Python sidecar (SPEC §6,
 * ADR-2). Handles the startup race (sidecar prints its READY line
 * asynchronously), sidecar restarts (new port/token each time), and
 * transient WS drops — all transparently to the caller.
 */
export class BackendSocket {
  private readonly onEvent: (event: ServerEvent) => void;
  private readonly onStatusChange: (state: ConnState) => void;
  private readonly webSocketCtor: SocketConstructor;
  private readonly invokeFn: InvokeFn;
  private readonly listenFn: ListenFn;

  private ws: SocketLike | null = null;
  private queue: string[] = [];
  private closed = false;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectAttempt = 0;
  private unlistenBackendReady: (() => void) | null = null;
  private pendingInfoResolve: ((info: BackendInfo | null) => void) | null = null;
  private connectCalled = false;

  constructor(
    onEvent: (event: ServerEvent) => void,
    onStatusChange: (state: ConnState) => void,
    deps: BackendSocketDeps = {},
  ) {
    this.onEvent = onEvent;
    this.onStatusChange = onStatusChange;
    this.webSocketCtor = deps.webSocketCtor ?? BrowserSocket;
    this.invokeFn = deps.invokeFn ?? invoke;
    this.listenFn = deps.listenFn ?? listen;
  }

  async connect(): Promise<void> {
    // Re-entrancy guard: a second call on the same instance is a no-op —
    // no second backend-ready listener, no second socket.
    if (this.closed || this.connectCalled) return;
    this.connectCalled = true;
    const unlisten = await this.listenFn("backend-ready", (event) => {
      this.handleBackendReady(event.payload);
    });
    if (this.closed) {
      // close() ran while we were awaiting listenFn (e.g. React StrictMode's
      // synthetic mount -> immediate unmount -> remount): dispose the
      // listener we just registered instead of leaking it forever, since
      // `this.unlistenBackendReady` was still null when close() ran.
      unlisten();
      return;
    }
    this.unlistenBackendReady = unlisten;
    await this.establishConnection();
  }

  send(cmd: ClientCommand): void {
    if (this.closed) return;
    const payload = JSON.stringify(cmd);
    if (this.ws && this.ws.readyState === WS_OPEN) {
      this.ws.send(payload);
    } else {
      this.queue.push(payload);
    }
  }

  close(): void {
    this.closed = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.unlistenBackendReady) {
      this.unlistenBackendReady();
      this.unlistenBackendReady = null;
    }
    this.pendingInfoResolve = null;
    this.teardownSocket();
    this.queue = [];
  }

  private handleBackendReady(info: BackendInfo): void {
    if (this.pendingInfoResolve) {
      const resolve = this.pendingInfoResolve;
      this.pendingInfoResolve = null;
      resolve(info);
      return;
    }
    if (this.closed) return;
    // Sidecar restarted (new port/token) while we were already connected or
    // mid-backoff: drop any pending wait and reconnect immediately.
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.teardownSocket();
    this.reconnectAttempt = 0;
    this.openSocket(info);
  }

  private async establishConnection(): Promise<void> {
    if (this.closed) return;
    this.onStatusChange("connecting");
    const info = await this.fetchBackendInfo();
    if (this.closed) return;
    if (!info) {
      this.scheduleReconnect();
      return;
    }
    this.openSocket(info);
  }

  private fetchBackendInfo(): Promise<BackendInfo | null> {
    return new Promise<BackendInfo | null>((resolve) => {
      let settled = false;
      const settle = (info: BackendInfo | null) => {
        if (settled) return;
        settled = true;
        this.pendingInfoResolve = null;
        resolve(info);
      };
      this.pendingInfoResolve = settle;

      void (async () => {
        for (let attempt = 0; attempt < BACKEND_INFO_RETRY_ATTEMPTS; attempt++) {
          if (settled || this.closed) return;
          const info = await this.invokeFn("get_backend_info").catch(() => null);
          if (settled || this.closed) return;
          if (info) {
            settle(info);
            return;
          }
          if (attempt < BACKEND_INFO_RETRY_ATTEMPTS - 1) {
            await delay(BACKEND_INFO_RETRY_DELAY_MS);
          }
        }
        settle(null);
      })();
    });
  }

  private openSocket(info: BackendInfo): void {
    if (this.closed) return;
    const url = `ws://127.0.0.1:${info.port}/?token=${encodeURIComponent(info.token)}`;
    const socket = new this.webSocketCtor(url);
    this.ws = socket;
    socket.onopen = () => {
      this.reconnectAttempt = 0;
      this.onStatusChange("open");
      this.flushQueue();
    };
    socket.onmessage = (data) => {
      this.handleFrame(data);
    };
    socket.onerror = () => {
      // WHATWG WebSocket always follows an error with a close event; the
      // close handler owns reconnect scheduling to avoid double-scheduling.
    };
    socket.onclose = () => {
      if (this.ws === socket) {
        this.ws = null;
      }
      if (this.closed) return;
      this.onStatusChange("closed");
      this.scheduleReconnect();
    };
  }

  private teardownSocket(): void {
    const socket = this.ws;
    if (!socket) return;
    socket.onopen = null;
    socket.onclose = null;
    socket.onerror = null;
    socket.onmessage = null;
    socket.close();
    this.ws = null;
  }

  private scheduleReconnect(): void {
    if (this.closed || this.reconnectTimer) return;
    const delayMs = Math.min(
      RECONNECT_BASE_DELAY_MS * 2 ** this.reconnectAttempt,
      RECONNECT_MAX_DELAY_MS,
    );
    this.reconnectAttempt += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.establishConnection();
    }, delayMs);
  }

  private flushQueue(): void {
    if (!this.ws) return;
    const pending = this.queue;
    this.queue = [];
    for (const payload of pending) {
      this.ws.send(payload);
    }
  }

  private handleFrame(raw: unknown): void {
    if (typeof raw !== "string") {
      console.warn("BackendSocket: ignoring non-text frame", raw);
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      console.warn("BackendSocket: dropping malformed JSON frame", raw);
      return;
    }
    if (!isServerEvent(parsed)) {
      console.warn("BackendSocket: dropping frame with unrecognized shape", parsed);
      return;
    }
    this.onEvent(parsed);
  }
}
