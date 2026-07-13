import { beforeEach, describe, expect, it, vi } from "vitest";
import { BackendSocket, type BackendInfo, type SocketLike } from "../src/lib/ws";
import type { ServerEvent } from "../src/lib/types";

/** Captures every instance constructed, mirroring how a real WebSocket is created per connection attempt. */
class FakeSocket implements SocketLike {
  static instances: FakeSocket[] = [];

  readonly url: string;
  readyState = 0; // CONNECTING
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((data: unknown) => void) | null = null;
  sent: string[] = [];

  constructor(url: string) {
    this.url = url;
    FakeSocket.instances.push(this);
  }

  send(data: string): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = 3; // CLOSED
  }

  triggerOpen(): void {
    this.readyState = 1; // OPEN
    this.onopen?.();
  }

  triggerMessage(data: unknown): void {
    this.onmessage?.(data);
  }

  triggerClose(): void {
    this.readyState = 3; // CLOSED
    this.onclose?.();
  }
}

const VALID_INFO: BackendInfo = { port: 4000, token: "tok-1" };

function okInvoke(info: BackendInfo | null = VALID_INFO) {
  return vi.fn(async () => info);
}

function noopListen() {
  return vi.fn(async () => () => {});
}

beforeEach(() => {
  FakeSocket.instances = [];
});

describe("BackendSocket", () => {
  it("queues sends until open, then flushes them in FIFO order", async () => {
    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn: okInvoke(),
      listenFn: noopListen(),
    });

    await socket.connect();
    const fake = FakeSocket.instances[0];
    expect(fake).toBeDefined();

    socket.send({ type: "ping" });
    socket.send({ type: "list_devices" });
    expect(fake.sent).toEqual([]);

    fake.triggerOpen();
    expect(fake.sent).toEqual([
      JSON.stringify({ type: "ping" }),
      JSON.stringify({ type: "list_devices" }),
    ]);
  });

  it("sends immediately once already open", async () => {
    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn: okInvoke(),
      listenFn: noopListen(),
    });
    await socket.connect();
    FakeSocket.instances[0].triggerOpen();
    socket.send({ type: "stop" });
    expect(FakeSocket.instances[0].sent).toEqual([JSON.stringify({ type: "stop" })]);
  });

  it("reconnects after a drop with 1s/2s/4s/8s backoff, capped at 8s", async () => {
    vi.useFakeTimers();
    try {
      const socket = new BackendSocket(() => {}, () => {}, {
        webSocketCtor: FakeSocket,
        invokeFn: okInvoke(),
        listenFn: noopListen(),
      });

      await socket.connect();
      FakeSocket.instances[0].triggerOpen();

      const expectedDelays = [1000, 2000, 4000, 8000, 8000];
      for (let i = 0; i < expectedDelays.length; i++) {
        const before = FakeSocket.instances.length;
        FakeSocket.instances[before - 1].triggerClose();
        expect(FakeSocket.instances.length).toBe(before); // no reconnect before the delay elapses

        await vi.advanceTimersByTimeAsync(expectedDelays[i] - 1);
        expect(FakeSocket.instances.length).toBe(before);

        await vi.advanceTimersByTimeAsync(1);
        expect(FakeSocket.instances.length).toBe(before + 1);
      }
    } finally {
      vi.useRealTimers();
    }
  });

  it("resets the backoff counter after a successful reconnect", async () => {
    vi.useFakeTimers();
    try {
      const socket = new BackendSocket(() => {}, () => {}, {
        webSocketCtor: FakeSocket,
        invokeFn: okInvoke(),
        listenFn: noopListen(),
      });
      await socket.connect();
      FakeSocket.instances[0].triggerOpen();

      FakeSocket.instances[0].triggerClose();
      await vi.advanceTimersByTimeAsync(1000); // first backoff: 1s
      expect(FakeSocket.instances.length).toBe(2);
      FakeSocket.instances[1].triggerOpen(); // successful reconnect resets attempt counter

      FakeSocket.instances[1].triggerClose();
      await vi.advanceTimersByTimeAsync(999);
      expect(FakeSocket.instances.length).toBe(2);
      await vi.advanceTimersByTimeAsync(1); // back to 1s, not 2s
      expect(FakeSocket.instances.length).toBe(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it("short-circuits the get_backend_info retry wait via the backend-ready event", async () => {
    // A plain `let` reassigned only inside a nested closure trips a known
    // TS control-flow-narrowing quirk (the outer read narrows to `never`);
    // an object wrapper sidesteps it since property writes aren't narrowed
    // the same way.
    const captured: { handler: ((event: { payload: BackendInfo }) => void) | null } = {
      handler: null,
    };
    const invokeFn = vi.fn(async () => null);
    async function listenFn(
      _event: string,
      handler: (event: { payload: BackendInfo }) => void,
    ): Promise<() => void> {
      captured.handler = handler;
      return () => {};
    }

    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn,
      listenFn,
    });

    const connectPromise = socket.connect();
    // Let the pending listen()/first invoke() microtasks settle before the
    // backend announces readiness out of band.
    await Promise.resolve();
    await Promise.resolve();
    expect(FakeSocket.instances.length).toBe(0);

    captured.handler?.({ payload: { port: 5555, token: "fresh" } });
    await connectPromise;

    expect(FakeSocket.instances.length).toBe(1);
    expect(FakeSocket.instances[0].url).toContain("5555");
    expect(FakeSocket.instances[0].url).toContain("fresh");
  });

  it("reconnects immediately with new info when backend-ready fires after already being connected", async () => {
    const captured: { handler: ((event: { payload: BackendInfo }) => void) | null } = {
      handler: null,
    };
    async function listenFn(
      _event: string,
      handler: (event: { payload: BackendInfo }) => void,
    ): Promise<() => void> {
      captured.handler = handler;
      return () => {};
    }

    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn: okInvoke(),
      listenFn,
    });
    await socket.connect();
    FakeSocket.instances[0].triggerOpen();

    captured.handler?.({ payload: { port: 9999, token: "restarted" } });
    expect(FakeSocket.instances.length).toBe(2);
    expect(FakeSocket.instances[1].url).toContain("9999");
  });

  it("drops malformed or unrecognized JSON frames without crashing", async () => {
    const events: ServerEvent[] = [];
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const socket = new BackendSocket((event) => events.push(event), () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn: okInvoke(),
      listenFn: noopListen(),
    });
    await socket.connect();
    const fake = FakeSocket.instances[0];
    fake.triggerOpen();

    fake.triggerMessage("{not valid json");
    fake.triggerMessage(JSON.stringify({ totally: "unrecognized" }));
    fake.triggerMessage(JSON.stringify({ type: "pong" }));

    expect(events).toEqual([{ type: "pong" }]);
    expect(warnSpy).toHaveBeenCalled();
    warnSpy.mockRestore();
  });

  it("close() unlistens, stops reconnection, and closes the socket", async () => {
    vi.useFakeTimers();
    try {
      const unlisten = vi.fn();
      const socket = new BackendSocket(() => {}, () => {}, {
        webSocketCtor: FakeSocket,
        invokeFn: okInvoke(),
        listenFn: vi.fn(async () => unlisten),
      });
      await socket.connect();
      const fake = FakeSocket.instances[0];
      fake.triggerOpen();

      socket.close();
      expect(unlisten).toHaveBeenCalledTimes(1);
      expect(fake.readyState).toBe(3);

      fake.triggerClose(); // a stray late close event must not resurrect reconnection
      await vi.advanceTimersByTimeAsync(20000);
      expect(FakeSocket.instances.length).toBe(1);

      socket.send({ type: "ping" }); // sends after close() are dropped, not queued
      expect(fake.sent).toEqual([]);
    } finally {
      vi.useRealTimers();
    }
  });

  it("disposes the backend-ready listener if close() runs before listenFn() resolves (no leak)", async () => {
    const unlistenSpy = vi.fn();
    // Object wrapper (see the comment on the earlier `captured` variables
    // above) sidesteps the same closure-narrowing quirk.
    const captured: { resolveListen: ((value: () => void) => void) | null } = {
      resolveListen: null,
    };
    const listenFn = vi.fn(
      () =>
        new Promise<() => void>((resolve) => {
          captured.resolveListen = resolve;
        }),
    );

    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn: okInvoke(),
      listenFn,
    });

    const connectPromise = socket.connect();
    socket.close(); // runs while listenFn's promise is still pending, before any unlisten is stored
    captured.resolveListen?.(unlistenSpy);
    await connectPromise;

    expect(unlistenSpy).toHaveBeenCalledTimes(1);
    expect(FakeSocket.instances.length).toBe(0); // never got far enough to open a socket
  });

  it("connect() is a no-op if called again on the same instance (no second listener, no second socket)", async () => {
    const listenFn = noopListen();
    const invokeFn = okInvoke();
    const socket = new BackendSocket(() => {}, () => {}, {
      webSocketCtor: FakeSocket,
      invokeFn,
      listenFn,
    });

    await socket.connect();
    await socket.connect();
    await socket.connect();

    expect(listenFn).toHaveBeenCalledTimes(1);
    expect(FakeSocket.instances.length).toBe(1);
  });
});
