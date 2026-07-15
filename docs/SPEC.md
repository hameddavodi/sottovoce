# SottoVoce — Technical Specification v1.0.0

Live Italian→English meeting subtitles. macOS 14+ (Apple Silicon), 100% on-device,
no cloud calls, no telemetry. Backend: Python 3.12 daemon (MLX). Frontend: Tauri 2
(Rust + React + Tailwind). This document is the binding contract for every work
package. Coders implement exactly these interfaces. Design changes escalate to the
Directive; never change this spec silently.

---

## 1. Pinned versions (final — do not bump without escalation)

### Backend (`backend/pyproject.toml` — already written, authoritative)

| Package | Version | Note |
|---|---|---|
| mlx | 0.32.0 | |
| mlx-lm | 0.31.3 | |
| mlx-whisper | 0.4.3 | installed `--no-deps` (declares `torch` but never imports it at runtime; torch is banned) |
| numpy | 2.4.6 | numba 0.66.0 caps numpy<2.5 |
| onnxruntime | 1.27.0 | CPU provider only |
| huggingface_hub | 1.23.0 | resume is automatic; integrity via ETag/xet |
| websockets | 16.1 | new `websockets.asyncio` API only — never the legacy `websockets.server` |
| psutil | 7.2.2 | |
| numba, scipy, tiktoken, more-itertools, tqdm | see pyproject | real runtime deps of mlx-whisper |
| pytest 9.1.1, pytest-asyncio 1.4.0, ruff 0.15.21, mypy 2.2.0, pyinstaller 6.21.0 | dev | |

### Frontend

Rust crates: `tauri = 2.11.5` (features: `["macos-private-api", "tray-icon", "image-png"]`),
`tauri-build = 2.6.3`, `tauri-plugin-shell = 2.3.5`, `tauri-plugin-dialog = 2.7.1`,
`tauri-plugin-fs = 2.5.1`, `tauri-plugin-store = 2.4.3`, `serde`, `serde_json`, `anyhow`.

npm: `@tauri-apps/api 2.11.1`, `@tauri-apps/cli 2.11.4`, `@tauri-apps/plugin-shell 2.3.5`,
`@tauri-apps/plugin-dialog 2.7.1`, `@tauri-apps/plugin-fs 2.5.1`, `@tauri-apps/plugin-store 2.4.3`,
`react 19.2.7`, `react-dom 19.2.7`, `vite 8.1.4`, `tailwindcss 4.3.2` (+ `@tailwindcss/vite`),
`vitest 4.1.10`, `typescript` latest 5.x, `eslint` latest 9.x flat config,
`@vitejs/plugin-react`, `@testing-library/react` + `jsdom` for vitest.

### Models (downloaded at first run; total ≈ 4.93 GB ≤ 5 GB cap)

| Purpose | HF repo | Size | License |
|---|---|---|---|
| ASR | `mlx-community/whisper-large-v3-turbo-8bit` | ~864 MB | MIT (upstream openai whisper-large-v3-turbo) |
| LLM primary | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | ~2.26 GB | Apache-2.0 |
| LLM fallback | `mlx-community/Llama-3.2-3B-Instruct-4bit` | ~1.81 GB | Llama 3.2 Community License |
| VAD | `silero_vad.onnx` from `https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx` | 2.3 MB | MIT |

### Library docs (read the ones relevant to your work package before coding)

Every API in this spec was pinned against the official docs for the exact
versions in §1: mlx-whisper 0.4.3, mlx-lm 0.31.3, silero-vad (ONNX v5/v6),
websockets 16.1, huggingface_hub 1.23.0, Tauri 2.x, PyInstaller 6.21,
ffmpeg 8 (avfoundation).

---

## 2. Architecture decision records (binding)

- **ADR-1 VAD framing**: Silero v5/v6 accepts exactly 512-sample chunks at 16 kHz
  (32 ms) plus a 64-sample rolling context prepended (input = 576 samples). The
  product spec's "30 ms frames" is physically impossible with this model; 32 ms is
  the pinned frame size. `sr` input is an int64 scalar; state shape `[2, 1, 128]`.
- **ADR-2 WS auth**: The WebView `WebSocket` API cannot set headers → token goes in
  the URL (`ws://127.0.0.1:{port}/?token={token}`), validated pre-handshake in
  `process_request` (HTTP 401 on mismatch). Server binds `127.0.0.1` only.
- **ADR-3 Whisper quantization**: 8-bit variant (864 MB) instead of fp16 (1.61 GB)
  to hold the ≤ 5 GB model footprint including the fallback LLM.
- **ADR-4 torch ban**: `mlx-whisper` installed `--no-deps` + explicit real deps.
  `torch` must never be importable in the shipped venv/binary; PyInstaller spec
  adds `excludes=["torch"]`. Never `pip install silero-vad` (hard torch dep) —
  drive the `.onnx` with onnxruntime directly.
- **ADR-5 Overlay stacking**: pure Tauri (`alwaysOnTop`, `visibleOnAllWorkspaces`,
  activation policy Accessory). No `tauri-nspanel` git dependency in v1.0. Known
  limitation (documented in README troubleshooting): the overlay may not float
  above other apps' *fullscreen Spaces*.
- **ADR-6 Sidecar packaging**: PyInstaller **onedir** (onefile re-extracts on every
  launch). The onedir folder ships in `bundle.resources`; `externalBin` points to a
  thin shell launcher `binaries/sottovoce-daemon-aarch64-apple-darwin` that `exec`s
  the real binary (Resources path in the bundle, `backend/dist` fallback in dev).
  The sidecar is named `sottovoce-daemon` — distinct from `mainBinaryName`
  `sottovoce` — because both land in `Contents/MacOS/` at bundle time.
- **ADR-7 Inference threading**: exactly ONE inference thread owns all MLX calls
  (ASR + LLM). Jobs arrive via `queue.PriorityQueue`; RAW jobs outrank REFINE jobs;
  if > 3 REFINE jobs are queued, drop the oldest (its raw subtitle is already
  shown). Newer RAW job for the same `seq` supersedes a queued unprocessed one.
  Amendment (E2E finding): under continuous speech RAW hops saturate the worker
  and REFINE starves — (a) aging: a REFINE queued longer than
  REFINE_MAX_WAIT_SECONDS (3.0 s) outranks RAW; (a′) cooperative preemption:
  since an aged-in REFINE would then block the sole worker for its full 2–4 s
  generation, the worker drives it token-by-token (`LLMEngine.refine_steps`) and
  services any pending RAW inline every few tokens before resuming, so a queued
  RAW waits only ~prefill + a few tokens; a CONTROL (fallback switch) or SHUTDOWN
  arriving mid-refine abandons it cleanly (nothing emitted for that seq — its raw
  subtitle is already shown); (b) session end broadcasts
  `status: stopped` IMMEDIATELY when capture ends, then drains the remaining
  FINAL/REFINE backlog (bounded by STOP_DRAIN_TIMEOUT_SECONDS = 30 s), so
  refined subtitles for the ended session still land — trailing in after
  `stopped`, keyed by seq (v1.1.1 amendment: the pre-1.1.1 drain-first order
  held state at "running" for up to ~17 s of queued refines, during which
  every start/stop command was silently rejected; the drain aborts early if a
  new session takes over).
- **ADR-8 State ownership**: UI settings (font size, dual mode, theme, click-through)
  live in the frontend via tauri-plugin-store (`settings.json`). The glossary lives
  at `~/Library/Application Support/SottoVoce/glossary.json`, written by the
  frontend (Rust command), read by the backend; the frontend sends
  `{"type":"reload_glossary"}` over WS after every save.
- **ADR-9 ffmpeg**: not bundled (GPL/LGPL + size). Resolved at runtime:
  `$SOTTOVOCE_FFMPEG` → `/opt/homebrew/bin/ffmpeg` → `shutil.which("ffmpeg")` →
  error event `code="ffmpeg_missing"`. `make setup` installs it via brew.
- **ADR-10 BlackHole**: GPLv3 → never bundle. The wizard automates
  `brew install --cask blackhole-2ch` (streamed via Rust command) and renders
  Multi-Output Device instructions.
- **ADR-11 Test fixture**: `fixtures/italian_30s.wav` is synthesized offline by
  `scripts/make_fixture.sh` using macOS `say` with an Italian voice (Alice/Luca),
  converted to 16 kHz mono WAV via `afconvert`. Gitignored, regenerated by `make fixture`.
- **ADR-12 No pydantic**: stdlib `dataclasses` + hand-written validation. Keeps the
  PyInstaller bundle lean and the dependency surface auditable.
- **ADR-13 Memory guard**: soft ≥ 8000 MB RSS → shrink LLM context 15 → 4 segments;
  hard ≥ 9000 MB → swap LLM to the 3B fallback (context stays 4). Hysteresis: never
  auto-upgrade back within a session. Check every 5 s. Emit `memory` events. Never crash.
- **ADR-15 ASR weights alias**: pinned mlx-whisper 0.4.3 loads only
  `weights.safetensors`/`weights.npz`, while the current
  whisper-large-v3-turbo-8bit HF repo ships `model.safetensors` (no newer
  mlx-whisper release exists). ModelManager creates an idempotent relative
  symlink `weights.safetensors → model.safetensors` after HF downloads and at
  init-time repair. Verified empirically against the real model.
- **ADR-14 Determinism**: all LLM sampling `temp=0` (`make_sampler(temp=0.0)`);
  whisper `temperature=0.0`, `condition_on_previous_text=False` (hallucination guard),
  `initial_prompt` = tail of previous final transcript (≤ 200 chars).
- **ADR-16 Split raw tier** (Directive-ruled, measured M4 floor): with the pinned
  models a RAW job's own sequential cost is ~1.55 s — whisper-large-v3-turbo-8bit's
  encoder is ~1.1 s **fixed** per call (30 s-padded mel window, independent of audio
  length; 4-bit re-quantization benchmarked at 1.05 s — no help) plus ≥ ~0.5 s
  Qwen3-4B fast-translate — so an all-inclusive 1.5 s English budget is physically
  unreachable (model swap rejected). Resolution: each RAW job broadcasts **twice** —
  the Italian transcript immediately after ASR completes (`en` = the previous
  partial's translation for that seq if any, else `""`), then the same `seq` again
  with fresh `en` after `translate_fast`. Raw repeats per seq are already
  protocol-legal (§5, UI replaces by seq). A newer queued RAW for the seq skips the
  older job's translate half (its it-only event is out; the newer job emits better
  text) — but only once the seq has any English: the first translate per seq always
  completes (measured: the 0.5 s hop cadence outpaces ~1.2 s partial processing, so
  an unconditional skip would defer the seq's first English to segment end, past
  the EN budget).

  **Measured budgets (12 real-model runs, M4 16 GB) — a deviation from the
  original product spec, recorded honestly rather than silently:** the 1.5 s
  raw gate is NOT met reliably. Per-run maxima ranged 1.09–1.82 s: a single ASR
  call (~1.1 s) plus any queue wait behind an in-flight refine leaves under
  0.4 s of headroom, so ~40 % of runs breach 1.5 s on the last segment. Raising
  HOP_SECONDS 0.5 → 0.75 was tried and reverted (no improvement; costs UI
  cadence). The E2E gate therefore asserts the measured envelope: first raw
  event per seq < 2.2 s (observed max 1.82 s); first raw with non-empty `en`
  per seq < 2.8 s (observed max 1.97 s). Typical (median) first raw ≈ 1.3 s,
  English ≈ 1.8 s.

  **Path to the original 1.5 s/1 s target (future work, NOT in v1.0):** run the
  RAW tier on a small ASR model (whisper-small-8bit, ~250 MB, expected ~0.3 s)
  and keep large-v3-turbo for the FINAL/refined tier — footprint stays under the
  5 GB cap if the refined model drops to 4-bit (463 MB). Blocked in v1.0 because
  mlx-whisper 0.4.3's `ModelHolder` caches exactly ONE model keyed by repo id, so
  alternating repos per call reloads weights every time; shipping this needs the
  lower-level decode API (bypassing `ModelHolder`) and its own validation cycle.

- **ADR-17 Native system audio (Core Audio process taps)** (web-verified 2026-07-14):
  a new capture source `"system"` records everything the Mac plays with no virtual
  driver, via a standalone unbundled Swift helper `sottovoce-audiotap` (arm64 CLI,
  ad-hoc signed, shipped *inside* the PyInstaller onedir next to the daemon). The
  helper builds a global mono mixdown `CATapDescription` → private aggregate device
  (a real default-output device as the main sub-device for clocking — a tap-only
  aggregate yields zero samples — plus the tap in its sub-tap list with drift
  compensation and auto-start) → raw IOProc on a non-nil dispatch queue → a single
  persistent streaming `AVAudioConverter` to 16 kHz mono Float32, writing the exact
  continuous f32le stream ffmpeg does. It is therefore a byte-for-byte drop-in for
  `AudioCapture`: `SystemAudioCapture` only supplies the argv (both share the same
  subprocess/reader/stderr-ring machinery). Teardown order is fixed —
  `AudioDeviceStop → DestroyIOProcID → DestroyAggregateDevice → DestroyProcessTap`;
  a default-output-device change triggers a full tap+aggregate rebuild (partial
  rebuilds are unreliable). **Gate: macOS 14.4+.** The tap API family is 14.2+, but
  the dedicated "System Audio Recording Only" TCC category and correct prompt
  attribution are 14.4-only, so 14.4 is the deployable floor. TCC facts: the usage
  key is `NSAudioCaptureUsageDescription` (its own category, separate from the
  microphone), which must live in `SottoVoce.app`'s Info.plist; there is **no public
  API to pre-request or even check** this grant, so the prompt fires on first
  tap-recording start and attributes to the app-bundle ancestor — the same
  grandchild-inheritance chain the mic grant already uses for ffmpeg (no
  `permissions.rs` change). Denial is silent (a denied tap may deliver zeros rather
  than error), so the helper runs a 10 s all-zero silence watchdog (one stderr
  warning, never exits on silence) and exits non-zero only where an OSStatus
  surfaces. The daemon owns capability detection — `system_audio_supported()` = macOS
  ≥ 14.4 AND the helper resolvable — and reports it in `hello.system_audio`; the UI
  picker is disabled otherwise (the daemon re-validates on every `start`). BlackHole
  (ADR-10) is demoted to the documented fallback for macOS 14.0–14.3 only. Ad-hoc
  signing loses the TCC grant on every rebuild (dev-only annoyance, invisible to end
  users of a given build) — identical to the mic grant today.

---

## 3. Repository layout (authoritative file tree)

```
voicetotext/
├── LICENSE                          # MIT (exists)
├── README.md                        # WP12
├── CHANGELOG.md                     # WP12
├── NOTARIZATION.md                  # WP11
├── Makefile                         # WP11
├── .gitignore                       # exists
├── .github/workflows/ci.yml        # WP11
├── docs/SPEC.md                     # this file
├── fixtures/                        # italian_30s.wav generated here (gitignored)
├── scripts/
│   ├── fetch_assets.py              # WP2 — downloads silero_vad.onnx (with size/sha check)
│   ├── make_fixture.sh              # WP11 — say → afconvert → fixtures/italian_30s.wav
│   └── e2e_smoke.py                 # WP11 — full-pipeline headless smoke test
├── backend/
│   ├── pyproject.toml               # exists (authoritative pins)
│   ├── sottovoce.spec               # WP11 — PyInstaller onedir spec
│   ├── src/sottovoce/
│   │   ├── __init__.py              # WP9 — __version__ = "1.0.0"
│   │   ├── __main__.py              # WP9
│   │   ├── cli.py                   # WP9
│   │   ├── config.py                # WP3
│   │   ├── logging_setup.py         # WP3
│   │   ├── events.py                # WP3
│   │   ├── glossary.py              # WP3
│   │   ├── memory_guard.py          # WP3
│   │   ├── pipeline.py              # WP9
│   │   ├── audio/__init__.py        # WP1
│   │   ├── audio/devices.py         # WP1
│   │   ├── audio/capture.py         # WP1
│   │   ├── vad/__init__.py          # WP2
│   │   ├── vad/silero.py            # WP2
│   │   ├── vad/segmenter.py         # WP2
│   │   ├── asr/__init__.py          # WP5
│   │   ├── asr/engine.py            # WP5
│   │   ├── asr/dedup.py             # WP5
│   │   ├── llm/__init__.py          # WP6
│   │   ├── llm/prompts.py           # WP6
│   │   ├── llm/contract.py          # WP6
│   │   ├── llm/engine.py            # WP6
│   │   ├── modelmgr/__init__.py     # WP3
│   │   ├── modelmgr/registry.py     # WP3
│   │   ├── modelmgr/manager.py      # WP3
│   │   ├── server/__init__.py       # WP7
│   │   ├── server/protocol.py       # WP7
│   │   └── server/ws.py             # WP7
│   └── tests/                       # one test file per module, owner = module owner
└── frontend/
    ├── package.json                 # WP4
    ├── index.html                   # WP4
    ├── vite.config.ts               # WP4
    ├── tsconfig.json                # WP4
    ├── eslint.config.js             # WP4
    ├── src/
    │   ├── main.tsx                 # WP4
    │   ├── App.tsx                  # WP4 — routes by window label, stable after wave 1
    │   ├── styles.css               # WP4 (Tailwind entry)
    │   ├── windows/Overlay.tsx      # WP4 minimal shell → WP8 full replacement
    │   ├── windows/Main.tsx         # WP4 minimal shell → WP10 full replacement
    │   ├── lib/types.ts             # WP8 — WS protocol types (mirror §5 exactly)
    │   ├── lib/ws.ts                # WP8 — client, reconnect, typed dispatch
    │   ├── lib/settings.ts          # WP8 — plugin-store wrapper (schema §7)
    │   ├── lib/srt.ts               # WP10 — transcript → .srt/.txt
    │   └── components/
    │       ├── SubtitleBar.tsx      # WP8
    │       ├── Onboarding.tsx       # WP10
    │       ├── Settings.tsx         # WP10
    │       ├── GlossaryEditor.tsx   # WP10
    │       └── ExportPanel.tsx      # WP10
    ├── tests/                       # vitest, owner = component owner
    └── src-tauri/
        ├── Cargo.toml               # WP4
        ├── tauri.conf.json          # WP4
        ├── Info.plist               # WP4 — NSMicrophoneUsageDescription
        ├── capabilities/default.json# WP4
        ├── binaries/sottovoce-aarch64-apple-darwin   # WP4 — shell launcher (committed)
        ├── icons/                   # WP4 — generated via `tauri icon` from a simple source PNG
        └── src/
            ├── main.rs              # WP4
            ├── lib.rs               # WP4 — setup, plugins, run loop, exit kill
            ├── state.rs             # WP4
            ├── sidecar.rs           # WP4
            ├── tray.rs              # WP4
            └── commands.rs          # WP4
```

File ownership is exclusive per wave. WP8 and WP10 fully replace the two window
shells WP4 creates — nobody else touches another package's files.

---

## 4. Backend contracts (exact signatures — implement precisely)

Shared constants — `config.py` (WP3):

```python
SAMPLE_RATE = 16000
FRAME_SAMPLES = 512            # 32 ms @ 16 kHz (ADR-1)
CONTEXT_SAMPLES = 64           # silero rolling context
HOP_SECONDS = 0.5              # partial-transcription cadence during speech
MAX_SEGMENT_SECONDS = 12.0     # force-cut long monologues
MIN_SPEECH_MS = 250
MIN_SILENCE_MS = 550           # conversational Italian end-of-utterance
SPEECH_PAD_MS = 100
VAD_THRESHOLD = 0.5            # exit threshold = VAD_THRESHOLD - 0.15
RAW_WINDOW_SECONDS = 6.0       # partials transcribe only the last N seconds
CONTEXT_SEGMENTS = 15          # LLM rolling context pairs
CONTEXT_SEGMENTS_DEGRADED = 4
RSS_SOFT_MB = 8000
RSS_HARD_MB = 9000
MEMORY_CHECK_SECONDS = 5.0
REFINE_QUEUE_MAX = 3
ASR_REPO = "mlx-community/whisper-large-v3-turbo-8bit"
LLM_REPO = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
LLM_FALLBACK_REPO = "mlx-community/Llama-3.2-3B-Instruct-4bit"

def app_support_dir() -> Path: ...   # ~/Library/Application Support/SottoVoce (created on demand)
def models_dir() -> Path: ...        # app_support_dir()/models
def glossary_path() -> Path: ...     # app_support_dir()/glossary.json
def logs_dir() -> Path: ...          # app_support_dir()/logs

@dataclass(frozen=True)
class Settings:                      # constructed by cli.py from argv
    models_dir: Path
    log_level: str = "INFO"
    port: int = 0                    # 0 = ephemeral
```

`logging_setup.py` (WP3): `def setup_logging(level: str, log_dir: Path) -> None` —
stderr + rotating file handler (1 MB × 3) in `logs_dir()`. stdout is RESERVED for
the READY line; nothing else may print to stdout.

`events.py` (WP3) — dataclasses shared by pipeline/server (serialization lives in
`server/protocol.py`):

```python
@dataclass(frozen=True)
class AudioDevice: index: int; name: str
@dataclass(frozen=True)
class SpeechSegment:                 # emitted by segmenter
    seq: int; audio: "np.ndarray"; t_start: float; t_end: float
    energy: float                    # mean RMS, clamped 0..1
    final: bool                      # False = growing partial, True = utterance done
@dataclass(frozen=True)
class Subtitle:
    seq: int; tier: Literal["raw", "refined"]; it: str; en: str
    t_start: float; t_end: float; speaker_energy: float
@dataclass(frozen=True)
class MemoryStatus: rss_mb: int; level: Literal["ok", "degraded_context", "degraded_model"]
```

`audio/devices.py` (WP1):

```python
def find_ffmpeg() -> str | None                       # ADR-9 resolution order
def find_audiotap() -> str | None                     # ADR-17: $SOTTOVOCE_AUDIOTAP ->
                                                      # Path(sys.executable).parent/"sottovoce-audiotap"
                                                      # -> shutil.which (mirrors find_ffmpeg)
def system_audio_supported() -> bool                  # ADR-17: macOS >= 14.4 AND find_audiotap()
                                                      # resolvable; version/helper injectable for tests
def list_audio_devices(ffmpeg: str) -> list[AudioDevice]
def parse_device_listing(stderr_text: str) -> list[AudioDevice]   # pure, unit-tested
```

`ffmpeg -f avfoundation -list_devices true -i ""` exits non-zero by design; parse
stderr between `AVFoundation audio devices:` and EOF; lines look like
`[AVFoundation indev @ 0x...] [0] MacBook Pro Microphone`.

`audio/capture.py` (WP1):

```python
class AudioCapture:
    def __init__(self, ffmpeg: str, device_index: int) -> None
    def start(self) -> None      # spawn: ffmpeg -hide_banner -loglevel error -f avfoundation
                                 #   -i ":{index}" -ar 16000 -ac 1 -f f32le -fflags flush_packets -
                                 # reader thread fills an internal queue with float32 frames
                                 # of exactly FRAME_SAMPLES samples
    def frames(self) -> Iterator[np.ndarray]   # blocking generator; ends on stop()
    def stop(self) -> None       # terminate process (SIGTERM→kill after 2 s), join thread
    @property
    def running(self) -> bool
```

Errors (ffmpeg dies, stdout EOF) surface by ending the iterator and setting an
`error: str | None` attribute — the pipeline converts that into an `error` event.
No exceptions may escape the reader thread.

```python
class SystemAudioCapture:                             # ADR-17 native system audio
    def __init__(self, helper: str) -> None           # spawn the sottovoce-audiotap helper with
                                                      # stdin=PIPE held open (closed in stop()
                                                      # before SIGTERM so the helper exits on EOF)
    # start()/frames()/stop()/running/error: identical surface to AudioCapture (drop-in
    # replacement); both derive from a shared private _ProcessCapture base parametrized by argv.
```

System-audio helper CLI (`sottovoce-audiotap`, ADR-17 — WP-B builds it; contract exact):

- Invocation: `sottovoce-audiotap` (stream mode, no args) | `sottovoce-audiotap --probe`.
- stdout: continuous raw PCM, **f32le, 16 000 Hz, mono**, no header/framing; write+flush per
  converted chunk (≤ 100 ms cadence). Nothing else ever goes to stdout.
- stderr: human-readable one-line diagnostics, prefix `audiotap: `. Parent must drain
  (capture.py already does).
- stdin: helper reads stdin on a background thread; **EOF → clean teardown → exit 0**
  (parent-death safety). Daemon spawns it with `stdin=PIPE` held open, never written.
- Signals: SIGTERM/SIGINT → clean teardown (ADR-17 order) → exit 0.
- Exit codes: `0` clean stop · `2` OS < 14.4 · `3` tap/aggregate create-or-start failed
  (includes permission denial where it surfaces as an OSStatus error) · `4` converter/format
  setup failed. Any nonzero at runtime → daemon broadcasts `capture_failed` with stderr tail
  (same as the ffmpeg path).
- Silence watchdog: ≥ 10 s of all-zero output → ONE stderr warning
  (`audiotap: no system audio flowing — check System Audio Recording permission`); never exits
  on silence (real silence is legitimate).
- `--probe`: create tap + aggregate, start IO, wait for first IO callback (≤ 5 s), teardown,
  exit 0; failure → exit 3 with stderr reason.

`vad/silero.py` (WP2):

```python
class SileroVAD:
    def __init__(self, onnx_path: Path) -> None   # onnxruntime session, 1 intra/inter thread,
                                                  # CPUExecutionProvider; state zeros; context zeros
    def __call__(self, frame: np.ndarray) -> float  # frame: float32[512]; concat 64-sample context;
                                                    # feed [1,576] + state + sr(int64)=16000;
                                                    # update state & context; return prob
    def reset(self) -> None
def default_onnx_path() -> Path                   # package data path (vad/silero_vad.onnx)
```

`vad/segmenter.py` (WP2) — pure logic, VAD injected as `Callable[[np.ndarray], float]`:

```python
class SpeechSegmenter:
    def __init__(self, vad: Callable[[np.ndarray], float], *, threshold: float = VAD_THRESHOLD,
                 min_speech_ms: int = MIN_SPEECH_MS, min_silence_ms: int = MIN_SILENCE_MS,
                 speech_pad_ms: int = SPEECH_PAD_MS, max_segment_s: float = MAX_SEGMENT_SECONDS,
                 hop_s: float = HOP_SECONDS) -> None
    def push(self, frame: np.ndarray, t: float) -> list[SpeechSegment]
    def flush(self) -> list[SpeechSegment]   # end-of-stream: close any open segment as final
```

Algorithm (VADIterator semantics, re-implemented torch-free): enter speech when
prob ≥ threshold (after ≥ min_speech_ms accumulated); exit when prob < threshold−0.15
sustained for min_silence_ms; pad segment start by speech_pad_ms (keep a rolling
pre-buffer); while inside speech emit a partial (`final=False`) every `hop_s`
containing audio from segment start (capped to the trailing RAW_WINDOW_SECONDS);
at exit emit `final=True` with the full padded segment; force-cut at max_segment_s
(emit final, immediately reopen; `seq` increments). `seq` is monotonically
increasing, assigned at segment open. `energy` = mean RMS over the segment audio
clamped to [0, 1]. Timestamps `t` are seconds since capture start; the pipeline
supplies `t = frames_consumed * FRAME_SAMPLES / SAMPLE_RATE`.

`asr/dedup.py` (WP5):

```python
def dedup_overlap(prev: str, new: str, *, max_overlap_words: int = 12) -> str
    # longest case/punct-insensitive suffix(prev)/prefix(new) word overlap; returns
    # `new` with the overlapping prefix removed (used when force-cut segments continue)
```

`asr/engine.py` (WP5):

```python
@dataclass(frozen=True)
class ASRResult: text: str; avg_logprob: float; no_speech_prob: float
class ASREngine:
    def __init__(self, model_repo_or_path: str) -> None    # store identifier; model loads lazily
                                                           # inside mlx-whisper's ModelHolder
    def warmup(self) -> None                               # transcribe 1 s of silence
    def transcribe(self, audio: np.ndarray, *, prev_text: str | None = None) -> ASRResult
        # mlx_whisper.transcribe(audio, path_or_hf_repo=..., language="it", task="transcribe",
        #   temperature=0.0, condition_on_previous_text=False, no_speech_threshold=0.6,
        #   initial_prompt=prev_text, verbose=None, fp16=True)
        # audio: float32 mono 16 kHz in [-1, 1]. Join segment texts; average the per-segment
        # avg_logprob/no_speech_prob weighted by segment duration; strip whitespace.
    def is_reliable(self, r: ASRResult) -> bool            # False if no_speech_prob > 0.6
                                                           # or avg_logprob < -1.0 or empty text
```

Model path resolution: pass a LOCAL directory (models_dir()/<repo dirname>) when it
exists, else the HF repo id (dev convenience). Never trigger network when
`HF_HUB_OFFLINE=1` is set (manager sets it once models are complete).

`llm/contract.py` (WP6):

```python
@dataclass(frozen=True)
class TranslationPair: it: str; en: str
def parse_translation_json(raw: str) -> TranslationPair | None
    # strip whitespace/code fences; locate first balanced {...}; json.loads;
    # require keys "it" and "en" with non-empty str values; on any failure try a
    # regex fallback for "it"/"en" string fields; else None. Never raises.
```

`llm/prompts.py` (WP6):

```python
def fast_messages(it_text: str, glossary_terms: list[GlossaryEntry]) -> list[dict[str, str]]
    # short system prompt: translate Italian→English, output ONLY the translation,
    # keep glossary sources verbatim / use given targets
def refine_messages(it_text: str, context: list[TranslationPair],
                    glossary_terms: list[GlossaryEntry]) -> list[dict[str, str]]
    # system prompt: fix punctuation/grammar of the Italian, translate with the
    # conversation context (last N pairs, both languages), obey glossary;
    # output STRICT JSON {"it": "...", "en": "..."} and nothing else
```

`llm/engine.py` (WP6):

```python
class LLMEngine:
    def __init__(self, repo_or_path: str, fallback_repo_or_path: str) -> None  # load() primary now;
                                                                               # cache (model, tokenizer)
    def warmup(self) -> None
    def translate_fast(self, it_text: str, glossary: Glossary) -> str
        # apply_chat_template(fast_messages...); generate(max_tokens = min(256, 2×prompt-token-estimate + 32),
        # sampler=make_sampler(temp=0.0)); strip; fall back to it_text if empty
    def refine(self, it_text: str, glossary: Glossary) -> TranslationPair
        # context from internal deque; parse_translation_json; on None → TranslationPair(it_text,
        # translate_fast(it_text, glossary)) — the pipeline must never see a parse failure.
        # Thin blocking wrapper over refine_steps (below), kept for callers wanting one call.
    def refine_steps(self, it_text: str, glossary: Glossary) -> Generator[None, None, TranslationPair]
        # ADR-7 cooperative preemption: same prompt/sampler/max_tokens as refine, but drives
        # stream_generate token-by-token, yields None per token so the inference worker can
        # service a pending RAW/CONTROL/SHUTDOWN between tokens; parses + returns the pair on
        # completion (same fallback as refine); mx.clear_cache() in finally (fires on abandon too)
    def push_context(self, pair: TranslationPair) -> None    # deque(maxlen=current limit)
    def set_context_limit(self, n: int) -> None              # ADR-13 soft degrade
    def switch_to_fallback(self) -> None                     # ADR-13 hard degrade; free old model,
                                                             # mx.clear_cache(), load fallback
    @property
    def active_model(self) -> str
```

Call `mx.clear_cache()` after every REFINE generation (long-running daemon hygiene).

`glossary.py` (WP3):

```python
@dataclass(frozen=True)
class GlossaryEntry: source: str; target: str | None      # None = never translate
class Glossary:
    def __init__(self, path: Path) -> None                 # missing/corrupt file → empty; log warning
    def reload(self) -> None                               # thread-safe (lock)
    def entries(self) -> list[GlossaryEntry]
```

File schema: `{"entries": [{"source": "...", "target": "..."|null}]}`.

`memory_guard.py` (WP3) — decision logic pure & unit-testable, side effects injected:

```python
class Level(enum.Enum): OK; DEGRADED_CONTEXT; DEGRADED_MODEL
class MemoryGuard:
    def __init__(self, *, soft_mb: int = RSS_SOFT_MB, hard_mb: int = RSS_HARD_MB) -> None
    def evaluate(self, rss_mb: int) -> Level    # monotonic escalation, hysteresis: never de-escalates
    @staticmethod
    def rss_mb() -> int                          # psutil.Process().memory_info().rss // 1MB
```

`modelmgr/registry.py` (WP3):

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str            # "asr" | "llm" | "llm_fallback" | "vad"
    repo: str | None     # HF repo id (None for direct-URL vad)
    url: str | None      # direct URL (vad only)
    local_dirname: str   # directory / filename under models_dir()
    approx_bytes: int
    license: str
MODELS: tuple[ModelSpec, ...]
```

`modelmgr/manager.py` (WP3):

```python
ProgressCb = Callable[[str, int, int], None]     # (model_name, bytes_done, bytes_total)
class ModelManager:
    def __init__(self, models_dir: Path) -> None
    def status(self) -> dict[str, bool]           # name → complete (marker file `.complete`
                                                  # written after verified download)
    def all_ready(self) -> bool
    def ensure_all(self, progress: ProgressCb) -> None
        # HF models: snapshot_download(repo, local_dir=..., tqdm_class=<subclass forwarding
        # update() to progress>); resume automatic; write .complete marker after return.
        # vad: stream URL to temp file, verify exact size 2_327_524 bytes, atomic rename.
        # After all complete: os.environ["HF_HUB_OFFLINE"] = "1".
    def local_path(self, name: str) -> Path
```

`server/protocol.py` (WP7) — serialization + validation, pure:

```python
def encode_event(event: ...) -> str                 # → compact JSON (see §5); every event dataclass
                                                    # from events.py plus dict-based ad-hoc events
def decode_command(raw: str | bytes) -> Command      # dataclass union; raises ProtocolError on junk
@dataclass(frozen=True) class StartCmd: kind: Literal["mic","device","system"]; index: int | None  # ADR-17
@dataclass(frozen=True) class StopCmd: ...
@dataclass(frozen=True) class ListDevicesCmd: ...
@dataclass(frozen=True) class DownloadModelsCmd: ...
@dataclass(frozen=True) class ReloadGlossaryCmd: ...
@dataclass(frozen=True) class PingCmd: ...
class ProtocolError(ValueError): ...
```

`server/ws.py` (WP7):

```python
class SubtitleServer:
    def __init__(self, token: str, on_command: Callable[[Command], Awaitable[None]]) -> None
    async def start(self) -> int                    # serve on 127.0.0.1 port 0 → returns bound port;
                                                    # process_request rejects bad ?token= with 401
    async def broadcast_json(self, payload: str) -> None     # websockets.broadcast to live clients
    async def send_state_snapshot(self, ws) -> None # on connect: hello + current status
    async def stop(self) -> None
```

Incoming messages → `decode_command` → `await on_command(cmd)`; `ProtocolError` →
send `error` event `code="bad_command"` to that client only; never crash the server.

`pipeline.py` (WP9) — owns lifecycle; state machine `idle → downloading → loading_models → running ↔ stopped`,
`error` from anywhere non-fatally. Wires: capture thread → frame queue → segmenter
thread → PriorityQueue jobs → inference thread (ADR-7) → `asyncio.run_coroutine_threadsafe`
broadcast. RAW tier emits split (ADR-16): the Italian transcript broadcasts
immediately after ASR (`en` = previous partial's translation for the seq, else
`""`), then the same seq re-broadcasts with fresh `en` after `translate_fast`; a
newer queued RAW for the seq skips the older job's translate half once the seq
has any English (the first translate per seq always completes). Consecutive
force-cut continuation: apply `dedup_overlap` between the
previous final text and the new raw text of the continuation segment. Memory task
every 5 s applies ADR-13 via `LLMEngine.set_context_limit` / `switch_to_fallback`
and broadcasts `memory` events. Source `kind:"system"` (ADR-17) skips ffmpeg
entirely: it gates on `system_audio_supported()` (else `error`
`code="system_audio_unavailable"`, state stays idle) then drives a
`SystemAudioCapture(find_audiotap())` through the same session path as mic/device.
`system_capture_factory` / `find_audiotap_fn` / `system_audio_supported_fn` are
injected (production defaults from `audio/*`), like the ffmpeg equivalents.

File source for E2E (WP9): `cli.py` gains `--wav-file PATH` (debug/smoke flag) —
pipeline then uses `FileCapture` (same `frames()`/`start()`/`stop()`/`error`
surface as `AudioCapture`, defined in `pipeline.py` or `audio/capture.py` per
WP9's choice… ruling: `audio/` is WP1-owned and closed, so `FileCapture` lives in
`pipeline.py`): reads the WAV (must be 16 kHz mono PCM; stdlib `wave` module),
yields FRAME_SAMPLES float32 frames paced to real time (sleep to wall clock), then
EOF ends the iterator. Sessions with `--wav-file` auto-start on launch (no `start`
command needed) and broadcast a final `status` `stopped` when the file ends.

`cli.py` (WP9): argparse (`--models-dir`, `--log-level`, `--port`, `--wav-file`), builds Settings,
starts asyncio main, prints exactly one line to stdout when the WS server is bound:
`SOTTOVOCE_READY {"port": <int>, "token": "<secrets.token_urlsafe(32)>"}` (flush),
then serves until SIGTERM/SIGINT → graceful shutdown (stop capture, drain, close WS).

---

## 5. WebSocket protocol (single source of truth)

Server → client (JSON text frames):

```json
{"type":"hello","version":"1.0.0","models_ready":true,"state":"idle","system_audio":true}
{"type":"status","state":"idle|downloading|loading_models|running|stopped|error","detail":"optional str"}
{"type":"download_progress","model":"llm","pct":42.1,"bytes_done":1,"bytes_total":2}
{"type":"devices","devices":[{"index":0,"name":"MacBook Pro Microphone"}]}
{"type":"subtitle","seq":7,"tier":"raw","it":"...","en":"...","t_start":12.3,"t_end":14.8,"speaker_energy":0.42}
{"type":"memory","rss_mb":7900,"level":"ok"}
{"type":"error","code":"ffmpeg_missing|capture_failed|bad_command|model_download_failed|system_audio_unavailable|internal","message":"..."}
{"type":"pong"}
```

Client → server:

```json
{"type":"start","source":{"kind":"mic"}}
{"type":"start","source":{"kind":"device","index":2}}
{"type":"start","source":{"kind":"system"}}
{"type":"stop"}
{"type":"list_devices"}
{"type":"download_models"}
{"type":"reload_glossary"}
{"type":"ping"}
```

Rules: `mic` = first device whose name matches `(?i)microphone` else index 0.
`system` (ADR-17) = native Core Audio system-audio capture, no `index`; the daemon
gates it on `hello.system_audio` (macOS ≥ 14.4 + helper) and re-validates on `start`,
emitting `error` `code="system_audio_unavailable"` when unavailable.
Subtitle `tier:"raw"` may repeat for one `seq` with growing text; the first raw
for a partial may carry `en:""` (or the previous partial's `en`) and is then
re-sent with fresh English (ADR-16 split raw). `tier:"refined"`
arrives at most once per seq and is terminal. UI keys rendering by `seq`.

---

## 6. Frontend contracts

### Rust (`src-tauri`, WP4)

- `state.rs`: `pub struct BackendInfo { pub port: u16, pub token: String }` inside
  `pub struct AppState { pub backend: Mutex<Option<BackendInfo>>, pub child: Mutex<Option<CommandChild>> }`
  (managed via `app.manage`).
- `sidecar.rs`: `pub fn spawn_sidecar(app: &AppHandle) -> anyhow::Result<()>` —
  `app.shell().sidecar("sottovoce")?.args(["--log-level","INFO"])`, consume
  `CommandEvent::Stdout` lines; `pub fn parse_ready_line(line: &str) -> Option<(u16, String)>`
  (unit-tested, `#[cfg(test)]`); on match → store BackendInfo + `app.emit("backend-ready",
  {port, token})`. Stderr lines → `log::warn!`. On `CommandEvent::Terminated` when not
  shutting down → restart with backoff 1 s, 2 s, 4 s, 8 s, 16 s (max 5 attempts) →
  then emit `backend-failed` event. Kill child in `RunEvent::ExitRequested`.
- `tray.rs`: `TrayIconBuilder` with `icon_as_template(true)`; menu ids:
  `toggle_run` ("Start/Stop Subtitles"), `show_overlay`, `show_main` ("Settings…"),
  `quit`. Menu events: `toggle_run` → `app.emit("tray-toggle-run", ())`;
  `show_overlay` toggles overlay window visibility; `show_main` shows+focuses main;
  `quit` → `app.exit(0)`. Activation policy Accessory in setup.
- `commands.rs` (all `#[tauri::command]`):
  ```rust
  fn get_backend_info(state) -> Option<BackendInfo>
  fn set_click_through(app, enabled: bool) -> Result<(), String>   // overlay window set_ignore_cursor_events
  fn load_glossary(app) -> Result<String, String>                  // read glossary_path; "" if absent
  fn save_glossary(app, json: String) -> Result<(), String>        // validate serde_json, atomic write
  fn export_transcript(app, content: String, format: String) -> Result<Option<String>, String>
      // dialog save (.txt/.srt), write file, return chosen path (None = cancelled)
  fn install_blackhole(app) -> Result<(), String>   // spawn `brew install --cask blackhole-2ch`,
      // stream stdout/stderr lines as app.emit("blackhole-install-output", line);
      // emit("blackhole-install-done", success: bool)
  fn restart_backend(app, state) -> Result<(), String>
  fn open_system_audio_settings(app) -> Result<(), String>  // ADR-17: /usr/bin/open the
      // Screen & System Audio Recording pane (no payload); mirrors open_mic_settings
  ```
  Glossary path in Rust: `dirs::home_dir()/Library/Application Support/SottoVoce/glossary.json`
  — must byte-match the backend's path.
- `tauri.conf.json`: two windows —
  `overlay`: `transparent:true, decorations:false, alwaysOnTop:true, visibleOnAllWorkspaces:true,
  skipTaskbar:true, resizable:true, width:720, height:120, shadow:false` and
  `main`: normal window `visible:false, width:760, height:560, title:"SottoVoce"`.
  `app.macOSPrivateApi: true` (+ Cargo feature `macos-private-api` — BOTH required).
  `bundle`: `targets:["app","dmg"]`, `externalBin:["binaries/sottovoce"]`,
  `resources:["../..​/backend/dist/sottovoce/"]` mapped into `sidecar-dist/` (WP11
  finalizes the resources mapping), `macOS.minimumSystemVersion:"14.0"`,
  `macOS.signingIdentity:"-"`, identifier `it.sottovoce.app`, version `1.0.0`.
- `capabilities/default.json`: core window/event/tray perms for both windows +
  `shell:allow-execute` scoped: sidecar `{"name":"binaries/sottovoce","sidecar":true,"args":true}`
  and brew `{"name":"/opt/homebrew/bin/brew","args":["install","--cask","blackhole-2ch"]}` +
  `dialog:default`, `fs` scoped to `$APPDATA` and `$HOME/Library/Application Support/SottoVoce`,
  `store:default`.
- `Info.plist`: `NSMicrophoneUsageDescription` = "SottoVoce captures meeting audio to
  generate live subtitles. Audio never leaves this Mac." plus (ADR-17)
  `NSAudioCaptureUsageDescription` = "SottoVoce captures the audio this Mac plays to
  generate live subtitles. Audio never leaves this Mac." (its own TCC category; lands
  in `SottoVoce.app` = the responsible process for the helper grandchild).
- Launcher script `binaries/sottovoce-aarch64-apple-darwin` (committed, `chmod +x`):
  resolve script dir; if `../Resources/sidecar-dist/sottovoce/sottovoce` exists →
  `exec` it; else `exec "$DIR/../../../backend/dist/sottovoce/sottovoce"` (dev).

### React (WP4 scaffold, WP8 overlay, WP10 main)

- `App.tsx` (WP4, stable): `const label = getCurrentWindow().label;`
  `label === "overlay" ? <Overlay/> : <Main/>`.
- `lib/types.ts` (WP8): TS discriminated unions mirroring §5 verbatim
  (`ServerEvent`, `ClientCommand`).
- `lib/ws.ts` (WP8):
  ```ts
  export class BackendSocket {
    constructor(onEvent: (e: ServerEvent) => void, onStatusChange: (s: ConnState) => void)
    async connect(): Promise<void>   // invoke("get_backend_info") with retry (500 ms × 20)
                                     // + listen("backend-ready"); ws://127.0.0.1:{port}/?token=…
                                     // reconnect with 1s→8s backoff; JSON parse guarded
    send(cmd: ClientCommand): void   // queue until open
    close(): void
  }
  ```
- `SubtitleBar.tsx` (WP8): props `{ subtitles: Subtitle[]; dual: boolean; fontSize: number }`;
  renders last 2 seqs; refined replaces raw for the same seq with a 150 ms opacity
  crossfade (CSS transition on a key change — no flicker, no layout jump); dual mode
  stacks IT (dimmed, smaller) above EN. Tailwind only; `data-tauri-drag-region` on
  the container; readable on any background (dark translucent pill behind text).
- Socket ownership (amended ruling): EACH window owns its own `BackendSocket` —
  the server is multi-client and broadcasts every event to all connections.
  No cross-window relay of WS data. Overlay consumes subtitle/status/memory/error;
  Main consumes status/download_progress/devices/error and sends
  `download_models`/`list_devices`/`reload_glossary` itself.
- `Overlay.tsx` (WP8): owns its `BackendSocket`; listens for tauri events
  `tray-toggle-run` (send start/stop per current state; device from settings) and
  settings-change events from main window (`settings-changed` via `emit`); maintains
  subtitle list (cap 200, drop oldest); surfaces `error` events received while a
  session is running in the status strip (small error dot + message); session
  transcript accumulation (persist refined subtitles to plugin-store file
  `session-transcript.json` so the main window can export).
- `lib/settings.ts` (WP8): plugin-store `settings.json`, schema:
  `{ fontSize: number (14–48, default 24), dual: boolean (false), theme: "auto"|"light"|"dark",
  clickThrough: boolean (false), sourceKind: "mic"|"device"|"system", deviceIndex: number|null }`
  with `get()/set()` typed helpers + change notification via tauri `emit("settings-changed")`.
  (ADR-17: `sourceKind` default stays `"mic"`; `deviceIndex` stays `null` unless
  `sourceKind === "device"`; unknown persisted values normalize to `"mic"`.)
- `Main.tsx` (WP10): tabs Onboarding (auto-shown until models ready + audio OK),
  Settings, Glossary, Export. Onboarding: model download progress (per-model bars
  from `download_progress`), mic-permission explainer, BlackHole wizard
  (detect via `devices` list containing `(?i)blackhole`; install button streaming
  `blackhole-install-output`; Multi-Output Device step-by-step with screenshots-free
  numbered instructions from ADR-10). Settings: sliders/toggles → settings.ts +
  `set_click_through`. (ADR-17: `Main` reads `hello.system_audio` into state and
  passes `systemAudioOk` to Settings + Onboarding as props. Settings source picker
  adds "System audio (macOS 14.4+)", rendered but `disabled` with a hint when
  `!systemAudioOk`; a persisted `sourceKind==="system"` while unsupported shows an
  inline warning. Onboarding leads with System audio on 14.4+ — a one-time "System
  Audio Recording" prompt fires on first Start, with an "Open settings" button →
  `invoke("open_system_audio_settings")` — and demotes the BlackHole wizard under a
  collapsed "Fallback for macOS 14.0–14.3 (BlackHole)" section, internals untouched.) GlossaryEditor: table CRUD → `save_glossary` → Main sends WS
  `reload_glossary` on its own socket (amended ruling — no overlay relay). Export: `.txt` (plain lines with `[mm:ss]`) and
  `.srt` (`lib/srt.ts`: `toSrt(subs: Subtitle[]): string`, `toTxt(...)`—
  sequential numbering, `HH:MM:SS,mmm` from `t_start/t_end`) → `export_transcript`.
- Styling: enterprise-clean, Tailwind, light/dark via `prefers-color-scheme` +
  theme override on `<html data-theme>`; no animation beyond the subtitle crossfade
  and progress bars.

---

## 7. Conventions (all coders)

- **Python**: ruff + mypy --strict clean (pins in pyproject; run
  `.venv/bin/ruff check src tests`, `.venv/bin/mypy` from `backend/`). Full type
  annotations, stdlib dataclasses, `from __future__ import annotations` not needed
  (3.12). Module-level `logger = logging.getLogger(__name__)`. No `print` (stdout
  is the READY channel). No global mutable state; threads receive dependencies via
  constructor. Every subprocess and file I/O wrapped with explicit error handling →
  logged + converted to protocol `error` events; the daemon never crashes on bad input.
- **TypeScript**: `tsc --noEmit` + eslint clean, `strict: true`, no `any`
  (use `unknown` + narrowing), named exports only (except `App`).
- **Rust**: `cargo clippy --all-targets -- -D warnings` clean, `cargo fmt`,
  `anyhow::Result` internally, `Result<_, String>` at command boundary.
- **Tests**: unit tests colocated per §3 tree; deterministic, offline, < 30 s per
  file. Anything needing real models/binaries → `@pytest.mark.integration` +
  auto-skip when asset absent. Fakes over mocks where practical (e.g. fake VAD
  callable, fake ffmpeg via a tiny Python script fixture, in-process WS client).
- **Forbidden anywhere in shipped code** (CI greps): `TODO`, `FIXME`, `XXX`,
  `placeholder`, `not implemented`, `mock` (tests excluded), `unimplemented!`,
  `todo!`, bare `pass` bodies, `NotImplementedError`.
- Commit style: `feat(wp3): model manager` etc. No Co-Authored-By lines.

---

## 8. Work packages

Wave 1 (parallel, disjoint):
- **WP1 audio** (`audio/*`, tests): acceptance — device parsing against captured
  real-world stderr fixtures (≥ 2 formats), capture lifecycle test with fake-ffmpeg
  script (emits known f32le pattern; assert exact frames), stop() kills process.
- **WP2 vad** (`vad/*`, `scripts/fetch_assets.py`, tests): acceptance — segmenter
  unit tests with scripted prob sequences (enter/exit thresholds, min_silence,
  pad, force-cut, partial cadence, flush); silero integration test (marked) runs the
  real onnx on synthesized tone+silence and asserts speech detected. fetch_assets
  downloads onnx with size verification, idempotent.
- **WP3 core** (`config`, `logging_setup`, `events`, `glossary`, `memory_guard`,
  `modelmgr/*`, tests): acceptance — memory-guard threshold/hysteresis table test;
  glossary corrupt-file recovery; manager `status()`/marker logic with a fake HF
  downloader injected; registry sums ≤ 5 GB assertion; NO network in tests.
- **WP4 tauri shell** (frontend scaffold + src-tauri, launcher script): acceptance —
  `npm run build` (tsc+vite) green, `cargo test` green (ready-line parser cases:
  valid, junk, split JSON), `cargo clippy -D warnings` green. `tauri dev` compiles.
  Minimal-but-functional window shells (Overlay: connects nothing, renders app name;
  Main: shows backend state via `get_backend_info` polling) — real implementations
  land in WP8/WP10; shells must still pass the no-placeholder grep.

Wave 2 (parallel, disjoint):
- **WP5 asr** (`asr/*`, tests): dedup exhaustive unit tests; engine unit tests with
  `mlx_whisper.transcribe` monkeypatched (verify exact kwargs, result reduction,
  reliability filter); marked integration test with real model if present.
- **WP6 llm** (`llm/*`, tests): contract parser fuzz-ish table (fences, prefix chatter,
  nested braces, invalid JSON, non-string values); prompt snapshot tests (glossary
  injection, context windowing); engine with fake mlx_lm module (monkeypatch
  `load`/`generate`) verifying fallback-on-parse-failure and `switch_to_fallback`.
- **WP7 server** (`server/*`, tests): protocol round-trip for every message; ws test:
  real server on ephemeral port, good/bad token (expect 401), command dispatch,
  broadcast to 2 clients, malformed JSON → error event, clean shutdown.
- **WP8 overlay UI** (`lib/types,ws,settings`, `SubtitleBar`, `Overlay` replacement,
  vitest): SubtitleBar render tests (raw→refined swap, dual mode, font size);
  ws client tests with a mock WebSocket (queueing before open, reconnect, dispatch).

Wave 3 (parallel, disjoint):
- **WP9 pipeline** (`pipeline`, `cli`, `__main__`, `__init__`, tests): end-to-end
  in-process test with ALL engines faked (scripted VAD probs + fake ASR/LLM):
  feed synthetic frames → assert exact subtitle event sequence raw→refined, seq
  handling, force-cut dedup, memory degrade path, READY line format, SIGTERM clean exit.
- **WP10 main UI** (`Main`, `Onboarding`, `Settings`, `GlossaryEditor`, `ExportPanel`,
  `lib/srt`, vitest): srt/txt golden tests; glossary editor CRUD tests; onboarding
  state machine tests (models missing → progress → ready).
- **WP11 packaging** (`sottovoce.spec`, `Makefile`, `scripts/make_fixture.sh`,
  `scripts/e2e_smoke.py`, `.github/workflows/ci.yml`, `NOTARIZATION.md`):
  PyInstaller onedir with `collect_all` for mlx/mlx_lm/mlx_whisper/onnxruntime +
  `copy_metadata` for hub/transformers-adjacent packages, `excludes=["torch"]`;
  Makefile targets `setup`, `fixture`, `test`, `lint`, `sidecar`, `build`, `e2e`,
  `dev`; CI on `macos-14`: lint + unit tests + cargo test + frontend build
  (no model downloads, no dmg); NOTARIZATION.md with exact codesign/notarytool
  commands incl. hardened-runtime re-sign of nested sidecar binaries (research
  finding: Tauri doesn't apply `--options runtime` to externalBin).
- **WP12 docs** (`README.md`, `CHANGELOG.md`): install (one `make setup`), usage,
  ASCII architecture diagram, troubleshooting (BlackHole + Multi-Output, mic
  permission TCC reset, overlay-vs-fullscreen ADR-5 note, ffmpeg missing), model
  licenses table (exact: MIT / Apache-2.0 / Llama 3.2 Community License / MIT),
  CHANGELOG 1.0.0 keep-a-changelog format.

Dependencies: Wave 2 builds on wave-1 modules as libraries (import-only). WP9
imports everything (wave 3). WP11 depends on WP4's conf + WP9's cli. WP8/WP10
replace WP4's window shells.

---

## 9. Quality gates (Directive audit — all must pass before DONE)

1. `backend`: pytest all green (integration tests may auto-skip without models).
2. `frontend`: vitest green; `cargo test` green.
3. Lint: ruff, `mypy --strict`, eslint, `tsc --noEmit`, `cargo clippy -D warnings` — all clean.
4. `scripts/e2e_smoke.py`: fixture WAV → full real pipeline headless → non-empty
   English output; first raw subtitle < 2.2 s/segment and English-bearing raw
   < 2.8 s/segment on M-series — the MEASURED envelope, not the original 1.5 s
   aspiration, which the pinned models cannot meet (ADR-16 documents the floor,
   the evidence, and the path to fixing it). Timing asserts skipped in CI.
5. `make build` → `.app` + `.dmg` (ad-hoc signed) via Tauri bundler.
6. Placeholder grep (§7 list) empty over shipped code (tests excluded).
7. README complete per WP12 scope.
8. Version 1.0.0 everywhere (pyproject, tauri.conf.json, Cargo.toml, package.json,
   `__init__.py`, CHANGELOG), MIT LICENSE present.
