# SottoVoce

Live Italian → English meeting subtitles, 100% on-device on Apple Silicon. No
cloud calls, no telemetry, no account. Audio is captured, transcribed,
translated, and rendered in a floating overlay entirely on your Mac.

---

## Requirements

- macOS 14 (Sonoma) or later, Apple Silicon (M1 or newer)
- 16 GB RAM recommended (8 GB minimum; see [Architecture](#architecture) for the
  memory guard behavior under pressure)
- ~5 GB free disk space for models
- [Homebrew](https://brew.sh)
- Python 3.12
- Node.js 20+
- Rust (only required to build from source)

---

## Install

One command sets up the backend virtualenv, frontend dependencies, and
system tools (ffmpeg via Homebrew):

```bash
make setup
```

Then either run in development mode:

```bash
make dev
```

or build the production app:

```bash
make build
```

`make build` produces a signed (ad-hoc) `.app` and `.dmg` via the Tauri
bundler.

On first launch, the onboarding flow downloads ~4.9 GB of models (ASR,
translation, and fallback translation weights) with a per-model progress bar.
Once downloaded, everything runs fully offline — model downloads are the only
network access the app ever makes.

---

## Usage

SottoVoce runs as a menu-bar (tray) app.

- **Start / Stop**: click the tray icon, or use the "Start/Stop Subtitles"
  menu item.
- **Mic mode**: zero setup — SottoVoce captures your default microphone and
  transcribes what it hears.
- **System-audio mode (macOS 14.4+)**: the primary way to caption a meeting
  app (Zoom, Teams, Meet) or anything else your Mac plays — no virtual driver,
  no setup. SottoVoce captures the system audio mix directly via macOS Core
  Audio process taps. Pick **System audio** in Settings; the first time you
  press Start, macOS shows a one-time **"System Audio Recording"** permission
  prompt (attributed to SottoVoce) — grant it and English subtitles flow. You
  keep hearing the meeting normally; nothing is routed away from your speakers.
  See [Troubleshooting](#troubleshooting) if the prompt is missed or denied.
  - **Captioning a browser meeting or media** (Google Meet/YouTube in Chrome,
    Safari, etc.): audio playing in a browser is part of the system audio mix,
    so switch the source to **System audio** in Settings — Mic mode only hears
    your microphone, not the browser tab's sound.
- **System-audio via BlackHole (macOS 14.0–14.3 fallback)**: on macOS versions
  older than 14.4, the native tap is unavailable, so system-audio capture falls
  back to [BlackHole](#model-licenses--third-party-tools). Open the in-app setup
  wizard (Main window → Onboarding → the "Fallback for macOS 14.0–14.3"
  section) to install BlackHole and configure it automatically. In short, the
  wizard:
  1. Installs the `blackhole-2ch` Homebrew cask.
  2. Guides you to create a **Multi-Output Device** in Audio MIDI Setup that
     combines BlackHole with your speakers, so you still hear the meeting
     while SottoVoce captures it.
  3. Has you select that Multi-Output Device (or BlackHole directly) as the
     capture device inside SottoVoce.

  See [Troubleshooting](#troubleshooting) for the full manual steps and
  known audio-drift caveats.
- **Overlay**: the floating subtitle bar.
  - Drag anywhere on the bar to move it.
  - Resize with the grip in the bottom-right corner.
  - Font-size slider in Settings.
  - Toggle **EN-only** vs **IT + EN dual** display.
  - **Click-through** toggle: lets clicks pass through the overlay to the
    window behind it, so it never steals focus.
- **Glossary**: define terms that should never be translated (e.g. product
  names) or that must use a specific forced English rendering. Edit them in
  the Main window's Glossary tab; changes apply to the running session
  immediately.
- **Export**: save the session transcript as `.txt` (plain lines with
  `[mm:ss]` timestamps) or `.srt` (subtitle file with sequential numbering
  and `HH:MM:SS,mmm` timing) from the Export tab.

---

## Architecture

```text
 ffmpeg (mic/device)  ·  sottovoce-audiotap (system audio, Core Audio tap)
        │  16 kHz mono f32le frames
        ▼
 Silero VAD (onnxruntime)
        │  speech segments (partial + final)
        ▼
 mlx-whisper large-v3-turbo-8bit  ── Italian ASR
        │  raw Italian text
        ▼
 Qwen3-4B-Instruct 4-bit  ── two-tier translation
        │  raw (<1.5 s)  →  refined (replaces raw in place)
        ▼
 WebSocket (ws://127.0.0.1:<port>/?token=...)
        │
        ▼
 Tauri overlay (React)
```

**Two-tier latency design.** Every speech segment is translated twice. A
**raw** pass runs the moment VAD closes a segment (or on partial-cadence
ticks while speech is ongoing), targeting sub-1.5-second latency so subtitles
never lag noticeably behind speech. A **refined** pass then re-translates the
same segment with conversation context (recent Italian/English pairs) and
glossary rules, producing corrected punctuation, grammar, and terminology.
The refined subtitle replaces the raw one in place, keyed by the same
sequence number, so viewers see an instant (if occasionally rough) subtitle
that quietly improves a moment later — never a blank gap while waiting for
quality.

**Memory guard.** A background check runs every 5 seconds against the
daemon's resident set size (RSS):
- **≥ 8000 MB (soft limit)**: the LLM's rolling conversation context shrinks
  from 15 segments to 4, reducing memory pressure from context accumulation.
- **≥ 9000 MB (hard limit)**: the daemon swaps the primary translation model
  (Qwen3-4B) for a smaller fallback (Llama-3.2-3B), freeing the larger
  model's weights. Context stays at the shrunk 4-segment size from the soft
  limit.

Degradation is one-way for the session (no auto-upgrade back once triggered,
to avoid oscillating under sustained pressure) and never crashes the daemon —
worst case is a smaller model and shorter context, not a dropped session.

---

## Notes for anyone packaging MLX in a Tauri app

These are the bugs that only appeared in the built `.app` — every test suite ran
against the venv Python and stayed green through all of them. If you are
building something similar, this section is the part worth reading.

**PyInstaller loses MLX's Metal shader library.** PyInstaller flattens native
dylibs into `_internal/`, but MLX locates `mlx.metallib` by looking *next to its
own dylib*. `collect_all("mlx")` keeps the metallib at its package path, so the
two end up in different directories, and the first GPU operation throws an
uncaught C++ exception that aborts the whole process with `SIGABRT`. Ship a
second copy of the metallib beside the flattened dylib (see `backend/sottovoce.spec`).

**The ML stack re-executes your binary.** Something under the hood spawns a
`multiprocessing` helper, which re-runs the frozen executable. Without
`multiprocessing.freeze_support()` in the entry point, that child re-enters your
CLI and dies on argparse.

**Kill your sidecar, or it outlives the app.** A Tauri app cannot kill its
sidecar when it is force-quit, so the daemon is reparented to `launchd` and keeps
running — holding several GB of models. The next launch spawns another one, and
two model-loading daemons on a 16 GB Mac thrash swap until neither finishes
loading. The app looks dead with no error anywhere. Two defenses, both needed:
the daemon exits when its parent dies (`os.getppid() == 1`), and the app reaps
stale daemons before spawning a new one.

**Ask for the microphone yourself.** Capture runs in ffmpeg, a Homebrew binary
several processes removed from the app bundle. Nothing in that chain triggers the
permission prompt on its own, and macOS just returns silence. The app requests
authorization explicitly through AVFoundation at startup
(`frontend/src-tauri/src/permissions.rs`); `NSMicrophoneUsageDescription` in
`Info.plist` is necessary but not sufficient.

**Installing an audio driver needs a password.** `brew install --cask
blackhole-2ch` runs a pkg installer that requires admin rights. Spawned from a
GUI app it has no TTY to prompt on, so it hangs silently forever. The app opens
Terminal instead, where the user can authenticate.

---

## Troubleshooting

**No system audio captured (macOS 14.4+, native mode)**
- The permission prompt appears only **once**, the first time you press Start
  in System-audio mode. If you dismissed it, or subtitles stay blank while the
  Mac is clearly playing sound, grant access manually: System Settings →
  Privacy & Security → **Screen & System Audio Recording** → **System Audio
  Recording Only**, and enable SottoVoce. (The in-app "Open settings" button
  in Onboarding links straight to this pane.)
- If SottoVoce never appears there, or the grant seems stuck, reset it and
  relaunch so the prompt can fire again:
  ```bash
  tccutil reset SystemAudioCaptureRequests it.sottovoce.app
  ```
- **Grant lost after rebuilding the app**: the permission is keyed to the
  app's signing identity, and local builds are ad-hoc signed (identity `-`),
  which changes on every rebuild. So a freshly rebuilt SottoVoce is treated as
  a new app and re-prompts (or needs a re-grant) — expected in development,
  invisible to users of a given released build. Same behavior as the
  microphone grant.
- macOS exposes no way to tell "permission denied" apart from "the Mac is
  simply silent"; if capture yields only silence, check the grant above before
  assuming a bug.

**BlackHole (macOS 14.0–14.3 fallback) not detected in the device list**
- Confirm the cask installed: `brew list --cask blackhole-2ch`.
- Re-run the in-app install step, or install manually:
  `brew install --cask blackhole-2ch`.
- Create a **Multi-Output Device** (Applications → Utilities → Audio MIDI
  Setup → "+" → Create Multi-Output Device): check both your normal output
  (e.g. built-in speakers) and BlackHole 2ch. This lets you hear the meeting
  while SottoVoce captures it via BlackHole.
- Set that Multi-Output Device as your system output for the meeting app,
  and select BlackHole (or the Multi-Output Device) as SottoVoce's capture
  source.
- **Clock drift**: combining two physically independent audio clocks in a
  Multi-Output Device can cause slow drift or occasional clicks over long
  sessions. If audio quality degrades on long calls, set the Multi-Output
  Device's clock source to BlackHole in Audio MIDI Setup, or restart the
  capture periodically.

**Microphone permission not granted**
- Check System Settings → Privacy & Security → Microphone, and enable
  SottoVoce.
- If SottoVoce doesn't appear in the list, or permission is stuck, reset it
  and relaunch:
  ```bash
  tccutil reset Microphone it.sottovoce.app
  ```

**"ffmpeg missing" error**
- Install ffmpeg via Homebrew:
  ```bash
  brew install ffmpeg
  ```
- SottoVoce looks for ffmpeg in this order: the `SOTTOVOCE_FFMPEG`
  environment variable (if set), then `/opt/homebrew/bin/ffmpeg`, then
  whatever `ffmpeg` resolves to on your `PATH`. Set `SOTTOVOCE_FFMPEG` to
  point at a specific binary if you have a non-standard install.

**Overlay doesn't appear above fullscreen apps**
- Known limitation: the overlay is a standard always-on-top Tauri window and
  cannot float above another application's *fullscreen Space* (macOS
  reserves fullscreen Spaces above all other windows, including
  always-on-top ones). Run the meeting app in windowed mode, or keep it on
  a separate Space/display from the overlay, to see subtitles during the
  call.

**Model download stalls or is interrupted**
- Downloads resume automatically on relaunch — partially downloaded models
  pick up where they left off; there is no manual resume step.

**Logs**
- `~/Library/Application Support/SottoVoce/logs`

**Backend daemon stuck or unresponsive**
- Use the tray menu's restart action to restart the backend process without
  quitting the app.

---

## Model licenses

Models are downloaded on first run from Hugging Face and stored under
`~/Library/Application Support/SottoVoce/models`.

| Model | Purpose | License |
|---|---|---|
| `mlx-community/whisper-large-v3-turbo-8bit` | Italian speech recognition | MIT (upstream OpenAI Whisper large-v3-turbo) |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit` | Primary Italian→English translation | Apache-2.0 |
| `mlx-community/Llama-3.2-3B-Instruct-4bit` | Fallback translation (low-memory) | Llama 3.2 Community License — **not** OSI open source; redistribution and use are subject to Meta's Llama 3.2 Community License terms |
| Silero VAD (`silero_vad.onnx`) | Speech detection | MIT |

The SottoVoce application itself is MIT licensed — see [LICENSE](LICENSE).

**Third-party tools (not bundled, installed separately via Homebrew):**

- **ffmpeg** — LGPL/GPL depending on build configuration. Installed by the
  user via `brew install ffmpeg` (or by `make setup`); never bundled inside
  the app.
- **BlackHole** — GPLv3. Only needed as the system-audio fallback on macOS
  14.0–14.3; on 14.4+ SottoVoce captures system audio natively via Core Audio
  taps with no driver. Installed by the user via the in-app wizard
  (`brew install --cask blackhole-2ch`); never bundled inside the app.

---

## Development

### Repository layout

| Path | Contents |
|---|---|
| `backend/` | Python 3.12 daemon (capture, VAD, ASR, translation, WebSocket server) |
| `frontend/` | Tauri 2 app (Rust shell + React/TypeScript UI) |
| `docs/SPEC.md` | Binding technical specification for the whole project |
| `scripts/` | Asset fetching, fixture generation, headless end-to-end smoke test |
| `fixtures/` | Generated test audio (gitignored, produced by `make fixture`) |
| `NOTARIZATION.md` | Codesign/notarization procedure for release builds |
| `Makefile` | All development and build entry points |

### Make targets

| Target | Purpose |
|---|---|
| `make setup` | Install backend venv + dependencies, frontend `npm install`, Homebrew tools |
| `make fixture` | Generate `fixtures/italian_30s.wav` via `scripts/make_fixture.sh` |
| `make test` | Run backend `pytest` and frontend `vitest` |
| `make lint` | Run `ruff`, `mypy --strict`, `eslint`, `tsc --noEmit`, `cargo clippy -D warnings` |
| `make sidecar` | Build the PyInstaller onedir backend bundle |
| `make build` | Build the production `.app` / `.dmg` via the Tauri bundler |
| `make e2e` | Run `scripts/e2e_smoke.py` against the fixture WAV through the real pipeline |
| `make dev` | Run the backend and `tauri dev` for local development |

### Tests

372 backend unit/integration tests (`pytest`, integration tests requiring
real models or binaries auto-skip when the asset is absent), 129 frontend
tests (`vitest`), and 21 Rust tests (`cargo test`). Run `make test` for all.
A headless end-to-end smoke test (`make e2e`) drives the real pipeline over a
bundled Italian fixture.

### Measured latency (M4, 16 GB)

The Italian subtitle appears about 1.3 s after a phrase is spoken (worst
observed 1.8 s), and the English follows roughly 0.5 s later (median ≈ 1.8 s,
worst observed 2.0 s). A refined, context-aware translation then replaces it in
place a few seconds later.

This is slower than the original design target of 1 s. The floor is the ASR
model: `whisper-large-v3-turbo` costs about 1.1 s per call on an M4 no matter
how short the audio chunk is (its encoder always processes a 30 s padded
window), and the 4-bit build is no faster. See ADR-16 in
[docs/SPEC.md](docs/SPEC.md) for the measurements and the planned fix (a small
model for the instant tier, the large one for the refined tier).

See [docs/SPEC.md](docs/SPEC.md) for the full technical specification
(architecture decisions, module contracts, WebSocket protocol) and
[NOTARIZATION.md](NOTARIZATION.md) for the release signing procedure.

---

## Privacy

Everything runs locally on your Mac. The only network access SottoVoce ever
makes is the first-run download of models from Hugging Face; once models are
downloaded, the app operates fully offline. There is no telemetry, no
analytics, and no account.
