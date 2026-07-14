# Execution Plan — Native System-Audio Capture (Core Audio Process Taps)

SottoVoce v1.next. New capture source `"system"`: captures everything the Mac plays via
macOS Core Audio process taps (no BlackHole, no virtual drivers) on macOS 14.4+.
BlackHole flow stays as the documented fallback for macOS 14.0–14.3.

Plan only — contracts and file-level steps. No implementation code beyond signatures/JSON shapes.

---

## 1. Research findings (web-verified 2026-07-14 — do not re-derive from memory)

### 1.1 API sequence (system-wide tap)

Verified against Apple's official article "Capturing system audio with Core Audio taps",
the AudioCap sample (insidegui), the AudioTee CLI project, and a 2026 field report (DGR Labs):

1. `CATapDescription` — configure a **global mono mixdown tap**: `processes = []`,
   `isExclusive = true` (= "all processes EXCEPT the listed ones"; empty list = everything),
   `isMixdown = true`, `isMono = true`, `isPrivate = true`, `muteBehavior = .unmuted`.
   Convenience init `init(monoGlobalTapButExcludeProcesses:)` encodes the same intent in one
   shot — implementer picks whichever the CLT SDK headers expose; verify at build time.
   WARNING (DGR): `isExclusive` is directional — flipping it post-init silently inverts
   include/exclude semantics.
2. `AudioHardwareCreateProcessTap(description, &tapID)` → tap `AudioObjectID`.
3. Read tap UID via `kAudioTapPropertyUID`; read the tap stream format (ASBD) via
   `kAudioTapPropertyFormat`.
4. `AudioHardwareCreateAggregateDevice` with dictionary keys:
   `kAudioAggregateDeviceNameKey`, `kAudioAggregateDeviceUIDKey` (fresh UUID string),
   `kAudioAggregateDeviceIsPrivateKey: true`,
   `kAudioAggregateDeviceMainSubDeviceKey` = **a real output device UID** (default output),
   `kAudioAggregateDeviceSubDeviceListKey` = [default output device],
   `kAudioAggregateDeviceTapAutoStartKey: true`,
   `kAudioAggregateDeviceTapListKey` = `[{kAudioSubTapUIDKey: <tap UID>,
   kAudioSubTapDriftCompensationKey: true}]`.
   PITFALL (field-verified): tap-as-main-sub-device with an empty sub-device list silently
   produces zero samples — the aggregate needs the real output device for clocking.
5. Read audio with `AudioDeviceCreateIOProcIDWithBlock` on the **aggregate** device with a
   **non-nil** dispatch queue (nil queue silently fails to register), then `AudioDeviceStart`.
   The IO block receives an `AudioBufferList` of Float32; handle interleaved / non-interleaved /
   mono per what the buffer list actually contains.
6. `AVAudioEngine` is NOT a viable simpler alternative: retargeting it at a tap-backed
   aggregate (`kAudioOutputUnitProperty_CurrentDevice`) returns `noErr` but keeps reading the
   default input (field-verified). Use the raw IOProc.
7. Teardown order (matters, field-verified): `AudioDeviceStop` → `AudioDeviceDestroyIOProcID`
   → `AudioHardwareDestroyAggregateDevice` → `AudioHardwareDestroyProcessTap`. Tap and
   aggregate must always be destroyed/recreated **together**; partial rebuilds are unreliable.

Minimum OS: the tap API family is **macOS 14.2+**; the dedicated TCC category
("System Audio Recording Only") and correct prompt categorization are **14.4+** (AudioCap
requires 14.4; DGR recommends deploying ≥ 14.4 for exactly this reason). Product ruling
(given): system source = 14.4+, BlackHole = 14.0–14.3. Gate on 14.4.

### 1.2 Permission plumbing (TCC)

- Info.plist key: **`NSAudioCaptureUsageDescription`** — its own TCC category, separate from
  microphone (Apple docs). TCC pane: System Settings → Privacy & Security → Screen & System
  Audio Recording → **"System Audio Recording Only"** section. Reset for testing:
  `tccutil reset SystemAudioCaptureRequests <bundle-id>`.
- Prompt timing (Apple docs, exact quote): "The first time you start recording from an
  aggregate device that contains a tap, the system prompts you to grant the app system audio
  recording permission." I.e. the prompt fires inside whatever process starts the IO — our
  helper.
- **No public API to pre-request or even check this permission** (AudioCap README, explicit).
  AudioCap uses private TCC framework calls; we will NOT. So there is no analogue of the
  `AVCaptureDevice.requestAccessForMediaType` flow in `permissions.rs` — the prompt fires on
  first tap start, full stop.
- Attribution for a grandchild CLI: TCC attributes to the **responsible process** — the app
  bundle ancestor — and the usage-description key must live in THAT bundle's Info.plist.
  This repo already proves the chain empirically: mic capture runs in ffmpeg (grandchild:
  .app → PyInstaller daemon → ffmpeg) and attributes to `it.sottovoce.app`
  (see `permissions.rs` module docs: "a spawned child inherits its parent's TCC attribution").
  AudioTee (a plain SwiftPM CLI, no bundle) confirms unbundled CLIs can use the API — run
  from a terminal, the prompt attributes to the terminal app.
  COUNTEREXAMPLE / RISK: audiotee issue #7 reports the prompt sometimes not firing when the
  CLI runs under a Node parent on macOS 15.6. See Risks §7.1 for the mitigation + fallback.
- Signing: the TCC record is keyed off the signing identity; unsigned binaries can't exercise
  the prompt (DGR). The linker ad-hoc-signs all arm64 output by default, and this app is
  already ad-hoc signed (`signingIdentity: "-"`) — grants are therefore lost across rebuilds,
  exactly like the existing mic grant today. Accepted, documented in troubleshooting.

### 1.3 Output format

The tap delivers Float32 at the output device's rate (typically 48 kHz; stereo unless a mono
mixdown tap is used — we use mono mixdown, so 1ch Float32 @ device rate). Nothing lets you ask
the tap for 16 kHz. Sanctioned conversion: read the tap ASBD (`kAudioTapPropertyFormat`),
wrap IO-block buffers in `AVAudioPCMBuffer`, and run a streaming **`AVAudioConverter`** to
16 kHz mono Float32 (handles resampling state across calls; manual decimation would alias).
Doc-cache gap: no cache entry exists for AVAudioConverter or Core Audio taps — the swift agent
MUST fetch official docs for `AVAudioConverter` and the tap API before coding, and write
`~/.claude/docs-cache/coreaudio-process-tap@macos14.4.md` + `avaudioconverter@macos14.md` back.

### 1.4 Plain CLI feasibility

Yes: an unsandboxed, ad-hoc-signed, swiftc-compiled CLI with no .app bundle can use this API
(AudioTee is exactly that, macOS 14.2+, built with SwiftPM `swift build`, raw PCM to stdout,
logs to stderr). No entitlements required when unsandboxed (sandbox off is the norm here;
hardened runtime only matters at notarization — see NOTARIZATION.md step). The Info.plist
usage key lives in the responsible app's bundle (SottoVoce.app), not in the CLI.

Sources: [Apple — Capturing system audio with Core Audio taps](https://developer.apple.com/documentation/CoreAudio/capturing-system-audio-with-core-audio-taps),
[Apple — NSAudioCaptureUsageDescription](https://developer.apple.com/documentation/bundleresources/information-property-list/nsaudiocaptureusagedescription),
[insidegui/AudioCap](https://github.com/insidegui/AudioCap),
[makeusabrew/audiotee](https://github.com/makeusabrew/audiotee),
[audiotee issue #7](https://github.com/makeusabrew/audiotee/issues/7),
[DGR Labs — Capturing System Audio on macOS in 2026](https://dgrlabs.co/blog/2026-04-25-capturing-system-audio-on-macos-in-2026.html),
[Apple — AudioHardwareCreateProcessTap](https://developer.apple.com/documentation/coreaudio/audiohardwarecreateprocesstap(_:_:)),
[Apple — AudioHardwareCreateAggregateDevice](https://developer.apple.com/documentation/coreaudio/audiohardwarecreateaggregatedevice(_:_:)).

---

## 2. Design decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | Helper = standalone Swift CLI `sottovoce-audiotap`, source in `native/audiotap/`, built by swiftc (CLT-only machine, no Xcode — consistent with this machine's standing constraint) | Research §1.4: unbundled CLI works; keeps capture out of the Python daemon (no PyObjC) and out of the Rust shell (no realtime audio on the UI process) |
| D2 | Helper stdout contract byte-matches the ffmpeg contract: continuous raw f32le, 16 kHz, mono, no framing | `AudioCapture`'s reader/chunker (`capture.py`) is reused unchanged — helper is a drop-in `ffmpeg` replacement |
| D3 | Bundle the helper INSIDE the PyInstaller onedir (spec `binaries` entry → `backend/dist/sottovoce/sottovoce-audiotap`), not as a separate tauri resource | One resolution path valid in both dev (`backend/dist/...`) and bundled app (`Contents/Resources/sidecar-dist/sottovoce/...`) via the existing resources mapping; zero tauri.conf.json changes; daemon resolves it next to `sys.executable`, mirroring ADR-9's env → default-path → PATH pattern |
| D4 | New protocol source kind `"system"` (closed union grows: `mic\|device\|system`); new error code `"system_audio_unavailable"` for the gating failure; runtime helper death reuses `"capture_failed"` | `system_audio_unavailable` mirrors `ffmpeg_missing` semantics (precondition, actionable fix) and lets the UI render OS/permission guidance; runtime deaths are indistinguishable from other capture failures, so reuse |
| D5 | Frontend learns capability from a new `hello` field `"system_audio": bool` (backend computes: macOS ≥ 14.4 AND helper resolvable) — frontend never parses OS versions | Single source of truth is the process that will actually spawn the helper; no new Rust surface, no version-parse duplication, helper-presence included for free |
| D6 | No permission pre-request in `permissions.rs` | Research §1.2: no public API exists. Prompt fires on first Start — onboarding copy explains the one-time prompt instead |
| D7 | Helper handles default-output-device changes by full tap+aggregate rebuild (listener on `kAudioHardwarePropertyDefaultOutputDevice`) | Meetings routinely switch to/from headphones; aggregate clocks off the output device captured at spawn (§1.1 pitfall); partial rebuilds unreliable (§1.1.7) |
| D8 | `--probe` mode on the helper (start tap, confirm one IO cycle, exit) for manual/live testing only — no WS command, no onboarding button in v1 | Keeps protocol churn minimal; prompt UX on first Start is acceptable ("hears-nothing-changes" user clicks Start once) |

### Open decisions — need user ruling (defaults chosen so work can start)

1. **Version bump**: suggest `1.1.0` everywhere (pyproject, tauri.conf.json, Cargo.toml,
   package.json, `__init__.py`, CHANGELOG). Applied by the orchestrator as a final commit,
   not inside the parallel packages. Confirm.
2. **Error-code name** `system_audio_unavailable` and **hello field name** `system_audio` —
   confirm before agents start (cross-agent contract, painful to rename later).
3. **Onboarding demotion depth**: plan keeps the full BlackHole wizard, collapsed under a
   "Fallback for macOS 14.0–14.3" disclosure. Alternative: hide it entirely on 14.4+. Default: collapsed, always present.

---

## 3. Cross-agent contracts (exact — all four agents code against this section)

### 3.1 Helper CLI (`sottovoce-audiotap`)

- Invocation: `sottovoce-audiotap` (stream mode, no args) | `sottovoce-audiotap --probe`.
- stdout: continuous raw PCM, **f32le, 16 000 Hz, mono**, no header/framing; write+flush per
  converted chunk (≤ 100 ms cadence). Nothing else ever goes to stdout.
- stderr: human-readable one-line diagnostics, prefix `audiotap: `. Parent must drain
  (capture.py already does).
- stdin: helper reads stdin on a background thread; **EOF → clean teardown → exit 0**
  (parent-death safety). Daemon spawns it with `stdin=PIPE` held open, never written.
- Signals: SIGTERM/SIGINT → clean teardown (§1.1.7 order) → exit 0.
- Exit codes: `0` clean stop · `2` OS < 14.4 · `3` tap/aggregate create-or-start failed
  (includes permission denial where it surfaces as an OSStatus error) · `4` converter/format
  setup failed. Any nonzero at runtime → daemon broadcasts `capture_failed` with stderr tail
  (same as ffmpeg path).
- Silence watchdog: ≥ 10 s of all-zero output → ONE stderr warning
  (`audiotap: no system audio flowing — check System Audio Recording permission`); never exits
  on silence (real silence is legitimate).
- `--probe`: create tap + aggregate, start IO, wait for first IO callback (≤ 5 s), teardown,
  exit 0; failure → exit 3 with stderr reason.

### 3.2 WS protocol amendments (SPEC §5)

```json
{"type":"start","source":{"kind":"system"}}
{"type":"hello","version":"…","models_ready":true,"state":"idle","system_audio":true}
{"type":"error","code":"system_audio_unavailable","message":"…"}
```
- `StartCmd.kind` union: `"mic" | "device" | "system"` (`index` must be absent/None for system).
- `ErrorCode` closed union (types.ts) gains `"system_audio_unavailable"`.
- `hello` gains required boolean `system_audio`.

### 3.3 Settings schema (frontend)

`sourceKind: "mic" | "device" | "system"` (default unchanged: `"mic"`); `deviceIndex` stays
`null` when kind ≠ `"device"`. Unknown persisted values still normalize to `"mic"`.

### 3.4 Names

- Helper resolution env var: `SOTTOVOCE_AUDIOTAP`.
- Helper binary name: `sottovoce-audiotap` (arm64 Mach-O, ad-hoc signed).
- Rust command: `open_system_audio_settings` (no payload, `Result<(), String>`).
- No new Tauri events.

---

## 4. Work packages — 4 parallel agents, zero file overlap

### WP-A · backend-python (agent: domain-api)

**Owns:** `backend/src/sottovoce/audio/capture.py`, `backend/src/sottovoce/audio/devices.py`,
`backend/src/sottovoce/server/protocol.py`, `backend/src/sottovoce/server/ws.py`,
`backend/src/sottovoce/pipeline.py`, `backend/tests/test_audio_capture.py`,
`backend/tests/test_audio_devices.py`, `backend/tests/test_protocol.py`,
`backend/tests/test_ws_server.py`, `backend/tests/test_pipeline.py`, `docs/SPEC.md`.

1. `capture.py`: extract the existing subprocess machinery (spawn, reader thread, stderr ring,
   `_put`, `_finalize`, stop semantics) into a private base `_ProcessCapture` parametrized by
   argv (+ optional `stdin=PIPE`). `AudioCapture(ffmpeg, device_index)` keeps its exact public
   contract (SPEC §4) as a subclass supplying the ffmpeg argv. New
   `SystemAudioCapture(helper: str)` subclass: argv `[helper]`, `stdin=PIPE` (held open;
   closed in `stop()` before SIGTERM so the helper usually exits on EOF alone). No behavioral
   change to frame chunking, queue, or error surface.
2. `devices.py`: `find_audiotap() -> str | None` — `$SOTTOVOCE_AUDIOTAP` →
   `Path(sys.executable).parent / "sottovoce-audiotap"` (frozen onedir; also correct under
   `backend/dist/sottovoce/` in dev) → `shutil.which("sottovoce-audiotap")`. Plus
   `system_audio_supported() -> bool` = `platform.mac_ver()` ≥ (14, 4) AND helper resolvable
   (version check injectable for tests).
3. `protocol.py`: `StartCmd.kind: Literal["mic","device","system"]`; `_decode_start` accepts
   `{"kind":"system"}` (rejects a stray index? — ignore extra fields, consistent with current
   lenient dict reads); `hello_event(version, models_ready, state, system_audio)`.
4. `ws.py`: snapshot becomes `(state, models_ready, system_audio)`;
   `set_snapshot(state, models_ready, system_audio)`; update every call site.
5. `pipeline.py`: `_handle_start` — for `kind == "system"`: skip ffmpeg resolution entirely;
   if not `system_audio_supported()` → broadcast
   `error_event("system_audio_unavailable", "System-audio capture needs macOS 14.4+ and the bundled sottovoce-audiotap helper")`,
   stay idle, return; else `capture = self._system_capture_factory(find_audiotap())` →
   `_start_session`. New injected factories/fns (defaults = production):
   `system_capture_factory: Callable[[str], CaptureProtocol] = SystemAudioCapture`,
   `find_audiotap_fn`, `system_audio_supported_fn`. Pass the capability into
   `set_snapshot` wherever state changes.
6. `docs/SPEC.md`: add **ADR-17** (native system-audio via Core Audio taps: helper design,
   14.4 gate, TCC facts from §1, BlackHole demoted to 14.0–14.3 fallback per ADR-10), amend
   §4 (SystemAudioCapture + find_audiotap contracts, helper CLI contract §3.1 verbatim),
   §5 (three JSON lines of §3.2), §6 (settings sourceKind union, Settings/Onboarding notes,
   `open_system_audio_settings`). WP-A is the ONLY writer of SPEC.md in this effort.
7. Tests (fake-first, per repo pattern): fake `sottovoce-audiotap` script fixture (clone the
   fake-ffmpeg generator in `test_audio_capture.py`, ignoring argv; add stdin-EOF-exit
   behavior); `SystemAudioCapture` lifecycle (frames byte-exact, stop kills, stdin close,
   nonzero exit → `error` set with stderr tail); `find_audiotap` resolution order (monkeypatch
   env/executable/which); protocol round-trips for start-system + hello with `system_audio`
   + junk kind still `ProtocolError`; ws snapshot carries the new field; pipeline routes
   system → injected factory, gating failure broadcasts `system_audio_unavailable` and state
   stays idle, and mic/device paths still require ffmpeg.

**Verify:** `cd backend && .venv/bin/pytest -q && .venv/bin/ruff check src tests && .venv/bin/mypy`

### WP-B · swift helper + build/packaging (agent: implementer)

**Owns:** `native/audiotap/` (new: `main.swift` + at most 2 support files),
`Makefile`, `backend/sottovoce.spec`, `.github/workflows/ci.yml`, `NOTARIZATION.md`, `.gitignore`.

1. MANDATORY doc fetch first (cache gap): Apple tap article + `AVAudioConverter` +
   `CATapDescription` header surface; write both docs-cache summaries (§1.3).
2. Implement helper per §1.1 sequence and §3.1 contract: mono global mixdown tap →
   aggregate (default-output as main sub-device, tap list w/ drift compensation, auto-start,
   private) → `AudioDeviceCreateIOProcIDWithBlock` (non-nil queue, `.userInteractive` QoS) →
   `AVAudioConverter` to 16 kHz mono Float32 → stdout. stdin-EOF + SIGTERM teardown; teardown
   order §1.1.7; default-output-change listener → full rebuild (D7); silence watchdog;
   `--probe`; exit codes per §3.1.
3. Makefile: new target `audiotap`:
   `swiftc -O -target arm64-apple-macos14.4 native/audiotap/*.swift -o native/dist/sottovoce-audiotap`
   (frameworks: CoreAudio, AVFAudio/AVFoundation, Foundation) + `codesign --force --sign -`;
   guard on `command -v swiftc` with an actionable error (CLT required). Make `sidecar`
   depend on `audiotap`. `.gitignore`: `native/dist/`.
4. `sottovoce.spec`: append `(str(SPEC_DIR.parent / "native/dist/sottovoce-audiotap"), ".")`
   to `binaries` with a loud `SystemExit` guard if missing (mirrors the metallib guard) —
   deterministic bundles; `make sidecar` ordering makes this safe.
5. `ci.yml`: add `make audiotap` step (macos-14 runners ship swiftc) so the helper build
   can't bit-rot; unit jobs unchanged (they use the fake helper).
6. `NOTARIZATION.md`: add `sottovoce-audiotap` to the nested-binary hardened-runtime re-sign
   list (same finding as the daemon binaries: Tauri doesn't apply `--options runtime` to
   nested resources).

**Verify:** `make audiotap && file native/dist/sottovoce-audiotap` (arm64 Mach-O) ·
`make sidecar && test -x backend/dist/sottovoce/sottovoce-audiotap` ·
live smoke (manual, audio playing): `./native/dist/sottovoce-audiotap > /tmp/tap.f32 ` for ~5 s,
inspect non-zero samples at 16 kHz mono.

### WP-C · frontend TypeScript (agent: domain-frontend)

**Owns:** `frontend/src/lib/types.ts`, `frontend/src/lib/settings.ts`,
`frontend/src/components/Settings.tsx`, `frontend/src/components/Onboarding.tsx`,
`frontend/src/windows/Overlay.tsx`, `frontend/src/windows/Main.tsx`, `frontend/tests/*`.

1. `types.ts`: `StartSource` += `{ kind: "system" }`; `ErrorCode` += `"system_audio_unavailable"`;
   `HelloEvent` += `system_audio: boolean` (§3.2 verbatim).
2. `settings.ts`: `sourceKind` union += `"system"`; `normalizeSettings` accepts it (unknown →
   `"mic"` unchanged).
3. `Main.tsx`: capture `hello.system_audio` into state; pass `systemAudioOk` to Settings and
   Onboarding as props (matches the existing devices-as-props ruling).
4. `Settings.tsx`: props += `systemAudioOk: boolean`; source picker gains
   `System audio (macOS 14.4+)` — rendered but `disabled` with an explanatory hint when
   `!systemAudioOk` (discoverable, not hidden); if persisted `sourceKind === "system"` while
   unsupported, show an inline warning and treat Start routing as mic-equivalent guidance
   (backend re-validates anyway).
5. `Onboarding.tsx`: audio step reordered — primary copy: pick "System audio" in Settings on
   macOS 14.4+; macOS shows a one-time "System Audio Recording" prompt on first Start; link
   button → `invoke("open_system_audio_settings")` for the denied/no-prompt case. BlackHole
   wizard demoted under a collapsed "Fallback for macOS 14.0–14.3 (BlackHole)" section —
   wizard internals untouched.
6. `Overlay.tsx`: tray-toggle-run routing — `sourceKind === "system"` →
   `socket.send({ type: "start", source: { kind: "system" } })`; `system_audio_unavailable`
   errors already surface via the existing status-strip error path (verify a test covers it).
7. Tests (vitest): settings normalization table; Settings picker enabled/disabled/warning
   states; Overlay tray routing for system; Onboarding renders demoted-fallback layout;
   hello-with-`system_audio` dispatch through ws fixtures (update any hello fixtures — field
   is required).

**Verify:** `cd frontend && npm run test && npx tsc --noEmit && npm run lint`

### WP-D · rust/tauri shell + docs (agent: implementer)

**Owns:** `frontend/src-tauri/Info.plist`, `frontend/src-tauri/src/commands.rs`,
`frontend/src-tauri/src/lib.rs`, `README.md`, `CHANGELOG.md`.

1. `Info.plist`: add `NSAudioCaptureUsageDescription` =
   "SottoVoce captures the audio this Mac plays to generate live subtitles. Audio never leaves this Mac."
   (key verified §1.2; lands in SottoVoce.app = the TCC responsible process for the
   helper grandchild — same chain the mic grant already uses).
2. `commands.rs`: `open_system_audio_settings` mirroring `open_mic_settings` via `/usr/bin/open`.
   Pane anchor: VERIFY at implementation time — try
   `x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture`; if the
   anchor doesn't land on "Screen & System Audio Recording", fall back to the pane root
   `x-apple.systempreferences:com.apple.preference.security`. Unit-test the constant exists;
   behavior is live-run-only.
3. `lib.rs`: register the command in `generate_handler!`.
4. NO `permissions.rs` change (D6 — record the research finding in a code comment where the
   mic request is made, so nobody "fixes" the asymmetry later).
5. `README.md`: capture-sources section rewrite (System audio primary on 14.4+, BlackHole
   fallback 14.0–14.3); troubleshooting: one-time prompt, manual grant path
   (Privacy & Security → Screen & System Audio Recording → System Audio Recording Only),
   `tccutil reset SystemAudioCaptureRequests it.sottovoce.app`, ad-hoc-signing grant loss on
   rebuild. `CHANGELOG.md`: new release section (version per open decision 1).

**Verify:** `cd frontend/src-tauri && cargo clippy --all-targets -- -D warnings && cargo test && cargo fmt --check`

### Sequencing

All four packages are contract-locked by §3 and fully parallel. Only ordering constraint:
final integration (below) needs all four merged. Orchestrator applies the version bump last
(open decision 1). Commit style per SPEC §7: `feat(sysaudio): …`; squash-merge, zero-warning
lint gates (house rules).

---

## 5. Integration verification (orchestrator, after merge)

1. `make test` · `make lint` · `make grep-gate` — all green.
2. `make e2e` — MUST stay green untouched: the fixture flow uses `--wav-file`/`FileCapture`,
   which this plan does not touch; no e2e change expected. If it reddens, a contract leaked.
3. `make build` — .app + .dmg; confirm `Contents/Resources/sidecar-dist/sottovoce/sottovoce-audiotap`
   exists and `Contents/Info.plist` contains `NSAudioCaptureUsageDescription`.
4. Live checklist (cannot be automated — TCC and real taps):
   - Fresh grant: `tccutil reset SystemAudioCaptureRequests it.sottovoce.app`; launch app,
     Settings → System audio, play an Italian YouTube video, Start → expect ONE prompt
     attributed to **SottoVoce** → grant → English subtitles flow; mic stays untouched.
   - Stop/Start again in-session; quit/relaunch (no re-prompt).
   - Switch output device mid-session (headphones) → capture continues (D7 rebuild).
   - Deny path: reset, deny → expect helper exit-3 → `capture_failed` surfaced in overlay
     strip, or silence + stderr watchdog line in daemon logs; "Open settings" button lands
     on the right pane.
   - Rebuild app → grant lost (ad-hoc identity) → re-prompt appears (documented behavior).
   - macOS 14.0–14.3 machine (or faked gate): picker disabled, tray-start of persisted
     "system" returns `system_audio_unavailable`, BlackHole wizard still works.

---

## 6. Risks (ranked) & mitigations

1. **TCC prompt fails to fire for the grandchild helper** (audiotee #7 precedent on 15.6).
   Likelihood: low-medium — this exact chain already delivers mic TCC to ffmpeg (stronger
   evidence than audiotee's terminal-parent case), and Apple docs say the prompt fires on
   first tap-recording start. Mitigation: live checklist item 4a is the FIRST thing validated
   after WP-B lands (before polishing other packages); README manual-grant path always
   available. **Fallback design if it genuinely can't work**: move tap capture into the Rust
   shell process (direct app attribution — same reason `permissions.rs` exists): a `tauri`
   thread runs the identical tap sequence via `objc2`/`coreaudio-sys` and streams f32le over
   a localhost socket the daemon consumes with a `SocketCapture` (CaptureProtocol-shaped);
   helper CLI is then demoted to a dev tool. Second-tier fallback: wrap the helper in a
   minimal bundled `.app` inside Resources with its own bundle id + Info.plist and grant it
   directly. Both keep every §3 contract except the spawn mechanics — quarantined in
   `SystemAudioCapture`/WP-B.
2. **Permission denial is silent** (no public status API; denied tap may deliver zeros
   instead of erroring). Mitigation: helper silence watchdog + exit-code 3 where OSStatus
   surfaces; onboarding/README remediation; accepted residual: we cannot distinguish "denied"
   from "Mac is silent" programmatically.
3. **Default-output-device switch mid-session stalls capture.** Mitigation: D7 rebuild
   listener; live-checklist coverage; residual risk: brief gap (<1 s) during rebuild —
   acceptable for subtitles.
4. **Resampler drift/quality** (48 kHz → 16 kHz streaming). Mitigation: single persistent
   `AVAudioConverter` (never re-created per buffer), drift compensation on the sub-tap;
   validated live via ASR quality on the YouTube test.
5. **Ad-hoc signing loses the TCC grant on every rebuild** — annoying in dev, invisible to
   end users of a given build. Mitigation: documented; long-term fix is a stable Developer ID
   (already the NOTARIZATION.md story) — out of scope here.
6. **swiftc/SDK availability on build machines.** Mitigation: Makefile guard + CI build step
   (macos-14 runners have the toolchain); helper absence degrades gracefully at runtime to
   `system_audio_unavailable`, never a crash.
7. **Closed-union drift between protocol.py, SPEC §5, types.ts.** Mitigation: §3.2 is the
   single normative text; WP-A and WP-C both test against those exact strings; grep-gate +
   `tsc` catch stragglers.

---

## 7. Test strategy summary

- **Unit (offline, deterministic — the gate for merging):** fake-helper subprocess fixtures
  (backend), scripted protocol tables (both sides), rendered-state tests (frontend), constant/
  registration tests (rust). No real Core Audio anywhere in CI.
- **`make e2e`:** untouched fixture flow; green = capture-plumbing refactor (`_ProcessCapture`)
  introduced no regression in the ffmpeg/FileCapture paths.
- **Live-only (manual checklist §5.4):** TCC prompt + attribution, real tap audio, denial
  behavior, device-switch rebuild, settings-pane deep link. These CANNOT be simulated —
  schedule a live pass on the dev Mac immediately after WP-B + WP-A merge.

## 8. Rollback

Feature is purely additive behind the `"system"` source kind. Rollback = revert the squash
commits (four independent package commits + version bump). Old frontends against a new daemon:
unaffected (they never send `"system"`). New frontends against an old daemon: `"system"` start
→ `bad_command` error event — visible but harmless; settings normalization keeps `"mic"` as
universal default. No data migrations; helper binary is inert when unreferenced.
