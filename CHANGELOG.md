# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.1] - 2026-07-15

### Fixed

- **Start/Stop buttons unresponsive after stopping a session**: session end now
  broadcasts `status: stopped` immediately when capture ends, then drains the
  remaining FINAL/REFINE backlog in the background (still bounded by
  `STOP_DRAIN_TIMEOUT_SECONDS = 30 s`). Previously the drain ran *before* the
  broadcast, holding state at "running" for up to ~17 s of queued LLM refines,
  during which every Start/Stop command was silently rejected. Refined subtitles
  for the ended session still land, trailing in after `stopped`, and a new
  session can start straight through a still-draining predecessor (the drain
  aborts on the session epoch change).
- **Silence watchdog never fired on a fully silent Mac**: the "no system audio
  flowing — check permission" warning is now driven by a dispatch timer on the
  capture ioQueue instead of the IO callback. On macOS 26 tap-fed aggregates are
  demand-clocked — total system silence delivers no callbacks at all, so the
  old callback-driven check could never fire in exactly the case it exists for.
- **System-audio probe false negatives**: `--probe` no longer reports failure
  when a healthy, fully permitted tap simply observes no IO cycle within 5 s
  (the system was silent). The verdict now keys off successful graph
  construction; an observed cycle upgrades the pass to a confirmed cycle.

## [1.1.0] - 2026-07-14

### Added

- **Native system-audio capture (macOS 14.4+)**: a new **System audio** source
  captures everything the Mac plays — meeting apps, browser, media — directly
  through macOS Core Audio process taps, with no BlackHole or virtual audio
  driver. Selectable in Settings once the app detects macOS 14.4+ and the
  bundled `sottovoce-audiotap` helper; the first Start triggers a one-time
  **"System Audio Recording"** permission prompt attributed to SottoVoce, after
  which subtitles flow while you keep hearing the audio normally. Capture keeps
  running across output-device switches (e.g. plugging in headphones).
- **`NSAudioCaptureUsageDescription`** Info.plist entry and an "Open settings"
  deep link to the Screen & System Audio Recording pane for the denied /
  missed-prompt case.

### Changed

- **BlackHole demoted to a fallback**: the BlackHole + Multi-Output Device flow
  is now the system-audio path only for macOS 14.0–14.3, where native taps are
  unavailable. Its onboarding wizard moves under a collapsed
  "Fallback for macOS 14.0–14.3" section; the manual steps are unchanged.

## [1.0.0] - 2026-07-12

Initial release.

### Added

- **Live capture**: microphone or system-audio (via BlackHole) capture on
  Apple Silicon macOS, with an in-app setup wizard for BlackHole and
  Multi-Output Device configuration.
- **Voice activity detection**: Silero VAD-driven speech segmentation with
  partial/final segment emission, force-cut handling for long monologues,
  and dedup of continued speech across force-cuts.
- **Two-tier live subtitles**: Italian speech recognition (mlx-whisper
  large-v3-turbo) feeding a fast raw translation pass (sub-1.5-second
  target latency) followed by a context- and glossary-aware refined
  translation pass that replaces the raw subtitle in place.
- **Floating overlay**: draggable, resizable, always-on-top subtitle bar
  with adjustable font size, EN-only or IT+EN dual display, and a
  click-through toggle.
- **Menu-bar (tray) app**: start/stop control, overlay and settings window
  toggles, and backend restart, without a persistent Dock presence.
- **Glossary**: user-editable never-translate terms and forced terminology,
  applied live to both translation passes.
- **Export**: session transcript export to `.txt` and `.srt`.
- **Onboarding**: guided first-run model download (~4.9 GB) with per-model
  progress, microphone permission explainer, and BlackHole/Multi-Output
  Device wizard.
- **Memory guard**: automatic degradation under memory pressure — rolling
  translation context shrinks at 8 GB RSS, and the translation model falls
  back to a smaller variant at 9 GB RSS, so the daemon never crashes under
  sustained load.
- **Packaging**: PyInstaller onedir backend bundled as a Tauri sidecar,
  producing a signed (ad-hoc) `.app` and `.dmg` for local distribution.
- **Privacy**: fully on-device processing with no telemetry or analytics;
  the only network access is the first-run model download from Hugging Face.
