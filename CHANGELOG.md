# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
