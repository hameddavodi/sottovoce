#!/bin/bash
# Deterministic DMG builder (no Finder/AppleScript styling).
#
# Tauri's bundle_dmg.sh mounts the image and drives Finder via AppleScript to
# style it; on busy hosts Spotlight keeps the volume open and `hdiutil detach`
# fails with "Resource busy". This script builds an equivalent drag-to-install
# DMG (app + /Applications symlink) purely with hdiutil, which never mounts
# the image interactively. Output path matches the Tauri bundler's.
set -euo pipefail

cd "$(dirname "$0")/.."

APP="frontend/src-tauri/target/release/bundle/macos/SottoVoce.app"
VERSION=$(python3 -c "import json; print(json.load(open('frontend/src-tauri/tauri.conf.json'))['version'])")
OUT_DIR="frontend/src-tauri/target/release/bundle/dmg"
OUT="${OUT_DIR}/SottoVoce_${VERSION}_aarch64.dmg"

if [[ ! -d "$APP" ]]; then
    echo "error: $APP not found — run 'make build' (tauri app bundle) first" >&2
    exit 1
fi

STAGING=$(mktemp -d)
trap 'rm -rf "$STAGING"' EXIT

cp -R "$APP" "$STAGING/"
ln -s /Applications "$STAGING/Applications"

mkdir -p "$OUT_DIR"
rm -f "$OUT"
hdiutil create -volname "SottoVoce" -srcfolder "$STAGING" -ov -format UDZO "$OUT" >/dev/null
hdiutil verify "$OUT" >/dev/null

echo "built: $OUT ($(du -h "$OUT" | cut -f1 | tr -d ' '))"
