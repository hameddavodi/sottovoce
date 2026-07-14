# Notarizing SottoVoce.app

`make build` produces an **ad-hoc signed** `.app`/`.dmg` (`signingIdentity: "-"`
in `tauri.conf.json`) — enough to run locally, but Gatekeeper rejects it for
anyone who downloads the DMG (quarantine flag) unless it is properly signed
with a Developer ID and notarized. This document is the exact command
sequence to do that for a release build.

## Why this isn't just `tauri build` + `notarytool submit`

Tauri's bundler signs each `externalBin` entry with the app's configured
`signingIdentity`, but — confirmed against a documented production incident
(a comparable mlx+PyInstaller+Tauri sidecar project) and an open,
unresolved Tauri issue (`tauri-apps/tauri#11992`) — it does **not** apply
`--options runtime` (hardened runtime) or `--timestamp` to sidecar binaries,
and it does not re-sign the many `.dylib`/`.so` files inside the PyInstaller
onedir tree that ships as a `bundle.resources` entry
(`backend/dist/sottovoce/` → `Contents/Resources/sidecar-dist/sottovoce/`,
ADR-6). Every one of those nested Mach-O files is therefore either unsigned
or signed without hardened runtime + a secure timestamp.

macOS 14 tolerates that gap. **macOS 15 (Sequoia) and later do not**:
`spctl -a -t open` on Sequoia additionally requires hardened runtime and a
secure timestamp on every *nested* Mach-O, not just the top-level app
binary — so a build that passes Gatekeeper on macOS 14 can fail outright on
15+ with "the signature of the binary is invalid" or "unnotarized
developer" errors, even after a successful `notarytool submit --wait`.

The fix: **explicitly re-sign every nested binary yourself**, after
PyInstaller and the Tauri bundler have both run, before notarizing.

## Prerequisites

1. A **Developer ID Application** certificate installed in your login
   Keychain (`Keychain Access.app` → check under "My Certificates"; the
   common name looks like `Developer ID Application: YOUR NAME (TEAMID)`).
   Ad-hoc signing (`signingIdentity: "-"`) is not compatible with
   notarization — you need a real cert for everything below.
2. A stored `notarytool` credentials profile, created once:
   ```sh
   xcrun notarytool store-credentials "sottovoce-notary" \
     --apple-id "you@example.com" \
     --team-id "TEAMID" \
     --password "app-specific-password"
   ```
   (Generate the app-specific password at appleid.apple.com → Sign-In and
   Security → App-Specific Passwords. Alternatively use an App Store Connect
   API key: `--key path/to/AuthKey.p8 --key-id KEYID --issuer ISSUERID`.)
3. Confirm your identity string and find it exactly as Keychain has it:
   ```sh
   security find-identity -v -p codesigning
   ```

Set these once per session:

```sh
export IDENTITY="Developer ID Application: YOUR NAME (TEAMID)"
export PROFILE="sottovoce-notary"
export APP="frontend/src-tauri/target/release/bundle/macos/SottoVoce.app"
```

## 1. Build

```sh
make build
```

Produces `$APP` and a `.dmg` under
`frontend/src-tauri/target/release/bundle/{macos,dmg}/`, both ad-hoc signed.

## 2. Re-sign every nested binary and dylib inside the sidecar

The PyInstaller onedir tree (`Contents/Resources/sidecar-dist/sottovoce/`)
contains dozens of `.dylib`/`.so` files (mlx's Metal kernels, onnxruntime's
native extension, tokenizers' Rust extension, the `sottovoce` executable
itself, the `sottovoce-audiotap` system-audio capture helper) plus the thin
shell-launcher binary Tauri installed from
`externalBin` (`Contents/MacOS/sottovoce-daemon-aarch64-apple-darwin`-derived
entry). None of these get hardened runtime or a timestamp from the Tauri
bundler — sign them explicitly, innermost first:

```sh
# Every .dylib / .so anywhere under Contents (covers the sidecar's onedir
# tree and any other nested native library) -- innermost files first so a
# later `codesign --deep` on the app doesn't fight with these signatures.
find "$APP/Contents" -type f \( -name "*.dylib" -o -name "*.so" \) -print0 \
  | xargs -0 -I{} codesign --force --timestamp --options runtime \
      --sign "$IDENTITY" {}

# The sidecar's own executable inside the onedir tree.
codesign --force --timestamp --options runtime \
  --sign "$IDENTITY" \
  "$APP/Contents/Resources/sidecar-dist/sottovoce/sottovoce"

# The native system-audio capture helper (Core Audio process tap) bundled
# alongside the daemon in the same onedir tree (sottovoce.spec `binaries`
# entry). Same gap as the daemon: Tauri doesn't apply hardened runtime + a
# timestamp to this nested resource, so re-sign it explicitly. NB: the TCC
# system-audio grant is keyed off this signing identity -- a stable Developer
# ID here is also what keeps the grant from resetting on every rebuild.
codesign --force --timestamp --options runtime \
  --sign "$IDENTITY" \
  "$APP/Contents/Resources/sidecar-dist/sottovoce/sottovoce-audiotap"

# The externalBin shell-launcher binary (invoked by Tauri as "sottovoce-daemon").
codesign --force --timestamp --options runtime \
  --sign "$IDENTITY" \
  "$APP/Contents/MacOS/sottovoce-daemon"
```

Diagnostic check — confirm hardened runtime + a timestamp actually landed
on the sidecar binary (absence of either means it's still under-signed
relative to the outer app and will fail Sequoia's audit):

```sh
codesign -dv --verbose=4 "$APP/Contents/Resources/sidecar-dist/sottovoce/sottovoce"
# look for: flags=0x10000(runtime)   and a   Timestamp=...   line
```

## 3. Re-sign the app itself

Re-sign the outer `.app` last, so its signature covers the already-signed
nested content (`--deep` is deliberately *not* used here — it silently
re-signs nested items with the outer identity's defaults, undoing the
hardened-runtime pass above; every nested item was already signed
individually in step 2):

```sh
codesign --force --timestamp --options runtime \
  --sign "$IDENTITY" \
  "$APP"

# Verify the whole tree is consistent and strictly valid.
codesign --verify --strict --verbose=2 "$APP"
```

If your build needs entitlements (e.g. for a future capability that
requires them — none of SottoVoce's current features do, since it has no
sandbox, no JIT, no debugger attach), add
`--entitlements path/to/entitlements.plist` to this command and to
`macOS.entitlements` in `tauri.conf.json`.

## 4. Notarize

```sh
ditto -c -k --keepParent "$APP" /tmp/SottoVoce.zip

xcrun notarytool submit /tmp/SottoVoce.zip \
  --keychain-profile "$PROFILE" \
  --wait

# If notarization fails, get the detailed log:
#   xcrun notarytool log <submission-id> --keychain-profile "$PROFILE"

xcrun stapler staple "$APP"
```

`--wait` blocks until Apple's notarization service returns a result
(usually a few minutes). Staple the ticket to the `.app` so Gatekeeper can
verify it offline afterwards.

## 5. Re-build (or re-staple) the DMG

The `.dmg` produced by `make build` in step 1 wraps the pre-notarization
`.app`. Rebuild the DMG from the now-notarized, stapled `.app` (or staple
the DMG itself if you'd rather not regenerate it):

```sh
xcrun stapler staple frontend/src-tauri/target/release/bundle/dmg/*.dmg
```

## 6. Verify

```sh
spctl -a -vvv -t open "$APP"
# expect: accepted, source=Notarized Developer ID

spctl -a -vvv -t open --context context:primary-signature \
  frontend/src-tauri/target/release/bundle/dmg/*.dmg
```

Both should report `accepted`. If either reports a rejected/nested-signature
error, re-check step 2 — a Gatekeeper rejection specifically on macOS 15+
while the same build passes on macOS 14 is the signature of a nested
sidecar binary that didn't get hardened runtime + a timestamp.

## TCC (microphone permission) note

Ad-hoc-signed builds have no stable Team ID, so macOS treats every new
ad-hoc build as a different app for TCC purposes — the microphone
permission grant resets on every rebuild. A real Developer ID Application
certificate (this whole document) is what keeps the microphone grant stable
across app updates once you're shipping outside of local development.
