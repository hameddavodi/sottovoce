# SottoVoce build orchestration (SPEC §8 WP11).
#
# macOS/zsh-safe, POSIX+make only. Each recipe line is its own shell
# invocation (standard make behavior) -- `cd DIR && cmd` keeps `cd` and the
# command it gates on the same line wherever a target needs a working
# directory other than the repo root.

SHELL := /bin/sh

VENV := backend/.venv
VENV_PY := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip

GREP_PATHS := backend/src frontend/src frontend/src-tauri/src scripts

.PHONY: setup fixture test lint audiotap sidecar build e2e dev grep-gate

## setup: create/refresh the backend venv, install deps + assets, install
## frontend node_modules. Idempotent -- safe to re-run.
setup:
	@command -v brew >/dev/null 2>&1 || { \
		echo "setup: Homebrew not found. Install it from https://brew.sh" >&2; \
		exit 1; \
	}
	@if [ -n "$$SOTTOVOCE_FFMPEG" ] && [ -x "$$SOTTOVOCE_FFMPEG" ]; then \
		echo "setup: using \$$SOTTOVOCE_FFMPEG=$$SOTTOVOCE_FFMPEG"; \
	elif [ -x /opt/homebrew/bin/ffmpeg ] || command -v ffmpeg >/dev/null 2>&1; then \
		echo "setup: ffmpeg already available"; \
	else \
		echo "setup: ffmpeg not found -- installing via Homebrew (ADR-9)"; \
		brew install ffmpeg; \
	fi
	python3.12 -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -e "backend[dev]"
	$(VENV_PIP) install --no-deps mlx-whisper==0.4.3
	$(VENV_PY) scripts/fetch_assets.py
	cd frontend && npm install

## fixture: (re)synthesize fixtures/italian_30s.wav unconditionally (ADR-11).
fixture:
	./scripts/make_fixture.sh

# File-based rule (distinct from the `fixture` phony target above): used as
# a prerequisite by `e2e` so the fixture is generated only when it doesn't
# already exist, instead of regenerating on every e2e run.
fixtures/italian_30s.wav:
	./scripts/make_fixture.sh

# bundle.resources in tauri.conf.json points at backend/dist/sottovoce/
# (populated for real by the `sidecar` target below). tauri-build's
# build.rs validates that this path exists on every `cargo build`/`cargo
# test`/`cargo check` -- not only when actually bundling -- so any target
# that invokes cargo needs at least an empty placeholder directory to avoid
# hard-failing before `sidecar`/`build` has run for the first time.
backend/dist/sottovoce:
	mkdir -p backend/dist/sottovoce

## test: backend pytest + frontend vitest + cargo test.
test: backend/dist/sottovoce
	cd backend && .venv/bin/pytest -q
	cd frontend && npm run test
	cd frontend/src-tauri && cargo test

## lint: ruff + mypy --strict (backend + scripts) + eslint + tsc --noEmit +
## cargo clippy -D warnings + cargo fmt --check.
lint: backend/dist/sottovoce
	$(VENV)/bin/ruff check backend/src backend/tests scripts
	cd backend && .venv/bin/mypy
	MYPYPATH=backend/src $(VENV)/bin/mypy --strict scripts/e2e_smoke.py
	cd frontend && npm run lint
	cd frontend && npx tsc --noEmit
	cd frontend/src-tauri && cargo clippy --all-targets -- -D warnings
	cd frontend/src-tauri && cargo fmt --check

## audiotap: build the native system-audio capture helper (Core Audio process
## tap, plan WP-B) with swiftc -> native/dist/sottovoce-audiotap, ad-hoc
## signed (matches the app's signingIdentity "-"; ad-hoc is enough to exercise
## the TCC prompt, though grants reset on rebuild -- see NOTARIZATION.md).
## Requires the Command Line Tools (swiftc); guarded with an actionable error
## so a machine without the toolchain fails clearly rather than cryptically.
## Deployment target arm64-apple-macos14.4: the tap API's TCC category is 14.4+.
audiotap:
	@command -v swiftc >/dev/null 2>&1 || { \
		echo "audiotap: swiftc not found -- install the Xcode Command Line Tools (xcode-select --install)" >&2; \
		exit 1; \
	}
	mkdir -p native/dist
	swiftc -O -target arm64-apple-macos14.4 \
		-framework CoreAudio -framework AVFoundation -framework Foundation \
		native/audiotap/main.swift \
		native/audiotap/SystemAudioCapture.swift \
		native/audiotap/AudioConverterSink.swift \
		-o native/dist/sottovoce-audiotap
	codesign --force --sign - native/dist/sottovoce-audiotap

## sidecar: PyInstaller onedir build -> backend/dist/sottovoce/sottovoce
## (the exact path the committed launcher script expects, ADR-6). Depends on
## `audiotap` so sottovoce.spec's binaries guard always finds the freshly
## built helper (WP-B) to bundle next to the daemon.
sidecar: audiotap
	$(VENV)/bin/pyinstaller backend/sottovoce.spec --noconfirm \
		--distpath backend/dist --workpath backend/build
	# PyInstaller 6.x routes `binaries` (dest ".") into the onedir's `_internal`
	# contents directory, but find_audiotap() resolves the helper next to
	# sys.executable -- i.e. the onedir ROOT beside the `sottovoce` launcher
	# (frozen: Path(sys.executable).parent). Relocate it there so the
	# sys.executable-relative contract holds in dev and in the bundled app
	# (Contents/Resources/sidecar-dist/sottovoce/sottovoce-audiotap).
	mv -f backend/dist/sottovoce/_internal/sottovoce-audiotap \
		backend/dist/sottovoce/sottovoce-audiotap

## build: sidecar must exist before the Tauri bundler runs -- it validates
## bundle.resources' source path at build.rs time (see the
## backend/dist/sottovoce rule above), and the launcher script needs the
## real onedir tree, not just the placeholder, to produce a working app.
## The .app comes from the Tauri bundler; the .dmg from scripts/build_dmg.sh
## (the bundler's AppleScript-styled DMG needs an interactive Finder and
## flakes headless with "Resource busy" at unmount -- see that script).
build: sidecar
	cd frontend && npx tauri build --bundles app
	scripts/build_dmg.sh

## e2e: full real pipeline against the venv (no sidecar build needed --
## faster iteration than through the packaged binary).
e2e: fixtures/italian_30s.wav
	$(VENV_PY) scripts/e2e_smoke.py

## dev: run the Tauri app in dev mode (spawns the sidecar from
## backend/dist via the launcher's dev fallback path, or run `make sidecar`
## first if backend/dist/sottovoce/sottovoce doesn't exist yet).
dev:
	cd frontend && npx tauri dev

## grep-gate: §7 forbidden-pattern scan over shipped code only (test
## directories are never part of GREP_PATHS to begin with).
##
## Two patterns need narrowing beyond a literal substring match or they
## flag legitimate code, not placeholders:
##   - "placeholder" also spells the real, standard HTML/JSX input
##     attribute (`placeholder="..."`) -- excluded only when immediately
##     followed by `=`/`:`/`?:`, i.e. used as an attribute/prop, not prose.
##   - "pass" is also legitimate Python control flow (e.g. `except
##     Foo: pass` falling through to real handling below it) -- only a
##     `pass` that is the ENTIRE body of a `def`/`class` (a real stub) is
##     forbidden, checked by looking at the preceding non-blank line.
grep-gate:
	@fail=0; \
	hits="$$(grep -rnE 'TODO|FIXME|XXX|NotImplementedError|unimplemented!|todo!' $(GREP_PATHS) 2>/dev/null || true)"; \
	if [ -n "$$hits" ]; then echo "$$hits"; fail=1; fi; \
	hits="$$(grep -rniE 'placeholder|not implemented|mock' $(GREP_PATHS) 2>/dev/null | grep -viE 'placeholder[=:?]' || true)"; \
	if [ -n "$$hits" ]; then echo "$$hits"; fail=1; fi; \
	pyfiles="$$(find $(GREP_PATHS) -name '*.py' 2>/dev/null)"; \
	if [ -n "$$pyfiles" ]; then \
		hits="$$(awk ' \
			function is_stub_header(line) { return (line ~ /^[ \t]*(def|class)[ \t].*:[ \t]*$$/) } \
			FNR == 1 { prev = "" } \
			/^[ \t]*pass[ \t]*$$/ { if (is_stub_header(prev)) print FILENAME ":" FNR ": " $$0 } \
			!/^[ \t]*$$/ { prev = $$0 } \
		' $$pyfiles 2>/dev/null || true)"; \
		if [ -n "$$hits" ]; then echo "$$hits"; fail=1; fi; \
	fi; \
	if [ "$$fail" = "1" ]; then \
		echo "grep-gate: forbidden pattern(s) found" >&2; \
		exit 1; \
	fi; \
	echo "grep-gate: clean"
