// sottovoce-audiotap — entry point, process lifecycle, exit-code contract.
//
// This CLI captures everything the Mac plays via a Core Audio process tap and
// streams it as raw f32le / 16 kHz / mono to stdout. It is a drop-in ffmpeg
// replacement for SottoVoce's capture layer (SPEC WP-B / plan §3.1): the daemon
// spawns it, holds its stdin open, and reads PCM off its stdout unchanged.
//
// Design rulings encoded here (plan §1.1 / §3.1 — web-verified, not re-derived):
//   * stdout carries ONLY raw PCM. Every diagnostic goes to stderr with the
//     "audiotap: " prefix (see logErr). Nothing else may touch fd 1.
//   * Three independent shutdown triggers, all → clean teardown → exit 0:
//       - stdin EOF (parent died / closed the pipe: parent-death safety),
//       - SIGTERM / SIGINT (daemon asked us to stop),
//       - EPIPE on write (reader end closed): SIGPIPE is ignored so write()
//         surfaces EPIPE instead of killing us before we can teardown.
//   * Exit codes (plan §3.1): 0 clean · 2 macOS < 14.4 · 3 tap/aggregate
//     create-or-start failed (incl. permission denial surfacing as OSStatus)
//     · 4 converter/format setup failed.
//   * --probe: build the tap+aggregate, confirm ONE IO cycle within 5 s, tear
//     down, exit 0; any failure → exit 3. No PCM is emitted in probe mode.
//
// The heavy lifting lives in SystemAudioCapture (Core Audio graph) and
// AudioConverterSink (resample + stdout + silence watchdog). This file owns
// only argument parsing, the OS gate, signal/stdin plumbing, and exit codes.

import Foundation

/// Process exit codes — the daemon distinguishes precondition failures
/// (actionable in the UI) from runtime death by these values (plan §3.1).
enum ExitCode: Int32 {
    case clean = 0
    case osTooOld = 2
    case tapSetupFailed = 3
    case converterSetupFailed = 4
}

/// The single sanctioned path to stderr. Prepends the "audiotap: " prefix the
/// parent greps for; never writes to stdout (reserved for PCM).
func logErr(_ message: String) {
    FileHandle.standardError.write(Data(("audiotap: " + message + "\n").utf8))
}

/// Opt-in verbose diagnostics (set AUDIOTAP_DEBUG=1). Off by default so normal
/// runs keep stderr to one-line contract diagnostics; on, it reports the tap
/// format and periodic in/out frame accounting — the live-debug hook the plan's
/// §5 manual checklist needs. Never touches stdout.
let debugEnabled = ProcessInfo.processInfo.environment["AUDIOTAP_DEBUG"] != nil
func logDebug(_ message: @autoclosure () -> String) {
    if debugEnabled { logErr("[debug] " + message()) }
}

/// Render an OSStatus as a four-char-code where printable (Core Audio errors
/// are usually FourCCs, e.g. 'who?'), else decimal — for readable diagnostics.
func osStatusString(_ status: OSStatus) -> String {
    let value = UInt32(bitPattern: status)
    let bytes = [
        UInt8((value >> 24) & 0xff),
        UInt8((value >> 16) & 0xff),
        UInt8((value >> 8) & 0xff),
        UInt8(value & 0xff),
    ]
    if bytes.allSatisfy({ $0 >= 0x20 && $0 < 0x7f }),
       let fourCC = String(bytes: bytes, encoding: .ascii) {
        return "'\(fourCC)' (\(status))"
    }
    return "\(status)"
}

// --- CLI ---------------------------------------------------------------------

let probeMode = CommandLine.arguments.contains("--probe")

// OS gate. The tap API family is macOS 14.2+, but correct TCC categorization
// ("System Audio Recording Only") is 14.4+ — SottoVoce gates on 14.4 (plan
// §1.1). Below that, exit 2 so the daemon reports system_audio_unavailable.
if !ProcessInfo.processInfo.isOperatingSystemAtLeast(
    OperatingSystemVersion(majorVersion: 14, minorVersion: 4, patchVersion: 0)) {
    logErr("system audio capture requires macOS 14.4 or later")
    exit(ExitCode.osTooOld.rawValue)
}

let capture = SystemAudioCapture(probeMode: probeMode)

// Never let a broken pipe raise SIGPIPE — we want write() to return EPIPE so
// the sink can trigger a clean exit-0 teardown (parent-death safety).
signal(SIGPIPE, SIG_IGN)

if probeMode {
    exit(capture.runProbe())
}

// --- stream mode -------------------------------------------------------------

// Route SIGTERM/SIGINT through GCD sources (default disposition ignored first,
// as the dispatch-source idiom requires) so the handler runs on a normal queue
// and can perform the ordered Core Audio teardown before exiting.
signal(SIGTERM, SIG_IGN)
signal(SIGINT, SIG_IGN)
let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
sigTermSource.setEventHandler { capture.requestShutdown(exitCode: ExitCode.clean.rawValue) }
sigTermSource.resume()
let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigIntSource.setEventHandler { capture.requestShutdown(exitCode: ExitCode.clean.rawValue) }
sigIntSource.resume()

// stdin EOF watcher. The daemon holds our stdin open and never writes; a read
// of 0 bytes means the parent closed it (or died) → clean stop. A blocking
// read on a dedicated thread is the simplest robust form (parent writes
// nothing, so it just parks until EOF).
let stdinThread = Thread {
    let fd = FileHandle.standardInput.fileDescriptor
    var buffer = [UInt8](repeating: 0, count: 256)
    while true {
        let count = read(fd, &buffer, buffer.count)
        if count == 0 {  // EOF
            capture.requestShutdown(exitCode: ExitCode.clean.rawValue)
            return
        }
        if count < 0 {
            if errno == EINTR { continue }
            // Unexpected read error on stdin — treat as parent gone.
            capture.requestShutdown(exitCode: ExitCode.clean.rawValue)
            return
        }
        // Parent never sends data; discard anything and keep waiting for EOF.
    }
}
stdinThread.start()

do {
    try capture.start()
} catch let error as CaptureError {
    logErr(error.description)
    exit(error.exitCode)
} catch {
    logErr("unexpected startup error: \(error)")
    exit(ExitCode.tapSetupFailed.rawValue)
}

// Park the main thread on the GCD main queue so the signal sources and the
// default-output-device listener fire. Shutdown paths call exit() directly.
dispatchMain()
