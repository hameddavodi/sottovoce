// AudioConverterSink — resample the tap's Float32 stream to the wire format
// and write it to stdout, with a silence watchdog.
//
// The tap delivers Float32 at the output device's rate (typically 48 kHz),
// mono because we asked for a mono mixdown. The daemon's reader expects the
// exact ffmpeg contract: continuous raw f32le, 16 kHz, mono, no framing. There
// is no way to ask the tap for 16 kHz, so we run ONE persistent AVAudioConverter
// (plan §1.3): a single converter reused across every IO callback preserves the
// resampler filter state — re-creating it per buffer would audibly alias.
//
// Design rulings:
//   * The incoming AudioBufferList is wrapped with AVAudioPCMBuffer(...,
//     bufferListNoCopy:) — no copy on the realtime path.
//   * convert(to:error:withInputFrom:) is used (not convert(to:from:), which
//     does not support sample-rate conversion): the input block hands the
//     converter one buffer, then reports .noDataNow so it emits what it can.
//     Both .haveData and .inputRanDry yield valid frames → we write frameLength.
//   * Output is written with raw write(2) to STDOUT_FILENO — unbuffered, so
//     each converted chunk reaches the parent immediately (≤ IO-cadence, well
//     under the 100 ms budget). Nothing else writes to stdout. A short write or
//     EINTR is retried; EPIPE (reader closed) → onBrokenPipe → clean shutdown.
//   * Silence watchdog (plan §3.1): ≥ 10 s without a non-zero sample emits ONE
//     stderr warning and never again; it NEVER exits (real silence is
//     legitimate — a denied tap and a quiet Mac are indistinguishable without
//     a private API). It runs on a dispatch TIMER (on the same ioQueue that
//     delivers callbacks, so no locking) rather than inside the IO callback:
//     tap-fed aggregates are demand-clocked on macOS 26 — total system silence
//     means NO callbacks at all, so a callback-driven check would never fire
//     in exactly the situation the watchdog exists for.
//
// process() is called only from the capture engine's ioQueue; the watchdog
// timer is scheduled on that same queue — all state is queue-confined.

import AVFoundation
import Foundation

final class AudioConverterSink {
    enum SinkError: Error {
        case outputFormatCreation
        case converterCreation
    }

    private let inputFormat: AVAudioFormat
    private let outputFormat: AVAudioFormat
    private let converter: AVAudioConverter
    private let emitOutput: Bool
    private let sampleRateRatio: Double

    /// Invoked when stdout's reader has gone away (EPIPE). Set by the engine to
    /// its clean-shutdown path; capture is parent-death safety, not an error.
    var onBrokenPipe: (() -> Void)?

    // Silence watchdog state (confined to the ioQueue).
    private var lastNonSilentUptime: TimeInterval
    private var silenceWarned = false
    private let silenceThreshold: TimeInterval = 10
    private var watchdogTimer: DispatchSourceTimer?

    init(inputFormat: AVAudioFormat, emitOutput: Bool) throws {
        self.inputFormat = inputFormat
        self.emitOutput = emitOutput

        guard let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false) else {
            throw SinkError.outputFormatCreation
        }
        self.outputFormat = outputFormat

        guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            throw SinkError.converterCreation
        }
        self.converter = converter
        self.sampleRateRatio = outputFormat.sampleRate / inputFormat.sampleRate
        self.lastNonSilentUptime = ProcessInfo.processInfo.systemUptime
    }

    deinit {
        watchdogTimer?.cancel()
    }

    /// Start the silence watchdog on `queue` — MUST be the same queue that
    /// delivers `process()` calls (the engine's ioQueue), which is what makes
    /// the unlocked shared state safe.
    func startWatchdog(on queue: DispatchQueue) {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + 2, repeating: 2)
        timer.setEventHandler { [weak self] in
            guard let self, !self.silenceWarned else { return }
            let now = ProcessInfo.processInfo.systemUptime
            if now - self.lastNonSilentUptime >= self.silenceThreshold {
                logErr("no system audio flowing — check System Audio Recording permission")
                self.silenceWarned = true
            }
        }
        timer.resume()
        watchdogTimer = timer
    }

    /// Convert one IO callback's worth of audio and emit it. No-ops on empty or
    /// unwrappable buffers (occasional zero-length callbacks are normal).
    func process(_ inInputData: UnsafePointer<AudioBufferList>) {
        guard let inputBuffer = AVAudioPCMBuffer(
            pcmFormat: inputFormat, bufferListNoCopy: inInputData, deallocator: nil) else {
            return
        }
        let inputFrames = inputBuffer.frameLength
        guard inputFrames > 0 else { return }

        let capacity = AVAudioFrameCount(Double(inputFrames) * sampleRateRatio) + 16
        guard let outputBuffer = AVAudioPCMBuffer(
            pcmFormat: outputFormat, frameCapacity: capacity) else {
            return
        }

        var supplied = false
        var conversionError: NSError?
        let status = converter.convert(to: outputBuffer, error: &conversionError) { _, statusPtr in
            if supplied {
                statusPtr.pointee = .noDataNow
                return nil
            }
            supplied = true
            statusPtr.pointee = .haveData
            return inputBuffer
        }

        if status == .error {
            if let conversionError {
                logErr("conversion error: \(conversionError.localizedDescription)")
            }
            return
        }

        let produced = Int(outputBuffer.frameLength)
        guard produced > 0, let channel = outputBuffer.floatChannelData?[0] else { return }

        updateSilenceWatchdog(samples: channel, count: produced)

        if emitOutput {
            writeSamples(channel, count: produced)
        }
    }

    // MARK: - stdout

    private func writeSamples(_ samples: UnsafePointer<Float>, count: Int) {
        let byteCount = count * MemoryLayout<Float>.size
        let raw = UnsafeRawPointer(samples)
        var offset = 0
        while offset < byteCount {
            let written = write(STDOUT_FILENO, raw + offset, byteCount - offset)
            if written > 0 {
                offset += written
                continue
            }
            if written < 0 && errno == EINTR {
                continue
            }
            // EPIPE or another fatal write error: the reader is gone. Trigger a
            // clean shutdown (parent-death safety) and stop writing.
            onBrokenPipe?()
            return
        }
    }

    // MARK: - Silence watchdog

    /// Record signal presence; the timer in startWatchdog() does the warning.
    private func updateSilenceWatchdog(samples: UnsafePointer<Float>, count: Int) {
        for index in 0..<count where samples[index] != 0 {
            lastNonSilentUptime = ProcessInfo.processInfo.systemUptime
            return
        }
    }
}
