// SystemAudioCapture — the Core Audio process-tap graph.
//
// Builds and owns the object graph that turns "everything the Mac plays" into
// a stream of Float32 buffers, following the web-verified sequence in plan
// §1.1 (do not re-derive from memory — the pitfalls below are field-proven):
//
//   1. CATapDescription — a GLOBAL MONO MIXDOWN tap. The convenience init
//      `init(monoGlobalTapButExcludeProcesses: [])` sets mono + mixdown +
//      exclusive-over-empty (= tap every process) in one shot. `isExclusive`
//      is DIRECTIONAL, not a lock — flipping it post-init silently inverts
//      include/exclude, so we never touch it.
//   2. AudioHardwareCreateProcessTap → tap AudioObjectID.
//   3. Read the tap UID (kAudioTapPropertyUID) and stream format
//      (kAudioTapPropertyFormat, an ASBD at the output device's rate).
//   4. AudioHardwareCreateAggregateDevice with the REAL default-output device
//      as BOTH main sub-device and sole sub-device, plus the tap as a sub-tap
//      with drift compensation. PITFALL: a tap-as-main / empty sub-device list
//      silently yields ZERO samples — the aggregate clocks off the output dev.
//   5. AudioDeviceCreateIOProcIDWithBlock on the AGGREGATE with a NON-NIL
//      dispatch queue (nil queue silently fails to register), then
//      AudioDeviceStart. (AVAudioEngine is a verified dead end — it keeps
//      reading the default input; we use the raw IOProc.)
//   6. Teardown order MATTERS: Stop → DestroyIOProcID → DestroyAggregate →
//      DestroyProcessTap. Tap+aggregate are one unit, always rebuilt together.
//
// Default-output-device changes (headphones plugged in mid-meeting) trigger a
// FULL tap+aggregate rebuild via a HAL property listener (plan D7).
//
// Threading: all graph lifecycle (build/teardown/rebuild/shutdown) is
// serialized on `controlQueue`; the IOProc runs on `ioQueue` (.userInteractive)
// and only touches `sink`. AudioDeviceStop quiesces IO callbacks before the
// sink is torn down, so the two queues never race on `sink`.

import AVFoundation
import CoreAudio
import Foundation

/// Setup failures, tagged with the exit code the daemon expects (plan §3.1).
/// Everything except converter/format setup maps to exit 3.
enum CaptureError: Error, CustomStringConvertible {
    case noDefaultOutputDevice(OSStatus)
    case tapCreateFailed(OSStatus)
    case tapUIDReadFailed(OSStatus)
    case tapFormatReadFailed(OSStatus)
    case outputDeviceUIDReadFailed(OSStatus)
    case aggregateCreateFailed(OSStatus)
    case ioProcCreateFailed(OSStatus)
    case deviceStartFailed(OSStatus)
    case converterSetupFailed(String)

    var exitCode: Int32 {
        switch self {
        case .converterSetupFailed:
            return ExitCode.converterSetupFailed.rawValue
        default:
            return ExitCode.tapSetupFailed.rawValue
        }
    }

    var description: String {
        switch self {
        case .noDefaultOutputDevice(let s):
            return "no default output device: \(osStatusString(s))"
        case .tapCreateFailed(let s):
            return "AudioHardwareCreateProcessTap failed: \(osStatusString(s))"
        case .tapUIDReadFailed(let s):
            return "reading tap UID failed: \(osStatusString(s))"
        case .tapFormatReadFailed(let s):
            return "reading tap format failed: \(osStatusString(s))"
        case .outputDeviceUIDReadFailed(let s):
            return "reading output device UID failed: \(osStatusString(s))"
        case .aggregateCreateFailed(let s):
            return "AudioHardwareCreateAggregateDevice failed: \(osStatusString(s))"
        case .ioProcCreateFailed(let s):
            return "AudioDeviceCreateIOProcIDWithBlock failed: \(osStatusString(s))"
        case .deviceStartFailed(let s):
            return "AudioDeviceStart failed (permission denied surfaces here): \(osStatusString(s))"
        case .converterSetupFailed(let m):
            return "converter setup failed: \(m)"
        }
    }
}

final class SystemAudioCapture {
    private let probeMode: Bool
    private let controlQueue = DispatchQueue(label: "it.sottovoce.audiotap.control")
    private let ioQueue = DispatchQueue(label: "it.sottovoce.audiotap.io", qos: .userInteractive)

    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private var sink: AudioConverterSink?

    private var listenerInstalled = false
    private var listenerBlock: AudioObjectPropertyListenerBlock?
    private var defaultOutputAddress = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)

    private var didShutdown = false

    // Signalled by the first IO callback — used by --probe to confirm one cycle.
    private let firstCallback = DispatchSemaphore(value: 0)
    private var firstCallbackSignaled = false

    init(probeMode: Bool) {
        self.probeMode = probeMode
    }

    // MARK: - Public lifecycle (stream mode)

    /// Build the graph and start capture, then install the device-change
    /// listener. Throws a CaptureError whose exitCode the caller maps to exit().
    func start() throws {
        try controlQueue.sync {
            try buildGraph()
            installDefaultOutputListener()
        }
    }

    /// Idempotent, thread-safe shutdown. Serialized on controlQueue so the
    /// ordered teardown runs exactly once regardless of which trigger fired
    /// (signal / stdin EOF / broken pipe). Calls exit() and never returns.
    func requestShutdown(exitCode: Int32) {
        controlQueue.async { [self] in
            if didShutdown { return }
            didShutdown = true
            removeDefaultOutputListener()
            teardownGraph()
            exit(exitCode)
        }
    }

    // MARK: - Probe mode

    /// Build the graph, wait up to 5 s for the first IO callback, tear down.
    ///
    /// Field finding (macOS 26, reproducible): tap-fed aggregates are
    /// DEMAND-CLOCKED — coreaudiod runs IO cycles only while some process is
    /// actually rendering audio to the output device. On a silent Mac a
    /// perfectly healthy, fully permitted tap gets ZERO callbacks, so "no
    /// callback" cannot distinguish broken/denied from merely-silent (the same
    /// ambiguity plan risk #2 already accepts for the watchdog). Probe verdict
    /// therefore keys off graph construction: create+start succeeded → exit 0
    /// (with a stderr note when no cycle was observed); create/start failure →
    /// exit 3. A callback within 5 s upgrades the pass to a confirmed cycle.
    func runProbe() -> Int32 {
        do {
            try controlQueue.sync { try buildGraph() }
        } catch let error as CaptureError {
            logErr(error.description)
            controlQueue.sync { teardownGraph() }
            return ExitCode.tapSetupFailed.rawValue
        } catch {
            logErr("unexpected error: \(error)")
            controlQueue.sync { teardownGraph() }
            return ExitCode.tapSetupFailed.rawValue
        }

        let result = firstCallback.wait(timeout: .now() + 5)
        controlQueue.sync { teardownGraph() }

        if result == .timedOut {
            logErr("probe ok: tap+aggregate started, but no IO cycle in 5s — "
                + "the system is silent (taps only clock while audio plays) or permission is missing")
        } else {
            logErr("probe ok: tap+aggregate started, IO cycle confirmed")
        }
        return ExitCode.clean.rawValue
    }

    // MARK: - Graph construction (controlQueue only)

    private func buildGraph() throws {
        do {
            let outputDeviceID = try defaultOutputDeviceID()
            let outputUID = try deviceUID(outputDeviceID)

            // Global mono mixdown tap. Convenience init encodes mono + mixdown
            // + exclusive-over-empty. We only mark it private and name it;
            // isExclusive is left untouched (directional flag — §1.1 warning).
            let description = CATapDescription(monoGlobalTapButExcludeProcesses: [])
            description.name = "SottoVoce system audio tap"
            description.isPrivate = true

            var newTap = AudioObjectID(kAudioObjectUnknown)
            let tapStatus = AudioHardwareCreateProcessTap(description, &newTap)
            guard tapStatus == noErr else { throw CaptureError.tapCreateFailed(tapStatus) }
            tapID = newTap

            let tapUID = try tapUIDString(newTap)
            var asbd = try tapFormat(newTap)

            // Aggregate: real output device as main + sole sub-device (clocking),
            // tap attached as a drift-compensated sub-tap, auto-start, private.
            let aggregateDict: [String: Any] = [
                kAudioAggregateDeviceNameKey: "SottoVoce Audio Tap",
                kAudioAggregateDeviceUIDKey: UUID().uuidString,
                kAudioAggregateDeviceMainSubDeviceKey: outputUID,
                kAudioAggregateDeviceIsPrivateKey: true,
                kAudioAggregateDeviceIsStackedKey: false,
                kAudioAggregateDeviceTapAutoStartKey: true,
                kAudioAggregateDeviceSubDeviceListKey: [
                    [kAudioSubDeviceUIDKey: outputUID],
                ],
                kAudioAggregateDeviceTapListKey: [
                    [
                        kAudioSubTapUIDKey: tapUID,
                        kAudioSubTapDriftCompensationKey: true,
                    ],
                ],
            ]
            var newAggregate = AudioObjectID(kAudioObjectUnknown)
            let aggregateStatus = AudioHardwareCreateAggregateDevice(
                aggregateDict as CFDictionary, &newAggregate)
            guard aggregateStatus == noErr else {
                throw CaptureError.aggregateCreateFailed(aggregateStatus)
            }
            aggregateID = newAggregate

            // The IOProc delivers the tap's audio clocked at the AGGREGATE
            // device's rate: drift compensation resamples the sub-tap onto the
            // aggregate's master clock, which follows the real output device and
            // can differ from the tap ASBD's own rate (field-observed: the tap
            // reports 48 kHz while a 44.1 kHz output device clocks the aggregate
            // — and hence the delivered frames — at 44.1 kHz). Feeding the
            // converter the tap's 48 kHz then mis-scales real 44.1 kHz frames:
            // the output drifts ~8% off 16 kHz and the audio is pitch-shifted.
            // Use the aggregate's running rate for the converter input; fall
            // back to the tap ASBD rate if it can't be read.
            if let aggregateRate = nominalSampleRate(newAggregate), aggregateRate > 0,
               aggregateRate != asbd.mSampleRate {
                logDebug("using aggregate clock \(aggregateRate) Hz for converter input "
                    + "(tap ASBD reported \(asbd.mSampleRate) Hz)")
                asbd.mSampleRate = aggregateRate
            }

            // One persistent converter from the tap's format to 16 kHz mono f32.
            guard let inputFormat = AVAudioFormat(streamDescription: &asbd) else {
                throw CaptureError.converterSetupFailed("could not build AVAudioFormat from tap ASBD")
            }
            logDebug("input format: \(inputFormat.sampleRate) Hz, \(inputFormat.channelCount) ch, "
                + "bytesPerFrame=\(asbd.mBytesPerFrame), flags=0x\(String(asbd.mFormatFlags, radix: 16))")
            let newSink: AudioConverterSink
            do {
                newSink = try AudioConverterSink(inputFormat: inputFormat, emitOutput: !probeMode)
            } catch {
                throw CaptureError.converterSetupFailed("\(error)")
            }
            newSink.onBrokenPipe = { [weak self] in
                self?.requestShutdown(exitCode: ExitCode.clean.rawValue)
            }
            if !probeMode {
                // Timer-driven so it fires even when a silent system delivers
                // no IO callbacks at all (demand-clocked taps — see the sink's
                // module docs). Scheduled on ioQueue: same queue as process(),
                // so the watchdog state needs no locking.
                newSink.startWatchdog(on: ioQueue)
            }
            sink = newSink

            // IOProc on the AGGREGATE, non-nil queue (nil silently no-ops).
            var newProc: AudioDeviceIOProcID?
            let procStatus = AudioDeviceCreateIOProcIDWithBlock(
                &newProc, newAggregate, ioQueue) { [weak self] _, inInputData, _, _, _ in
                    self?.handleIO(inInputData)
                }
            guard procStatus == noErr, let proc = newProc else {
                throw CaptureError.ioProcCreateFailed(procStatus)
            }
            ioProcID = proc

            let startStatus = AudioDeviceStart(newAggregate, proc)
            guard startStatus == noErr else { throw CaptureError.deviceStartFailed(startStatus) }
        } catch {
            // Never leak a half-built graph — unwind in the correct order.
            teardownGraph()
            throw error
        }
    }

    /// IO callback (ioQueue). Signals first-cycle for probe, then feeds the sink.
    private func handleIO(_ inInputData: UnsafePointer<AudioBufferList>) {
        if !firstCallbackSignaled {
            firstCallbackSignaled = true
            firstCallback.signal()
        }
        sink?.process(inInputData)
    }

    // MARK: - Teardown (controlQueue only) — order per plan §1.1.7

    private func teardownGraph() {
        if let proc = ioProcID, aggregateID != AudioObjectID(kAudioObjectUnknown) {
            AudioDeviceStop(aggregateID, proc)
            AudioDeviceDestroyIOProcID(aggregateID, proc)
        }
        ioProcID = nil

        if aggregateID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyAggregateDevice(aggregateID)
            aggregateID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != AudioObjectID(kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
        sink = nil
    }

    // MARK: - Default-output-device change → full rebuild (plan D7)

    private func installDefaultOutputListener() {
        guard !listenerInstalled else { return }
        // The block runs on controlQueue, so it can rebuild inline (serialized
        // with build/teardown/shutdown).
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.handleDefaultDeviceChange()
        }
        let status = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject), &defaultOutputAddress, controlQueue, block)
        if status == noErr {
            listenerBlock = block
            listenerInstalled = true
        } else {
            logErr("could not install default-output listener: \(osStatusString(status)) "
                + "(device switches won't rebuild the tap)")
        }
    }

    private func removeDefaultOutputListener() {
        guard listenerInstalled, let block = listenerBlock else { return }
        AudioObjectRemovePropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject), &defaultOutputAddress, controlQueue, block)
        listenerInstalled = false
        listenerBlock = nil
    }

    private func handleDefaultDeviceChange() {
        guard !didShutdown else { return }
        logErr("default output device changed — rebuilding tap")
        teardownGraph()
        do {
            try buildGraph()
        } catch let error as CaptureError {
            logErr("rebuild failed: \(error.description)")
            requestShutdown(exitCode: error.exitCode)
        } catch {
            logErr("rebuild failed: \(error)")
            requestShutdown(exitCode: ExitCode.tapSetupFailed.rawValue)
        }
    }

    // MARK: - HAL property reads

    private func defaultOutputDeviceID() throws -> AudioObjectID {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var deviceID = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID)
        guard status == noErr, deviceID != AudioObjectID(kAudioObjectUnknown) else {
            throw CaptureError.noDefaultOutputDevice(status)
        }
        return deviceID
    }

    private func deviceUID(_ deviceID: AudioObjectID) throws -> String {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var uid: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &uid)
        guard status == noErr, let uid else { throw CaptureError.outputDeviceUIDReadFailed(status) }
        return uid.takeRetainedValue() as String
    }

    private func tapUIDString(_ tap: AudioObjectID) throws -> String {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var uid: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(tap, &address, 0, nil, &size, &uid)
        guard status == noErr, let uid else { throw CaptureError.tapUIDReadFailed(status) }
        return uid.takeRetainedValue() as String
    }

    /// The device's current nominal sample rate (the IO clock rate). Optional —
    /// callers fall back to the tap ASBD rate if this can't be read.
    private func nominalSampleRate(_ deviceID: AudioObjectID) -> Float64? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var rate: Float64 = 0
        var size = UInt32(MemoryLayout<Float64>.size)
        let status = AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &rate)
        guard status == noErr, rate > 0 else { return nil }
        return rate
    }

    private func tapFormat(_ tap: AudioObjectID) throws -> AudioStreamBasicDescription {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain)
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        let status = AudioObjectGetPropertyData(tap, &address, 0, nil, &size, &asbd)
        guard status == noErr else { throw CaptureError.tapFormatReadFailed(status) }
        return asbd
    }
}
