import Foundation
import AppKit
import CoreGraphics
import CoreMedia
import CoreVideo
import CoreImage
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers
import Darwin

let keyCodeW: Int64 = 13
let keyCodeA: Int64 = 0
let keyCodeS: Int64 = 1
let keyCodeD: Int64 = 2
let keyCodeR: Int64 = 15
let keyCodeSpace: Int64 = 49

func monotonicRawNs() -> UInt64 {
    clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
}

func iso8601Now() -> String {
    let formatter = ISO8601DateFormatter()
    formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    return formatter.string(from: Date())
}

func cmTimeToNs(_ time: CMTime) -> UInt64 {
    guard time.isValid && !time.isIndefinite && !time.isNegativeInfinity && !time.isPositiveInfinity else {
        return 0
    }
    let seconds = CMTimeGetSeconds(time)
    guard seconds.isFinite && seconds >= 0 else {
        return 0
    }
    return UInt64(seconds * 1_000_000_000)
}

struct KeyState: Codable {
    var w = false
    var a = false
    var d = false
    var s = false
    var space = false

    var steerConflict: Bool { a && d }

    func action() -> ActionState {
        let steer: Int
        if a == d {
            steer = 0
        } else {
            steer = a ? -1 : 1
        }

        return ActionState(
            steer: steer,
            throttle: w ? 1 : 0,
            brakeReverse: s ? 1 : 0,
            handbrake: space ? 1 : 0
        )
    }
}

struct ActionState: Codable {
    let steer: Int
    let throttle: Int
    let brakeReverse: Int
    let handbrake: Int

    enum CodingKeys: String, CodingKey {
        case steer
        case throttle
        case brakeReverse = "brake_reverse"
        case handbrake
    }
}

struct KeyEventRecord: Codable {
    let seq: Int
    let eventTsNs: UInt64
    let receiptTsNs: UInt64
    let key: String
    let keyCode: Int64
    let event: String
    let repeatEvent: Bool
    let state: KeyState

    enum CodingKeys: String, CodingKey {
        case seq
        case eventTsNs = "event_ts_ns"
        case receiptTsNs = "receipt_ts_ns"
        case key
        case keyCode = "key_code"
        case event
        case repeatEvent = "repeat"
        case state
    }
}

struct LabelRecord: Codable {
    struct Flags: Codable {
        let steerConflict: Bool
        let focusValid: Bool
        let windowValid: Bool
        let duplicateCandidate: Bool
        let burstCapture: Bool

        enum CodingKeys: String, CodingKey {
            case steerConflict = "steer_conflict"
            case focusValid = "focus_valid"
            case windowValid = "window_valid"
            case duplicateCandidate = "duplicate_candidate"
            case burstCapture = "burst_capture"
        }
    }

    let frameId: Int
    let file: String
    let framePtsNs: UInt64
    let frameReceiptTsNs: UInt64
    let width: Int
    let height: Int
    let sourceWidth: Int
    let sourceHeight: Int
    let visualHash: String
    let storage: String
    let chunkFrameIndex: Int?
    let keys: KeyState
    let action: ActionState
    let flags: Flags

    enum CodingKeys: String, CodingKey {
        case frameId = "frame_id"
        case file
        case framePtsNs = "frame_pts_ns"
        case frameReceiptTsNs = "frame_receipt_ts_ns"
        case width
        case height
        case sourceWidth = "source_width"
        case sourceHeight = "source_height"
        case visualHash = "visual_hash"
        case storage
        case chunkFrameIndex = "chunk_frame_index"
        case keys
        case action
        case flags
    }
}

struct SessionEndMetadata: Codable {
    let schemaVersion: Int
    let wallEndIso8601: String
    let receivedFrames: Int
    let savedFrames: Int
    let skippedFrames: Int
    let failedFrames: Int
    let duplicateFrames: Int
    let burstSavedFrames: Int
    let savedChunks: Int
    let effectiveFps: Double

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case wallEndIso8601 = "wall_end_iso8601"
        case receivedFrames = "received_frames"
        case savedFrames = "saved_frames"
        case skippedFrames = "skipped_frames"
        case failedFrames = "failed_frames"
        case duplicateFrames = "duplicate_frames"
        case burstSavedFrames = "burst_saved_frames"
        case savedChunks = "saved_chunks"
        case effectiveFps = "effective_fps"
    }
}

struct SessionMetadata: Codable {
    let schemaVersion: Int
    let sessionId: String
    let game: String
    let streamClient: String
    let platform: String
    let darwinVersion: String
    let machineArch: String
    let captureApi: String
    let keyboardApi: String
    let targetFps: Int
    let captureStreamFps: Int
    let burstDurationMs: Int
    let captureWidth: Int
    let captureHeight: Int
    let imageFormat: String
    let imageQuality: Double
    let chunkDurationSeconds: Int?
    let sourceCaptureId: String
    let routeId: String?
    let recordingRunId: String?
    let windowOwner: String
    let windowTitle: String
    let windowId: UInt32
    let wallStartIso8601: String
    let monotonicStartNs: UInt64
    let keymap: [String: String]
    let stopHotkey: String

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sessionId = "session_id"
        case game
        case streamClient = "stream_client"
        case platform
        case darwinVersion = "darwin_version"
        case machineArch = "machine_arch"
        case captureApi = "capture_api"
        case keyboardApi = "keyboard_api"
        case targetFps = "target_fps"
        case captureStreamFps = "capture_stream_fps"
        case burstDurationMs = "burst_duration_ms"
        case captureWidth = "capture_width"
        case captureHeight = "capture_height"
        case imageFormat = "image_format"
        case imageQuality = "image_quality"
        case chunkDurationSeconds = "chunk_duration_seconds"
        case sourceCaptureId = "source_capture_id"
        case routeId = "route_id"
        case recordingRunId = "recording_run_id"
        case windowOwner = "window_owner"
        case windowTitle = "window_title"
        case windowId = "window_id"
        case wallStartIso8601 = "wall_start_iso8601"
        case monotonicStartNs = "monotonic_start_ns"
        case keymap
        case stopHotkey = "stop_hotkey"
    }
}

final class JSONLWriter {
    private let queue = DispatchQueue(label: "wd2.recorder.writer")
    private let encoder = JSONEncoder()
    private let keyEventsHandle: FileHandle
    private let labelsHandle: FileHandle

    init(sessionDir: URL) throws {
        let keyEventsUrl = sessionDir.appendingPathComponent("key_events.jsonl")
        let labelsUrl = sessionDir.appendingPathComponent("labels.jsonl")
        FileManager.default.createFile(atPath: keyEventsUrl.path, contents: nil)
        FileManager.default.createFile(atPath: labelsUrl.path, contents: nil)
        keyEventsHandle = try FileHandle(forWritingTo: keyEventsUrl)
        labelsHandle = try FileHandle(forWritingTo: labelsUrl)
    }

    func writeKeyEvent(_ record: KeyEventRecord) {
        write(record, to: keyEventsHandle)
    }

    func writeLabel(_ record: LabelRecord) {
        write(record, to: labelsHandle)
    }

    private func write<T: Encodable>(_ record: T, to handle: FileHandle) {
        queue.async {
            do {
                var data = try self.encoder.encode(record)
                data.append(0x0A)
                try handle.write(contentsOf: data)
            } catch {
                fputs("jsonl write failed: \(error)\n", stderr)
            }
        }
    }

    func close() {
        queue.sync {
            do {
                try keyEventsHandle.synchronize()
                try labelsHandle.synchronize()
                try keyEventsHandle.close()
                try labelsHandle.close()
            } catch {
                fputs("jsonl close failed: \(error)\n", stderr)
            }
        }
    }
}

final class StopController: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<Void, Never>?
    private var stopped = false

    func signal() {
        lock.lock()
        if let continuation {
            self.continuation = nil
            lock.unlock()
            continuation.resume()
            return
        }
        stopped = true
        lock.unlock()
    }

    func wait() async {
        await withCheckedContinuation { continuation in
            lock.lock()
            if stopped {
                lock.unlock()
                continuation.resume()
                return
            }
            self.continuation = continuation
            lock.unlock()
        }
    }
}

final class KeyboardMonitor {
    private let lock = NSLock()
    private var state = KeyState()
    private var seq = 0
    private let writer: JSONLWriter?
    private let onStop: () -> Void
    private let onControlTransition: () -> Void
    private var tap: CFMachPort?
    private var runLoop: CFRunLoop?
    private var thread: Thread?

    init(writer: JSONLWriter?, onStop: @escaping () -> Void, onControlTransition: @escaping () -> Void = {}) {
        self.writer = writer
        self.onStop = onStop
        self.onControlTransition = onControlTransition
    }

    func currentState() -> KeyState {
        lock.lock()
        defer { lock.unlock() }
        return state
    }

    func eventCount() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return seq
    }

    func start() throws {
        let started = DispatchSemaphore(value: 0)
        var startError: String?

        thread = Thread { [weak self] in
            guard let self else { return }
            self.runLoop = CFRunLoopGetCurrent()

            let mask =
                (1 << CGEventType.keyDown.rawValue) |
                (1 << CGEventType.keyUp.rawValue) |
                (1 << CGEventType.tapDisabledByTimeout.rawValue) |
                (1 << CGEventType.tapDisabledByUserInput.rawValue)

            let userInfo = Unmanaged.passUnretained(self).toOpaque()
            guard let tap = CGEvent.tapCreate(
                tap: .cgSessionEventTap,
                place: .headInsertEventTap,
                options: .listenOnly,
                eventsOfInterest: CGEventMask(mask),
                callback: keyboardTapCallback,
                userInfo: userInfo
            ) else {
                startError = "CGEvent tap could not be created. Grant Input Monitoring permission and restart the terminal/app."
                started.signal()
                return
            }

            self.tap = tap
            let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
            CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
            CGEvent.tapEnable(tap: tap, enable: true)
            started.signal()
            CFRunLoopRun()
        }

        thread?.start()
        started.wait()

        if let startError {
            throw RecorderError.message(startError)
        }
    }

    func stop() {
        if let tap {
            CGEvent.tapEnable(tap: tap, enable: false)
        }
        if let runLoop {
            CFRunLoopStop(runLoop)
        }
    }

    fileprivate func handleEvent(type: CGEventType, event: CGEvent) {
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            if let tap {
                CGEvent.tapEnable(tap: tap, enable: true)
            }
            return
        }

        guard type == .keyDown || type == .keyUp else {
            return
        }

        let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
        let flags = event.flags
        let isStopHotkey =
            type == .keyDown &&
            keyCode == keyCodeR &&
            flags.contains(.maskCommand) &&
            flags.contains(.maskControl) &&
            flags.contains(.maskAlternate)

        if isStopHotkey {
            onStop()
            return
        }

        guard let keyName = keyName(for: keyCode) else {
            return
        }

        let isDown = type == .keyDown
        let repeatEvent = event.getIntegerValueField(.keyboardEventAutorepeat) != 0

        lock.lock()
        seq += 1
        if !repeatEvent {
            setState(keyCode: keyCode, isDown: isDown)
        }
        let snapshot = state
        let eventSeq = seq
        lock.unlock()

        if !repeatEvent {
            onControlTransition()
        }

        writer?.writeKeyEvent(
            KeyEventRecord(
                seq: eventSeq,
                eventTsNs: event.timestamp,
                receiptTsNs: monotonicRawNs(),
                key: keyName,
                keyCode: keyCode,
                event: isDown ? "down" : "up",
                repeatEvent: repeatEvent,
                state: snapshot
            )
        )
    }

    private func setState(keyCode: Int64, isDown: Bool) {
        switch keyCode {
        case keyCodeW:
            state.w = isDown
        case keyCodeA:
            state.a = isDown
        case keyCodeD:
            state.d = isDown
        case keyCodeS:
            state.s = isDown
        case keyCodeSpace:
            state.space = isDown
        default:
            break
        }
    }

    private func keyName(for keyCode: Int64) -> String? {
        switch keyCode {
        case keyCodeW:
            return "W"
        case keyCodeA:
            return "A"
        case keyCodeD:
            return "D"
        case keyCodeS:
            return "S"
        case keyCodeSpace:
            return "SPACE"
        default:
            return nil
        }
    }
}

final class BurstCaptureController: @unchecked Sendable {
    private let lock = NSLock()
    private let durationNs: UInt64
    private var activeUntilNs: UInt64 = 0

    init(durationMs: Int) {
        durationNs = UInt64(max(durationMs, 0)) * 1_000_000
    }

    func trigger() {
        let until = monotonicRawNs() + durationNs
        lock.lock()
        activeUntilNs = max(activeUntilNs, until)
        lock.unlock()
    }

    func isActive(at timestampNs: UInt64) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return timestampNs <= activeUntilNs
    }
}

private func keyboardTapCallback(
    proxy: CGEventTapProxy,
    type: CGEventType,
    event: CGEvent,
    refcon: UnsafeMutableRawPointer?
) -> Unmanaged<CGEvent>? {
    if let refcon {
        let monitor = Unmanaged<KeyboardMonitor>.fromOpaque(refcon).takeUnretainedValue()
        monitor.handleEvent(type: type, event: event)
    }
    return Unmanaged.passUnretained(event)
}

enum StorageFormat: String {
    case jpeg
    case hevc
}

struct StoredFrame {
    let file: String
    let chunkFrameIndex: Int?
}

/// Writes fixed-rate, independently decodable HEVC chunks through the local
/// ffmpeg VideoToolbox encoder. Labels retain the original monotonic receipt
/// timestamp; this class only supplies a deterministic chunk/frame reference.
final class HEVCChunkWriter {
    private let sessionDir: URL
    private let width: Int
    private let height: Int
    private let fps: Int
    private let chunkDurationNs: UInt64
    private let ciContext = CIContext()
    private var process: Process?
    private var input: FileHandle?
    private var chunkIndex = -1
    private var frameIndex = 0
    private var chunkStartNs: UInt64 = 0

    init(sessionDir: URL, width: Int, height: Int, fps: Int, chunkDurationSeconds: Int) throws {
        self.sessionDir = sessionDir
        self.width = width
        self.height = height
        self.fps = max(fps, 1)
        self.chunkDurationNs = UInt64(max(chunkDurationSeconds, 1)) * 1_000_000_000
        try FileManager.default.createDirectory(
            at: sessionDir.appendingPathComponent("chunks"), withIntermediateDirectories: true
        )
    }

    func append(pixelBuffer: CVPixelBuffer, receiptNs: UInt64) throws -> StoredFrame {
        if process == nil || receiptNs - chunkStartNs >= chunkDurationNs {
            try finishCurrentChunk()
            try startChunk(receiptNs: receiptNs)
        }
        guard let input else {
            throw RecorderError.message("HEVC chunk encoder input was not available")
        }
        try input.write(contentsOf: scaledBGRA(pixelBuffer))
        let reference = StoredFrame(
            file: String(format: "chunks/chunk_%05d.mov", chunkIndex),
            chunkFrameIndex: frameIndex
        )
        frameIndex += 1
        return reference
    }

    func finish() throws {
        try finishCurrentChunk()
    }

    var savedChunks: Int { max(chunkIndex + 1, 0) }

    private func startChunk(receiptNs: UInt64) throws {
        chunkIndex += 1
        frameIndex = 0
        chunkStartNs = receiptNs
        let output = sessionDir.appendingPathComponent(
            String(format: "chunks/chunk_%05d.mov", chunkIndex)
        )
        let encoder = Process()
        encoder.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        encoder.arguments = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgra",
            "-video_size", "\(width)x\(height)", "-framerate", "\(fps)",
            "-i", "pipe:0", "-an", "-c:v", "hevc_videotoolbox",
            "-tag:v", "hvc1", "-g", "\(fps * 2)", "-movflags", "+faststart", output.path,
        ]
        let pipe = Pipe()
        encoder.standardInput = pipe
        encoder.standardError = FileHandle.standardError
        try encoder.run()
        process = encoder
        input = pipe.fileHandleForWriting
    }

    private func finishCurrentChunk() throws {
        guard let encoder = process else { return }
        try input?.close()
        encoder.waitUntilExit()
        process = nil
        input = nil
        if encoder.terminationStatus != 0 {
            throw RecorderError.message("HEVC ffmpeg encoder failed for chunk \(chunkIndex)")
        }
    }

    private func scaledBGRA(_ pixelBuffer: CVPixelBuffer) -> Data {
        let sourceWidth = CVPixelBufferGetWidth(pixelBuffer)
        let sourceHeight = CVPixelBufferGetHeight(pixelBuffer)
        let image = CIImage(cvPixelBuffer: pixelBuffer).transformed(
            by: CGAffineTransform(
                scaleX: CGFloat(width) / CGFloat(sourceWidth),
                y: CGFloat(height) / CGFloat(sourceHeight)
            )
        )
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        ciContext.render(
            image,
            toBitmap: &bytes,
            rowBytes: width * 4,
            bounds: CGRect(x: 0, y: 0, width: width, height: height),
            format: .BGRA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )
        return Data(bytes)
    }
}

final class FrameCaptureOutput: NSObject, SCStreamOutput {
    struct Stats {
        let receivedFrames: Int
        let savedFrames: Int
        let skippedFrames: Int
        let failedFrames: Int
        let duplicateFrames: Int
        let burstSavedFrames: Int
        let firstSavedReceiptNs: UInt64
        let lastSavedReceiptNs: UInt64

        var effectiveFps: Double {
            guard savedFrames > 1, lastSavedReceiptNs > firstSavedReceiptNs else {
                return 0
            }
            let elapsedSeconds = Double(lastSavedReceiptNs - firstSavedReceiptNs) / 1_000_000_000
            return elapsedSeconds > 0 ? Double(savedFrames - 1) / elapsedSeconds : 0
        }
    }

    private let sessionDir: URL
    private let framesDir: URL
    private let writer: JSONLWriter
    private let keyboard: KeyboardMonitor
    private let width: Int
    private let height: Int
    private let jpegQuality: Double
    private let storage: StorageFormat
    private let hevcWriter: HEVCChunkWriter?
    private let targetProcessId: pid_t
    private let targetWindowId: CGWindowID
    private let burstController: BurstCaptureController
    private let ciContext = CIContext()
    private let writeQueue = DispatchQueue(label: "wd2.recorder.frames")
    private var frameId = 0
    private var lastSavedPtsNs: UInt64 = 0
    private let minFrameIntervalNs: UInt64
    private let statsLock = NSLock()
    private var receivedFrames = 0
    private var savedFrames = 0
    private var skippedFrames = 0
    private var failedFrames = 0
    private var duplicateFrames = 0
    private var burstSavedFrames = 0
    private var lastVisualHash: UInt64?
    private var firstSavedReceiptNs: UInt64 = 0
    private var lastSavedReceiptNs: UInt64 = 0

    init(
        sessionDir: URL,
        writer: JSONLWriter,
        keyboard: KeyboardMonitor,
        width: Int,
        height: Int,
        fps: Int,
        jpegQuality: Double,
        storage: StorageFormat,
        chunkDurationSeconds: Int,
        targetProcessId: pid_t,
        targetWindowId: CGWindowID,
        burstController: BurstCaptureController
    ) throws {
        self.sessionDir = sessionDir
        self.framesDir = sessionDir.appendingPathComponent("frames")
        self.writer = writer
        self.keyboard = keyboard
        self.width = width
        self.height = height
        self.jpegQuality = jpegQuality
        self.storage = storage
        self.hevcWriter = storage == .hevc ? try HEVCChunkWriter(
            sessionDir: sessionDir,
            width: width,
            height: height,
            fps: fps,
            chunkDurationSeconds: chunkDurationSeconds
        ) : nil
        self.targetProcessId = targetProcessId
        self.targetWindowId = targetWindowId
        self.burstController = burstController
        self.minFrameIntervalNs = UInt64(1_000_000_000 / max(fps, 1))
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid else {
            return
        }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
            return
        }

        incrementReceived()

        let ptsNs = cmTimeToNs(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
        let receiptNs = monotonicRawNs()
        let sourceWidth = CVPixelBufferGetWidth(pixelBuffer)
        let sourceHeight = CVPixelBufferGetHeight(pixelBuffer)
        let isBurstCapture = burstController.isActive(at: receiptNs)

        if !isBurstCapture && ptsNs > 0 && lastSavedPtsNs > 0 && ptsNs < lastSavedPtsNs + minFrameIntervalNs {
            incrementSkipped()
            return
        }
        lastSavedPtsNs = ptsNs > 0 ? ptsNs : receiptNs

        let keys = keyboard.currentState()
        let visualHashValue = visualHash(pixelBuffer)
        let isDuplicate = lastVisualHash == visualHashValue
        lastVisualHash = visualHashValue
        if isDuplicate {
            incrementDuplicate()
        }
        let focusValid = NSWorkspace.shared.frontmostApplication?.processIdentifier == targetProcessId
        let windowValid = isTargetWindowValid()
        let localFrameId = frameId
        frameId += 1
        let jpegRelativeFile = String(format: "frames/frame_%06d.jpg", localFrameId)
        let jpegFileUrl = sessionDir.appendingPathComponent(jpegRelativeFile)

        let retainedPixelBuffer = pixelBuffer
        writeQueue.async { [self] in
            do {
                let stored: StoredFrame
                if storage == .jpeg {
                    try saveJPEG(pixelBuffer: retainedPixelBuffer, to: jpegFileUrl)
                    stored = StoredFrame(file: jpegRelativeFile, chunkFrameIndex: nil)
                } else if let hevcWriter {
                    stored = try hevcWriter.append(pixelBuffer: retainedPixelBuffer, receiptNs: receiptNs)
                } else {
                    throw RecorderError.message("HEVC storage was requested without an encoder")
                }
                recordSaved(receiptNs: receiptNs, burstCapture: isBurstCapture)
                writer.writeLabel(
                    LabelRecord(
                        frameId: localFrameId,
                        file: stored.file,
                        framePtsNs: ptsNs,
                        frameReceiptTsNs: receiptNs,
                        width: width,
                        height: height,
                        sourceWidth: sourceWidth,
                        sourceHeight: sourceHeight,
                        visualHash: String(format: "%016llx", visualHashValue),
                        storage: storage.rawValue,
                        chunkFrameIndex: stored.chunkFrameIndex,
                        keys: keys,
                        action: keys.action(),
                        flags: LabelRecord.Flags(
                            steerConflict: keys.steerConflict,
                            focusValid: focusValid,
                            windowValid: windowValid,
                            duplicateCandidate: isDuplicate,
                            burstCapture: isBurstCapture
                        )
                    )
                )
            } catch {
                recordFailed()
                fputs("frame write failed: \(error)\n", stderr)
            }
        }
    }

    func stats() -> Stats {
        statsLock.lock()
        defer { statsLock.unlock() }
        return Stats(
            receivedFrames: receivedFrames,
            savedFrames: savedFrames,
            skippedFrames: skippedFrames,
            failedFrames: failedFrames,
            duplicateFrames: duplicateFrames,
            burstSavedFrames: burstSavedFrames,
            firstSavedReceiptNs: firstSavedReceiptNs,
            lastSavedReceiptNs: lastSavedReceiptNs
        )
    }

    private func incrementReceived() {
        statsLock.lock()
        receivedFrames += 1
        statsLock.unlock()
    }

    private func incrementSkipped() {
        statsLock.lock()
        skippedFrames += 1
        statsLock.unlock()
    }

    private func recordSaved(receiptNs: UInt64, burstCapture: Bool) {
        statsLock.lock()
        savedFrames += 1
        if firstSavedReceiptNs == 0 {
            firstSavedReceiptNs = receiptNs
        }
        lastSavedReceiptNs = receiptNs
        if burstCapture {
            burstSavedFrames += 1
        }
        statsLock.unlock()
    }

    private func recordFailed() {
        statsLock.lock()
        failedFrames += 1
        statsLock.unlock()
    }

    private func incrementDuplicate() {
        statsLock.lock()
        duplicateFrames += 1
        statsLock.unlock()
    }

    private func visualHash(_ pixelBuffer: CVPixelBuffer) -> UInt64 {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            return 0
        }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let pointer = baseAddress.assumingMemoryBound(to: UInt8.self)
        let xStep = max(width / 32, 1)
        let yStep = max(height / 18, 1)
        var hash: UInt64 = 1_469_598_103_934_665_603
        for y in stride(from: 0, to: height, by: yStep) {
            for x in stride(from: 0, to: width, by: xStep) {
                let offset = y * bytesPerRow + x * 4
                hash ^= UInt64(pointer[offset])
                hash &*= 1_099_511_628_211
                hash ^= UInt64(pointer[offset + 1])
                hash &*= 1_099_511_628_211
                hash ^= UInt64(pointer[offset + 2])
                hash &*= 1_099_511_628_211
            }
        }
        return hash
    }

    private func isTargetWindowValid() -> Bool {
        guard let info = CGWindowListCopyWindowInfo([.optionIncludingWindow], targetWindowId) as? [[String: Any]],
              let window = info.first,
              let ownerPid = window[kCGWindowOwnerPID as String] as? Int,
              let onScreen = window[kCGWindowIsOnscreen as String] as? Int else {
            return false
        }
        return ownerPid == Int(targetProcessId) && onScreen != 0
    }

    private func saveJPEG(pixelBuffer: CVPixelBuffer, to url: URL) throws {
        let sourceWidth = CVPixelBufferGetWidth(pixelBuffer)
        let sourceHeight = CVPixelBufferGetHeight(pixelBuffer)
        let scaleX = CGFloat(width) / CGFloat(sourceWidth)
        let scaleY = CGFloat(height) / CGFloat(sourceHeight)
        let image = CIImage(cvPixelBuffer: pixelBuffer)
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
        let rect = CGRect(x: 0, y: 0, width: width, height: height)

        guard let cgImage = ciContext.createCGImage(image, from: rect) else {
            throw RecorderError.message("Could not create CGImage from frame")
        }
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw RecorderError.message("Could not create image destination for \(url.path)")
        }

        let options = [kCGImageDestinationLossyCompressionQuality: jpegQuality] as CFDictionary
        CGImageDestinationAddImage(destination, cgImage, options)
        if !CGImageDestinationFinalize(destination) {
            throw RecorderError.message("Could not finalize JPEG \(url.path)")
        }
    }

    func waitForPendingWrites() {
        writeQueue.sync {}
    }

    func finishStorage() throws {
        try hevcWriter?.finish()
    }

    var savedChunks: Int { hevcWriter?.savedChunks ?? 0 }
}

enum RecorderError: Error, CustomStringConvertible {
    case message(String)

    var description: String {
        switch self {
        case .message(let value):
            return value
        }
    }
}

struct RecordOptions {
    var appName = "GeForce NOW"
    var windowId: UInt32?
    var outputDir = "datasets"
    // The first live GFN pilot sustained ~15.4 FPS at 1280x720. Default to a
    // stable target rather than asking ScreenCaptureKit for frames it cannot
    // consistently deliver in this setup.
    var fps = 15
    var streamCaptureFps = 30
    var burstDurationMs = 300
    var width = 1280
    var height = 720
    var durationSeconds: Int?
    var jpegQuality = 0.9
    var storage: StorageFormat = .jpeg
    var chunkDurationSeconds = 60
    var routeId: String?
    var recordingRunId: String?
}

func parseOptions(_ args: ArraySlice<String>) throws -> RecordOptions {
    var options = RecordOptions()
    var iterator = args.makeIterator()
    while let arg = iterator.next() {
        switch arg {
        case "--app":
            options.appName = iterator.next() ?? options.appName
        case "--window-id":
            if let value = iterator.next(), let id = UInt32(value) {
                options.windowId = id
            }
        case "--output":
            options.outputDir = iterator.next() ?? options.outputDir
        case "--fps":
            if let value = iterator.next(), let fps = Int(value) {
                options.fps = fps
            }
        case "--stream-fps":
            if let value = iterator.next(), let fps = Int(value) {
                options.streamCaptureFps = fps
            }
        case "--burst-ms":
            if let value = iterator.next(), let duration = Int(value) {
                options.burstDurationMs = duration
            }
        case "--width":
            if let value = iterator.next(), let width = Int(value) {
                options.width = width
            }
        case "--height":
            if let value = iterator.next(), let height = Int(value) {
                options.height = height
            }
        case "--duration":
            if let value = iterator.next(), let duration = Int(value) {
                options.durationSeconds = duration
            }
        case "--quality":
            if let value = iterator.next(), let quality = Double(value) {
                options.jpegQuality = quality
            }
        case "--storage":
            guard let value = iterator.next(), let storage = StorageFormat(rawValue: value) else {
                throw RecorderError.message("--storage must be jpeg or hevc")
            }
            options.storage = storage
        case "--chunk-seconds":
            if let value = iterator.next(), let seconds = Int(value), seconds > 0 {
                options.chunkDurationSeconds = seconds
            } else {
                throw RecorderError.message("--chunk-seconds must be a positive integer")
            }
        case "--route-id":
            options.routeId = iterator.next()
        case "--run-id":
            options.recordingRunId = iterator.next()
        default:
            throw RecorderError.message("Unknown option: \(arg)")
        }
    }
    return options
}

func findWindow(options: RecordOptions) async throws -> SCWindow {
    // A fullscreen GFN session can live on another macOS Space and is then not
    // returned by the on-screen-only filter even though it is capturable.
    let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)

    if let windowId = options.windowId {
        guard let window = content.windows.first(where: { $0.windowID == windowId }) else {
            throw RecorderError.message("No window found with id \(windowId). Run list-windows again.")
        }
        return window
    }

    let ownerMatches = content.windows.filter { window in
        let owner = window.owningApplication?.applicationName ?? ""
        return owner.localizedCaseInsensitiveContains(options.appName)
    }

    let titleMatches = content.windows.filter { window in
        let title = window.title ?? ""
        let owner = window.owningApplication?.applicationName ?? ""
        return title.localizedCaseInsensitiveContains(options.appName) &&
            !owner.localizedCaseInsensitiveContains("Terminal") &&
            !owner.localizedCaseInsensitiveContains("iTerm") &&
            !owner.localizedCaseInsensitiveContains("Code") &&
            !owner.localizedCaseInsensitiveContains("Codex")
    }

    let candidates = ownerMatches.isEmpty ? titleMatches : ownerMatches
    guard let window = candidates.sorted(by: { lhs, rhs in
        let lhsArea = lhs.frame.width * lhs.frame.height
        let rhsArea = rhs.frame.width * rhs.frame.height
        return lhsArea > rhsArea
    }).first else {
        throw RecorderError.message("No window found for app owner '\(options.appName)'. Run list-windows and pass --window-id if needed.")
    }
    return window
}

func listWindows() async throws {
    let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
    for window in content.windows.sorted(by: { ($0.owningApplication?.applicationName ?? "") < ($1.owningApplication?.applicationName ?? "") }) {
        let owner = window.owningApplication?.applicationName ?? "<unknown>"
        let pid = window.owningApplication?.processID ?? 0
        let title = window.title ?? ""
        let frame = window.frame
        print("id=\(window.windowID) pid=\(pid) owner=\"\(owner)\" size=\(Int(frame.width))x\(Int(frame.height)) title=\"\(title)\"")
    }
}

func checkPermissions(request: Bool) {
    let screenGranted = CGPreflightScreenCaptureAccess()
    print("screen_recording=\(screenGranted ? "granted" : "missing")")
    if request && !screenGranted {
        print("requesting_screen_recording=true")
        _ = CGRequestScreenCaptureAccess()
    }

    let listenGranted = CGPreflightListenEventAccess()
    print("input_monitoring=\(listenGranted ? "granted" : "missing")")
    if request && !listenGranted {
        print("requesting_input_monitoring=true")
        _ = CGRequestListenEventAccess()
    }
}

func writeSessionMetadata(_ metadata: SessionMetadata, to sessionDir: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(metadata)
    try data.write(to: sessionDir.appendingPathComponent("session.json"))
}

func writeSessionEndMetadata(_ metadata: SessionEndMetadata, to sessionDir: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(metadata)
    try data.write(to: sessionDir.appendingPathComponent("session_end.json"))
}

func darwinVersion() -> String {
    var uts = utsname()
    uname(&uts)
    return withUnsafePointer(to: &uts.release) {
        $0.withMemoryRebound(to: CChar.self, capacity: 1) {
            String(cString: $0)
        }
    }
}

func machineArch() -> String {
    var uts = utsname()
    uname(&uts)
    return withUnsafePointer(to: &uts.machine) {
        $0.withMemoryRebound(to: CChar.self, capacity: 1) {
            String(cString: $0)
        }
    }
}

func makeSessionDir(baseOutput: String) throws -> (String, URL) {
    let formatter = DateFormatter()
    formatter.dateFormat = "yyyy-MM-dd_HHmmss"
    let suffix = UUID().uuidString.prefix(8).lowercased()
    let sessionId = "\(formatter.string(from: Date()))_wd2_gfn_keyboard_\(suffix)"
    let baseUrl = URL(fileURLWithPath: baseOutput, isDirectory: true)
    let sessionUrl = baseUrl.appendingPathComponent(sessionId, isDirectory: true)
    try FileManager.default.createDirectory(at: sessionUrl.appendingPathComponent("frames"), withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: sessionUrl.appendingPathComponent("diagnostics"), withIntermediateDirectories: true)
    return (sessionId, sessionUrl)
}

func record(options: RecordOptions) async throws {
    guard CGPreflightScreenCaptureAccess() else {
        throw RecorderError.message("Screen Recording permission is missing. Run check-permissions --request and restart the terminal/app.")
    }
    guard CGPreflightListenEventAccess() else {
        throw RecorderError.message("Input Monitoring permission is missing. Run check-permissions --request and restart the terminal/app.")
    }

    let window = try await findWindow(options: options)
    let owner = window.owningApplication?.applicationName ?? "<unknown>"
    let title = window.title ?? ""
    let (sessionId, sessionDir) = try makeSessionDir(baseOutput: options.outputDir)
    let writer = try JSONLWriter(sessionDir: sessionDir)
    let stopController = StopController()
    let signalStop = { stopController.signal() }
    let burstController = BurstCaptureController(durationMs: options.burstDurationMs)

    let keyboard = KeyboardMonitor(
        writer: writer,
        onStop: signalStop,
        onControlTransition: { burstController.trigger() }
    )
    try keyboard.start()

    let output = try FrameCaptureOutput(
        sessionDir: sessionDir,
        writer: writer,
        keyboard: keyboard,
        width: options.width,
        height: options.height,
        fps: options.fps,
        jpegQuality: options.jpegQuality,
        storage: options.storage,
        chunkDurationSeconds: options.chunkDurationSeconds,
        targetProcessId: window.owningApplication?.processID ?? 0,
        targetWindowId: window.windowID,
        burstController: burstController
    )

    let metadata = SessionMetadata(
        schemaVersion: 2,
        sessionId: sessionId,
        game: "Watch Dogs 2",
        streamClient: "GeForce NOW",
        platform: "macOS",
        darwinVersion: darwinVersion(),
        machineArch: machineArch(),
        captureApi: "ScreenCaptureKit",
        keyboardApi: "CGEventTap.listenOnly",
        targetFps: options.fps,
        captureStreamFps: max(options.streamCaptureFps, options.fps),
        burstDurationMs: options.burstDurationMs,
        captureWidth: options.width,
        captureHeight: options.height,
        imageFormat: options.storage.rawValue,
        imageQuality: options.jpegQuality,
        chunkDurationSeconds: options.storage == .hevc ? options.chunkDurationSeconds : nil,
        sourceCaptureId: sessionId,
        routeId: options.routeId,
        recordingRunId: options.recordingRunId,
        windowOwner: owner,
        windowTitle: title,
        windowId: window.windowID,
        wallStartIso8601: iso8601Now(),
        monotonicStartNs: monotonicRawNs(),
        keymap: [
            "throttle": "W",
            "steer_left": "A",
            "steer_right": "D",
            "brake_reverse": "S",
            "handbrake": "SPACE"
        ],
        stopHotkey: "Ctrl+Option+Command+R"
    )
    try writeSessionMetadata(metadata, to: sessionDir)

    let filter = SCContentFilter(desktopIndependentWindow: window)
    let configuration = SCStreamConfiguration()
    configuration.width = options.width
    configuration.height = options.height
    configuration.pixelFormat = kCVPixelFormatType_32BGRA
    configuration.minimumFrameInterval = CMTime(
        value: 1,
        timescale: CMTimeScale(max(options.streamCaptureFps, options.fps, 1))
    )
    configuration.queueDepth = 4
    configuration.showsCursor = false

    let stream = SCStream(filter: filter, configuration: configuration, delegate: nil)
    let sampleQueue = DispatchQueue(label: "wd2.recorder.samples")
    try stream.addStreamOutput(output, type: .screen, sampleHandlerQueue: sampleQueue)

    signal(SIGINT, SIG_IGN)
    let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigintSource.setEventHandler(handler: signalStop)
    sigintSource.resume()

    print("session=\(sessionDir.path)")
    print("window id=\(window.windowID) owner=\"\(owner)\" title=\"\(title)\"")
    print("recording starts in 3 seconds; focus GeForce NOW now")
    for value in [3, 2, 1] {
        print("\(value)")
        sleep(1)
    }
    print("RECORDING - stop with Ctrl+Option+Command+R or Ctrl+C")

    try await stream.startCapture()
    if let duration = options.durationSeconds {
        Task.detached {
            try? await Task.sleep(for: .seconds(duration))
            stopController.signal()
        }
    }
    let statusTimer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
    let statusStartNs = monotonicRawNs()
    statusTimer.schedule(deadline: .now() + 1, repeating: 1)
    statusTimer.setEventHandler {
        let stats = output.stats()
        let keys = keyboard.currentState()
        let action = keys.action()
        let elapsed = Double(monotonicRawNs() - statusStartNs) / 1_000_000_000
        let keyText = [
            keys.w ? "W" : nil,
            keys.a ? "A" : nil,
            keys.s ? "S" : nil,
            keys.d ? "D" : nil,
            keys.space ? "SPACE" : nil
        ].compactMap { $0 }.joined(separator: "+")
        let keysLabel = keyText.isEmpty ? "-" : keyText
        print(
            String(
                format: "status t=%5.1fs saved=%d burst=%d recv=%d skipped=%d failed=%d key_events=%d fps=%.1f action(steer=%d throttle=%d brake_reverse=%d handbrake=%d) keys=%@",
                elapsed,
                stats.savedFrames,
                stats.burstSavedFrames,
                stats.receivedFrames,
                stats.skippedFrames,
                stats.failedFrames,
                keyboard.eventCount(),
                stats.effectiveFps,
                action.steer,
                action.throttle,
                action.brakeReverse,
                action.handbrake,
                keysLabel
            )
        )
        fflush(stdout)
    }
    statusTimer.resume()
    await stopController.wait()
    statusTimer.cancel()
    print("stopping...")
    try await stream.stopCapture()
    output.waitForPendingWrites()
    try output.finishStorage()
    keyboard.stop()
    writer.close()
    let finalStats = output.stats()
    try writeSessionEndMetadata(
        SessionEndMetadata(
            schemaVersion: 1,
            wallEndIso8601: iso8601Now(),
            receivedFrames: finalStats.receivedFrames,
            savedFrames: finalStats.savedFrames,
            skippedFrames: finalStats.skippedFrames,
            failedFrames: finalStats.failedFrames,
            duplicateFrames: finalStats.duplicateFrames,
            burstSavedFrames: finalStats.burstSavedFrames,
            savedChunks: output.savedChunks,
            effectiveFps: finalStats.effectiveFps
        ),
        to: sessionDir
    )
    sigintSource.cancel()
    print("saved \(sessionDir.path)")
}

func usage() {
    print("""
    Usage:
      wd2_recorder list-windows
      wd2_recorder check-permissions [--request]
      wd2_recorder record [--app "GeForce NOW"] [--window-id ID] [--fps 15] [--stream-fps 30] [--burst-ms 300] [--width 1280] [--height 720] [--storage jpeg|hevc] [--chunk-seconds 60] [--route-id ID] [--run-id ID] [--duration SECONDS] [--output datasets]

    Stop recording with Ctrl+Option+Command+R or Ctrl+C.
    """)
}

@main
struct WD2KeyboardRecorder {
    static func main() async {
        do {
            var args = Array(CommandLine.arguments.dropFirst())
            guard let command = args.first else {
                usage()
                return
            }
            args.removeFirst()

            switch command {
            case "list-windows":
                try await listWindows()
            case "check-permissions":
                checkPermissions(request: args.contains("--request"))
            case "record":
                let options = try parseOptions(args[...])
                try await record(options: options)
            default:
                usage()
                throw RecorderError.message("Unknown command: \(command)")
            }
        } catch {
            fputs("error: \(error)\n", stderr)
            exit(1)
        }
    }
}
