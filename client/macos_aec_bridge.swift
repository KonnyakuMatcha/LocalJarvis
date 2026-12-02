import AVFoundation
import Foundation

/// LocalJarvis Native macOS Hardware AEC Audio Bridge.
///
/// Uses Apple's OS-level VoiceProcessingIO (the same hardware Acoustic Echo Cancellation
/// engine used by FaceTime) so loud speaker playback does not feed back into the mic.
///
/// Binary Protocol:
/// - stdout -> Python: raw 16kHz, 1-channel, signed 16-bit little-endian PCM (AEC-cleaned mic)
/// - stdin  <- Python:
///     [0x01][uint32 BE length][Int16 16kHz mono PCM bytes] -> enqueue speaker playback
///     [0x02]                                                -> instant flush/stop playback (barge-in)
///     [0x03]                                                -> clean shutdown

let targetSampleRate: Double = 16000.0
let engine = AVAudioEngine()
let player = AVAudioPlayerNode()

guard let playFormat = AVAudioFormat(
    commonFormat: .pcmFormatFloat32,
    sampleRate: targetSampleRate,
    channels: 1,
    interleaved: false
), let captureTargetFormat = AVAudioFormat(
    commonFormat: .pcmFormatInt16,
    sampleRate: targetSampleRate,
    channels: 1,
    interleaved: true
) else {
    fputs("ERROR: Failed to construct AVAudioFormat\n", stderr)
    exit(1)
}

engine.attach(player)
engine.connect(player, to: engine.mainMixerNode, format: playFormat)

// Enable Apple VoiceProcessingIO (hardware AEC + noise suppression + AGC)
do {
    try engine.inputNode.setVoiceProcessingEnabled(true)
} catch {
    fputs("WARN: Could not enable VoiceProcessingIO (\(error)); continuing without OS AEC\n", stderr)
}

let inputNode = engine.inputNode
let inputFormat = inputNode.outputFormat(forBus: 0)
guard let converter = AVAudioConverter(from: inputFormat, to: captureTargetFormat) else {
    fputs("ERROR: Failed to create AVAudioConverter from \(inputFormat)\n", stderr)
    exit(1)
}

let stdoutHandle = FileHandle.standardOutput
let writeQueue = DispatchQueue(label: "localjarvis.aec.stdout")

inputNode.installTap(onBus: 0, bufferSize: 1024, format: inputFormat) { buffer, _ in
    let ratio = targetSampleRate / inputFormat.sampleRate
    let outFrames = AVAudioFrameCount(max(1.0, ceil(Double(buffer.frameLength) * ratio)))
    guard let outBuffer = AVAudioPCMBuffer(pcmFormat: captureTargetFormat, frameCapacity: outFrames) else {
        return
    }
    var consumed = false
    var err: NSError?
    let status = converter.convert(to: outBuffer, error: &err) { _, outStatus in
        if consumed {
            outStatus.pointee = .noDataNow
            return nil
        }
        consumed = true
        outStatus.pointee = .haveData
        return buffer
    }
    if status == .error || outBuffer.frameLength == 0 {
        return
    }
    guard let ptr = outBuffer.int16ChannelData?[0] else { return }
    let byteCount = Int(outBuffer.frameLength) * MemoryLayout<Int16>.size
    let data = Data(bytes: ptr, count: byteCount)
    writeQueue.async {
        stdoutHandle.write(data)
    }
}

engine.prepare()
do {
    try engine.start()
    player.play()
    fputs("READY: macOS VoiceProcessingIO AEC bridge started (in=\(inputFormat.sampleRate)Hz -> 16000Hz)\n", stderr)
    fflush(stderr)
} catch {
    fputs("ERROR: Failed to start AVAudioEngine: \(error)\n", stderr)
    exit(1)
}

func readExact(_ count: Int, from fd: Int32) -> Data? {
    var result = Data(capacity: count)
    var remaining = count
    var tmp = [UInt8](repeating: 0, count: min(count, 8192))
    while remaining > 0 {
        let toRead = min(remaining, tmp.count)
        let n = Darwin.read(fd, &tmp, toRead)
        if n <= 0 {
            return nil
        }
        result.append(contentsOf: tmp[0..<n])
        remaining -= n
    }
    return result
}

let stdinFd = FileHandle.standardInput.fileDescriptor
while true {
    guard let cmdData = readExact(1, from: stdinFd), let cmd = cmdData.first else {
        break
    }
    if cmd == 0x01 {
        guard let lenData = readExact(4, from: stdinFd) else { break }
        let length = Int(
            (UInt32(lenData[0]) << 24) |
            (UInt32(lenData[1]) << 16) |
            (UInt32(lenData[2]) << 8) |
            UInt32(lenData[3])
        )
        if length <= 0 || length > 16 * 1024 * 1024 {
            continue
        }
        guard let pcmBytes = readExact(length, from: stdinFd) else { break }
        let sampleCount = length / 2
        if sampleCount <= 0 { continue }
        guard let pcmBuf = AVAudioPCMBuffer(pcmFormat: playFormat, frameCapacity: AVAudioFrameCount(sampleCount)) else {
            continue
        }
        pcmBuf.frameLength = AVAudioFrameCount(sampleCount)
        if let dst = pcmBuf.floatChannelData?[0] {
            pcmBytes.withUnsafeBytes { rawBuf in
                let src = rawBuf.bindMemory(to: Int16.self)
                for i in 0..<sampleCount {
                    dst[i] = Float(src[i]) / 32768.0
                }
            }
        }
        if !player.isPlaying {
            player.play()
        }
        player.scheduleBuffer(pcmBuf, completionHandler: nil)
    } else if cmd == 0x02 {
        // Instant barge-in flush (<15ms)
        player.stop()
        player.reset()
        player.play()
    } else if cmd == 0x03 {
        break
    }
}

engine.stop()
exit(0)
