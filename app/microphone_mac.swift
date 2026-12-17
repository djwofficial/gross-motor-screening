import AVFoundation
import Foundation

struct AudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

func authorize() throws {
    let status = AVCaptureDevice.authorizationStatus(for: .audio)
    if status == .notDetermined {
        let decision = DispatchSemaphore(value: 0)
        AVCaptureDevice.requestAccess(for: .audio) { _ in decision.signal() }
        decision.wait()
    }
    guard AVCaptureDevice.authorizationStatus(for: .audio) == .authorized else {
        throw AudioError("Allow microphone access in macOS Privacy & Security.")
    }
}

func capture() throws {
    try authorize()
    let engine = AVAudioEngine()
    let input = engine.inputNode
    let format = input.outputFormat(forBus: 0)
    guard format.channelCount > 0, format.sampleRate > 0 else {
        throw AudioError("No microphone input is available.")
    }
    let pipe = FileHandle.standardOutput
    var sampleRate = UInt32(format.sampleRate)
    pipe.write(withUnsafeBytes(of: &sampleRate) { Data($0) })
    input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, time in
        guard time.isHostTimeValid, let channels = buffer.floatChannelData else { return }
        var timestamp = AVAudioTime.seconds(forHostTime: time.hostTime)
        var frames = UInt32(buffer.frameLength)
        var packet = withUnsafeBytes(of: &timestamp) { Data($0) }
        packet.append(withUnsafeBytes(of: &frames) { Data($0) })
        if buffer.stride == 1 {
            packet.append(Data(bytes: channels[0], count: Int(frames) * MemoryLayout<Float>.size))
        } else {
            let mono = (0..<Int(frames)).map { channels[0][$0 * buffer.stride] }
            mono.withUnsafeBytes { packet.append(contentsOf: $0) }
        }
        pipe.write(packet)
    }
    defer {
        engine.stop()
        input.removeTap(onBus: 0)
    }
    try engine.start()
    _ = readLine()
}

func mux(videoPath: String, audioPath: String, outputPath: String) async throws {
    let video = AVURLAsset(url: URL(fileURLWithPath: videoPath))
    let audio = AVURLAsset(url: URL(fileURLWithPath: audioPath))
    guard let picture = try await video.loadTracks(withMediaType: .video).first,
          let sound = try await audio.loadTracks(withMediaType: .audio).first else {
        throw AudioError("The export is missing a video or audio track.")
    }
    let composition = AVMutableComposition()
    guard let videoTrack = composition.addMutableTrack(withMediaType: .video,
                                                        preferredTrackID: kCMPersistentTrackID_Invalid),
          let audioTrack = composition.addMutableTrack(withMediaType: .audio,
                                                        preferredTrackID: kCMPersistentTrackID_Invalid) else {
        throw AudioError("Could not create audio and video tracks.")
    }
    let pictureRange = try await picture.load(.timeRange)
    let soundRange = try await sound.load(.timeRange)
    try videoTrack.insertTimeRange(pictureRange, of: picture, at: .zero)
    videoTrack.preferredTransform = try await picture.load(.preferredTransform)
    let duration = CMTimeMinimum(pictureRange.duration, soundRange.duration)
    try audioTrack.insertTimeRange(CMTimeRange(start: soundRange.start, duration: duration),
                                   of: sound, at: .zero)
    guard let export = AVAssetExportSession(asset: composition,
                                           presetName: AVAssetExportPresetHighestQuality) else {
        throw AudioError("Could not create an MP4 exporter.")
    }
    let output = URL(fileURLWithPath: outputPath)
    if #available(macOS 15.0, *) {
        try await export.export(to: output, as: .mp4)
        return
    }
    export.outputURL = output
    export.outputFileType = .mp4
    await export.export()
    guard export.status == .completed else {
        throw export.error ?? AudioError("Could not export the MP4 with sound.")
    }
}

do {
    let args = CommandLine.arguments
    switch args.dropFirst().first {
    case "authorize" where args.count == 2:
        try authorize()
    case "capture" where args.count == 2:
        try capture()
    case "mux" where args.count == 5:
        try await mux(videoPath: args[2], audioPath: args[3], outputPath: args[4])
    default:
        throw AudioError("Expected capture or mux.")
    }
} catch {
    FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
    exit(1)
}
