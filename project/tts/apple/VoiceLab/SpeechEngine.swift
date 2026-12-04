import CryptoKit
import Foundation
import HuggingFace
@preconcurrency import MLX
@preconcurrency import MLXAudioCore
@preconcurrency import MLXAudioTTS
import MLXRandom

/// A single serialized model instance. No model/MLXArray crosses the actor boundary.
actor SpeechEngine {
    private var model: KokoroModel?
    private var modelInfo: ModelInfo?
    private var synthesisIndex = 0
    private var etModel: ETKokoro?

    func load(_ preset: ModelPreset) async throws -> ModelInfo {
        #if targetEnvironment(simulator)
        if !preset.isExecuTorch { throw VoiceError.simulator }
        #endif
        if preset.isExecuTorch {
            if model != nil {
                Stream.gpu.synchronize()
                model = nil
                Memory.clearCache()
            }
            etModel = nil
            modelInfo = nil
            synthesisIndex = 0
            let loaded = try await ETKokoro.load(preset)
            etModel = loaded
            modelInfo = loaded.info
            return loaded.info
        }
        Stream.gpu.synchronize()
        model = nil
        etModel = nil
        modelInfo = nil
        synthesisIndex = 0
        Memory.clearCache()
        // Keep the recycled Metal-buffer pool modest on the phone.
        Memory.cacheLimit = 128 * 1024 * 1024
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await Device.withDefaultDevice(.gpu) {
            try await TTS.loadModel(modelRepo: preset.rawValue)
        }
        guard let kokoro = loaded as? KokoroModel else { throw VoiceError.wrongModel }
        if let processor = kokoro.textProcessor as? KokoroMultilingualProcessor {
            try await processor.prepare(for: "en-us")
        }
        _ = try kokoro.loadVoice(named: Experiment.voice)
        kokoro.speed = 1.0
        Stream.gpu.synchronize()
        let directory = HubCache.default.cacheDirectory
            .appendingPathComponent("mlx-audio")
            .appendingPathComponent(preset.rawValue.replacingOccurrences(of: "/", with: "_"))
        let configData = try? Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = configData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let quant = config?["quantization"] ?? config?["quantization_config"]
        let quantText = quant.flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]) }
            .flatMap { String(data: $0, encoding: .utf8) }
        let snapshotData = try? Data(contentsOf: directory.appendingPathComponent(".mlx-audio-snapshot.json"))
        let snapshot = snapshotData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let info = ModelInfo(
            repository: preset.rawValue, checkpointLabel: preset.label,
            revision: snapshot?["revision"] as? String,
            configSHA256: configData.map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() },
            quantizationConfig: quantText, modelFilesBytes: directorySize(directory),
            loadSeconds: ProcessInfo.processInfo.systemUptime - start, sampleRate: kokoro.sampleRate,
            runtime: "MLX Audio Swift", backend: "MLX Metal GPU", runtimeVersion: Experiment.mlxVersion)
        model = kokoro
        modelInfo = info
        return info
    }

    func synthesize(text: String, promptID: String, warmup: Bool, sessionID: String) async throws -> RenderedSpeech {
        guard let info = modelInfo else { throw VoiceError.noModel }
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { throw VoiceError.emptyText }
        guard input.count <= 500 else { throw VoiceError.tooLong }
        try Task.checkCancellation()
        let thermal = Experiment.thermalState()
        if let etModel {
            let start = ProcessInfo.processInfo.systemUptime
            let rendered = try etModel.synthesize(input, seed: 42)
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            try Task.checkCancellation()
            let samples = rendered.samples
            guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else { throw VoiceError.invalidAudio }
            let id = UUID()
            let filename = id.uuidString + ".wav"
            let url = try ReportStore.sessionDirectory(sessionID).appendingPathComponent(filename)
            let measurement = Measurement(
                id: id, timestamp: Date(), model: info, promptID: promptID, text: input,
                voice: Experiment.voice, speed: 1.0, seed: 42,
                firstSynthesisAfterLoad: synthesisIndex == 0, warmup: warmup,
                synthesisSeconds: elapsed, audioSeconds: Double(samples.count) / Double(info.sampleRate),
                samples: samples.count, peakMLXActiveBytes: nil, activeMLXBytes: nil, cacheMLXBytes: nil,
                thermalState: thermal,
                clippedFraction: Double(samples.lazy.filter { abs($0) >= 1 }.count) / Double(samples.count),
                wavFilename: filename, chunkCount: rendered.chunks, noiseAlgorithm: "SplitMix64 + BoxMuller")
            synthesisIndex += 1
            try ReportStore.writeWAV(samples: samples, sampleRate: info.sampleRate, to: url)
            return RenderedSpeech(measurement: measurement, wavURL: url)
        }
        guard let model else { throw VoiceError.noModel }
        Stream.gpu.synchronize()
        Memory.peakMemory = 0
        let start = ProcessInfo.processInfo.systemUptime
        let samples: [Float] = try await Device.withDefaultDevice(.gpu) {
            MLXRandom.seed(42)
            let audio = try await model.generate(
                text: input, voice: Experiment.voice, refAudio: nil, refText: nil,
                language: "en-us", generationParameters: model.defaultGenerationParameters)
            // MaterializedArray is already evaluated; asArray also waits for host access.
            return audio.asArray(Float.self)
        }
        Stream.gpu.synchronize()
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let memory = Memory.snapshot()
        try Task.checkCancellation()
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else { throw VoiceError.invalidAudio }
        let id = UUID()
        let filename = id.uuidString + ".wav"
        let url = try ReportStore.sessionDirectory(sessionID).appendingPathComponent(filename)
        let measurement = Measurement(
            id: id, timestamp: Date(), model: info, promptID: promptID, text: input,
            voice: Experiment.voice, speed: 1.0, seed: 42,
            firstSynthesisAfterLoad: synthesisIndex == 0, warmup: warmup,
            synthesisSeconds: elapsed, audioSeconds: Double(samples.count) / Double(info.sampleRate),
            samples: samples.count, peakMLXActiveBytes: memory.peakMemory,
            activeMLXBytes: memory.activeMemory, cacheMLXBytes: memory.cacheMemory,
            thermalState: thermal,
            clippedFraction: Double(samples.lazy.filter { abs($0) >= 1 }.count) / Double(samples.count),
            wavFilename: filename)
        synthesisIndex += 1
        // File writing and playback are outside the synthesis timer.
        try ReportStore.writeWAV(samples: samples, sampleRate: info.sampleRate, to: url)
        return RenderedSpeech(measurement: measurement, wavURL: url)
    }

    private func directorySize(_ root: URL) -> Int64 {
        guard let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]) else { return 0 }
        var total: Int64 = 0
        for case let url as URL in files {
            if let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true {
                total += Int64(values.fileSize ?? 0)
            }
        }
        return total
    }
}
