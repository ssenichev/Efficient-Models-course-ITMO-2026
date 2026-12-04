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
    private var loadedAt = 0.0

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
            var info = loaded.info
            info.processAfterLoad = ProcessSnapshot.capture()
            loadedAt = ProcessInfo.processInfo.systemUptime
            modelInfo = info
            return info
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
        let cacheRoot = HubCache.default.cacheDirectory.appendingPathComponent("mlx-audio")
        let originalDirectory = cacheRoot.appendingPathComponent(preset.modelRepository.replacingOccurrences(of: "/", with: "_"))
        let derivedDirectory = cacheRoot.appendingPathComponent("voicelab_Kokoro-82M-fp16")
        let directory = preset == .fp16 ? derivedDirectory : originalDirectory
        let loaded: KokoroModel
        if preset == .fp16, FileManager.default.fileExists(atPath: directory.appendingPathComponent("model.safetensors").path) {
            loaded = try await Device.withDefaultDevice(.gpu) { try await KokoroModel.fromModelDirectory(directory) }
        } else {
            let originalLoaded = try await Device.withDefaultDevice(.gpu) {
                try await TTS.loadModel(modelRepo: preset.modelRepository)
            }
            guard let original = originalLoaded as? KokoroModel else { throw VoiceError.wrongModel }
            if preset == .fp16 {
                try makeFP16Checkpoint(source: originalDirectory, destination: derivedDirectory)
                loaded = try await Device.withDefaultDevice(.gpu) { try await KokoroModel.fromModelDirectory(directory) }
            } else {
                loaded = original
            }
        }
        let kokoro = loaded
        if let processor = kokoro.textProcessor as? KokoroMultilingualProcessor {
            try await processor.prepare(for: "en-us")
        }
        _ = try kokoro.loadVoice(named: Experiment.voice)
        kokoro.speed = 1.0
        Stream.gpu.synchronize()
        let configData = try? Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = configData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let quant = config?["quantization"] ?? config?["quantization_config"]
        let quantText = quant.flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]) }
            .flatMap { String(data: $0, encoding: .utf8) }
        let snapshotData = try? Data(contentsOf: directory.appendingPathComponent(".mlx-audio-snapshot.json"))
        let snapshot = snapshotData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        var dtypes = [String: Int]()
        var parameterBytes: Int64 = 0
        for (_, parameter) in kokoro.parameters().flattened() {
            dtypes[String(describing: parameter.dtype), default: 0] += parameter.size
            parameterBytes += Int64(parameter.nbytes)
        }
        var info = ModelInfo(
            repository: preset.modelRepository, checkpointLabel: preset.label,
            revision: snapshot?["revision"] as? String,
            configSHA256: configData.map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() },
            quantizationConfig: quantText, modelFilesBytes: directorySize(directory),
            loadSeconds: ProcessInfo.processInfo.systemUptime - start, sampleRate: kokoro.sampleRate,
            runtime: "MLX Audio Swift", backend: "MLX Metal GPU", runtimeVersion: Experiment.mlxVersion)
        info.parameterDTypeElements = dtypes
        info.parameterBytes = parameterBytes
        info.artifactSHA256 = try fileHash(weightFile(in: directory))
        info.loadSeconds = ProcessInfo.processInfo.systemUptime - start
        info.processAfterLoad = ProcessSnapshot.capture()
        model = kokoro
        modelInfo = info
        loadedAt = ProcessInfo.processInfo.systemUptime
        return info
    }

    func synthesize(text: String, promptID: String, warmup: Bool, sessionID: String,
                    performance: PerformanceContext? = nil, saveAudio: Bool = true) async throws -> RenderedSpeech {
        guard var info = modelInfo else { throw VoiceError.noModel }
        if performance != nil { info.quantizationConfig = nil } // Full export metadata is recorded once in the bundle.
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { throw VoiceError.emptyText }
        guard input.count <= 500 else { throw VoiceError.tooLong }
        try Task.checkCancellation()
        let thermal = Experiment.thermalState()
        if let etModel {
            let before = ProcessSnapshot.capture()
            let start = ProcessInfo.processInfo.systemUptime
            let rendered = try etModel.synthesize(input, seed: 42)
            let elapsed = ProcessInfo.processInfo.systemUptime - start
            let after = ProcessSnapshot.capture()
            try Task.checkCancellation()
            let samples = rendered.samples
            guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else { throw VoiceError.invalidAudio }
            let id = UUID()
            let filename = id.uuidString + ".wav"
            let url = try ReportStore.sessionDirectory(sessionID).appendingPathComponent(filename)
            var measurement = Measurement(
                id: id, timestamp: Date(), model: info, promptID: promptID, text: input,
                voice: Experiment.voice, speed: 1.0, seed: 42,
                firstSynthesisAfterLoad: synthesisIndex == 0, warmup: warmup,
                synthesisSeconds: elapsed, audioSeconds: Double(samples.count) / Double(info.sampleRate),
                samples: samples.count, peakMLXActiveBytes: nil, activeMLXBytes: nil, cacheMLXBytes: nil,
                thermalState: thermal,
                clippedFraction: Double(samples.lazy.filter { abs($0) >= 1 }.count) / Double(samples.count),
                wavFilename: filename, chunkCount: rendered.chunks, noiseAlgorithm: "SplitMix64 + BoxMuller")
            synthesisIndex += 1
            measurement.audioSaved = saveAudio
            measurement.performance = makePerformance(performance, before: before, after: after)
            if saveAudio { try ReportStore.writeWAV(samples: samples, sampleRate: info.sampleRate, to: url) }
            return RenderedSpeech(measurement: measurement, wavURL: url)
        }
        guard let model else { throw VoiceError.noModel }
        Stream.gpu.synchronize()
        Memory.peakMemory = 0
        let before = ProcessSnapshot.capture()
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
        let after = ProcessSnapshot.capture()
        let memory = Memory.snapshot()
        try Task.checkCancellation()
        guard !samples.isEmpty, samples.allSatisfy({ $0.isFinite }) else { throw VoiceError.invalidAudio }
        let id = UUID()
        let filename = id.uuidString + ".wav"
        let url = try ReportStore.sessionDirectory(sessionID).appendingPathComponent(filename)
        var measurement = Measurement(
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
        measurement.audioSaved = saveAudio
        measurement.performance = makePerformance(performance, before: before, after: after)
        // File writing and playback are outside the synthesis timer.
        if saveAudio { try ReportStore.writeWAV(samples: samples, sampleRate: info.sampleRate, to: url) }
        return RenderedSpeech(measurement: measurement, wavURL: url)
    }

    private func makePerformance(_ context: PerformanceContext?, before: ProcessSnapshot, after: ProcessSnapshot) -> PerformanceSample? {
        guard let context else { return nil }
        return PerformanceSample(context: context, footprintBeforeBytes: before.footprintBytes,
            footprintAfterBytes: after.footprintBytes, residentAfterBytes: after.residentBytes,
            lifetimePeakRSSBytes: after.lifetimePeakRSSBytes,
            userCPUSeconds: after.userCPUSeconds - before.userCPUSeconds,
            systemCPUSeconds: after.systemCPUSeconds - before.systemCPUSeconds,
            thermalStateAfter: Experiment.thermalState(),
            secondsSinceModelLoad: ProcessInfo.processInfo.systemUptime - loadedAt)
    }

    private func makeFP16Checkpoint(source: URL, destination: URL) throws {
        let files = FileManager.default
        try files.createDirectory(at: destination, withIntermediateDirectories: true)
        for url in try files.contentsOfDirectory(at: source, includingPropertiesForKeys: nil) {
            if url.pathExtension == "safetensors" { continue }
            let target = destination.appendingPathComponent(url.lastPathComponent)
            if !files.fileExists(atPath: target.path) { try files.copyItem(at: url, to: target) }
        }
        let weights = try MLX.loadArrays(url: weightFile(in: source))
        let converted = weights.mapValues { $0.dtype.isFloatingPoint && !$0.dtype.isComplex ? $0.asType(.float16) : $0 }
        // Save last: its presence is the marker for a complete local conversion.
        let temporary = destination.appendingPathComponent("conversion-temp.safetensors")
        try MLX.save(arrays: converted, url: temporary)
        try files.moveItem(at: temporary, to: destination.appendingPathComponent("model.safetensors"))
    }

    private func fileHash(_ url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let block = try file.read(upToCount: 1024 * 1024), !block.isEmpty { hash.update(data: block) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func weightFile(in directory: URL) throws -> URL {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" && !$0.lastPathComponent.contains("conversion-temp") }
        guard files.count == 1, let file = files.first else { throw VoiceError.wrongModel }
        return file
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
