import CryptoKit
import Foundation
import ExecuTorch
import MLXAudioTTS

/// Owned exclusively by SpeechEngine's actor. All ExecuTorch calls are serialized there.
final class ETKokoro {
    struct Manifest: Decodable {
        struct Source: Decodable { let repository: String; let revision: String }
        struct Variant: Decodable { let path: String; let sha256: String; let bytes: Int64 }
        let schemaVersion: Int
        let runtimeVersion: String
        let backend: String
        let source: Source
        let sampleRate: Int
        let samplesPerFrame: Int
        let maxPhonemes: Int
        let maxFrames: Int
        let styleDim: Int
        let styleRows: Int
        let files: [String: String]
        let variants: [String: Variant]
    }

    let manifest: Manifest
    private(set) var info: ModelInfo
    private let module: ExecuTorch.Module
    private let processor = KokoroMultilingualProcessor()
    private let vocab: [String: Int64]
    private let voice: [Float]

    static func load(_ preset: ModelPreset) async throws -> ETKokoro {
        let started = ProcessInfo.processInfo.systemUptime
        guard let root = Bundle.main.resourceURL?.appendingPathComponent("ExecuTorch", isDirectory: true),
              FileManager.default.fileExists(atPath: root.appendingPathComponent("manifest.json").path) else {
            throw ETError.message("Не найдены модели ExecuTorch. Выполните scripts/prepare_executorch.sh и scripts/install_et_assets.sh, затем пересоберите приложение.")
        }
        let loaded = try ETKokoro(root: root, preset: preset, started: started)
        try await loaded.processor.prepare(for: "en-us")
        loaded.info.loadSeconds = ProcessInfo.processInfo.systemUptime - started
        return loaded
    }

    private init(root: URL, preset: ModelPreset, started: Double) throws {
        let manifestURL = root.appendingPathComponent("manifest.json")
        let manifestData = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        let precision = preset == .etINT8 ? "int8" : "fp32"
        guard manifest.schemaVersion == 1, manifest.runtimeVersion == "1.5.0",
              manifest.backend == "XNNPACK CPU", manifest.sampleRate == 24000,
              manifest.samplesPerFrame == 600, manifest.styleDim == 256, manifest.styleRows == 510,
              (96...512).contains(manifest.maxPhonemes), (2...2400).contains(manifest.maxFrames),
              let variant = manifest.variants[precision] else {
            throw ETError.message("Неподдерживаемый bundle ExecuTorch или отсутствует выбранная точность.")
        }
        for (relative, digest) in manifest.files.merging([variant.path: variant.sha256], uniquingKeysWith: { _, new in new }) {
            let file = try Self.path(root: root, relative: relative)
            guard try Self.fileHash(file) == digest else {
                throw ETError.message("Повреждён файл модели: \(relative). Повторите установку bundle.")
            }
        }
        let configURL = root.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        guard let config = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
              let rawVocab = config["vocab"] as? [String: Int] else {
            throw ETError.message("Не найден словарь Kokoro в config.json.")
        }
        vocab = rawVocab.mapValues(Int64.init)
        let voiceData = try Data(contentsOf: root.appendingPathComponent("voices/af_heart.bin"))
        guard voiceData.count == 510 * 256 * MemoryLayout<Float>.size else {
            throw ETError.message("Неверный размер voice embedding.")
        }
        voice = voiceData.withUnsafeBytes { raw in
            stride(from: 0, to: raw.count, by: 4).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
            }
        }
        self.manifest = manifest
        let loadedModule = ExecuTorch.Module(filePath: try Self.path(root: root, relative: variant.path).path, loadMode: .mmap)
        try loadedModule.load("predict")
        try loadedModule.load("vocode")
        module = loadedModule
        let object = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any]
        let variants = object?["variants"] as? [String: [String: Any]]
        let quant = variants?[precision]?["quantization"]
        let quantText = quant.flatMap { try? JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]) }
            .flatMap { String(data: $0, encoding: .utf8) }
        info = ModelInfo(repository: manifest.source.repository, checkpointLabel: preset.label,
                         revision: manifest.source.revision,
                         configSHA256: SHA256.hash(data: configData).map { String(format: "%02x", $0) }.joined(),
                         quantizationConfig: quantText, modelFilesBytes: variant.bytes + Int64(voiceData.count + configData.count),
                         loadSeconds: ProcessInfo.processInfo.systemUptime - started, sampleRate: manifest.sampleRate,
                         runtime: "ExecuTorch", backend: "XNNPACK CPU", runtimeVersion: "1.5.0",
                         artifactSHA256: variant.sha256)
    }

    func synthesize(_ text: String, seed: UInt64) throws -> (samples: [Float], chunks: Int) {
        let phonemes = try processor.process(text: text, language: "en-us")
        let chunks = Self.chunks(phonemes, limit: manifest.maxPhonemes - 2)
        guard !chunks.isEmpty else { throw ETError.message("G2P не вернул фонемы.") }
        var random = ETNoise(seed: seed)
        var samples = [Float]()
        for chunk in chunks {
            try Task.checkCancellation()
            let symbols = chunk.unicodeScalars.map(String.init)
            let ids = [Int64(0)] + symbols.compactMap { vocab[$0] } + [Int64(0)]
            guard ids.count >= 3, ids.count <= manifest.maxPhonemes else {
                throw ETError.message("Нет поддерживаемых фонем или превышена длина входа.")
            }
            let row = min(max(symbols.count - 1, 0), 509)
            let ref = Tensor<Float>(Array(voice[(row * 256)..<((row + 1) * 256)]), shape: [1, 256])
            let predictInputs: [ValueConvertible] = [Tensor<Int64>(ids, shape: [1, ids.count]), ref, Tensor<Float>([1])]
            let result: [Value] = try module.execute("predict", predictInputs)
            guard result.count == 3, let d: Tensor<Float> = result[0].tensor(),
                  let t: Tensor<Float> = result[1].tensor(), let duration: Tensor<Int64> = result[2].tensor() else {
                throw ETError.message("Неожиданный выход predict.")
            }
            let durations = duration.withUnsafeBytes { Array($0) }
            guard durations.count == ids.count, durations.allSatisfy({ $0 >= 1 && $0 <= Int64(manifest.maxFrames) }) else {
                throw ETError.message("Предиктор вернул некорректные длительности.")
            }
            let frames = durations.reduce(0) { $0 + Int($1) }
            guard frames <= manifest.maxFrames else {
                throw ETError.message("Фраза превышает лимит \(manifest.maxFrames) кадров. Используйте более короткий текст.")
            }
            var alignment = [Float](repeating: 0, count: ids.count * frames)
            var offset = 0
            for (index, count) in durations.enumerated() {
                for frame in offset..<(offset + Int(count)) { alignment[index * frames + frame] = 1 }
                offset += Int(count)
            }
            let initial = (0..<9).map { _ in Float(random.uniform()) }
            let noise = (0..<(9 * 600 * frames)).map { _ in random.normal() }
            // Copies own the predictor outputs before executing another method.
            let vocodeInputs: [ValueConvertible] = [d.copy(), t.copy(),
                Tensor<Float>(alignment, shape: [1, ids.count, frames]), ref,
                Tensor<Float>(initial, shape: [1, 9]), Tensor<Float>(noise, shape: [1, 9, frames * 600])]
            let outputs: [Value] = try module.execute("vocode", vocodeInputs)
            guard outputs.count == 1, let waveform: Tensor<Float> = outputs[0].tensor() else {
                throw ETError.message("Неожиданный выход vocode.")
            }
            let audio = waveform.withUnsafeBytes { Array($0) }
            guard audio.count == frames * 600, audio.allSatisfy({ $0.isFinite }) else {
                throw ETError.message("ExecuTorch вернул некорректное аудио.")
            }
            samples.append(contentsOf: audio)
        }
        return (samples, chunks.count)
    }

    static func chunks(_ text: String, limit: Int) -> [String] {
        var remaining = text.unicodeScalars.map(String.init)
        var result = [String]()
        while !remaining.isEmpty {
            while remaining.first == " " { remaining.removeFirst() }
            if remaining.isEmpty { break }
            var end = min(limit, remaining.count)
            if end < remaining.count, let space = remaining[..<end].lastIndex(of: " "), space > 0 { end = space }
            result.append(remaining[..<end].joined())
            remaining.removeFirst(end)
        }
        return result
    }

    private static func path(root: URL, relative: String) throws -> URL {
        let path = root.appendingPathComponent(relative).resolvingSymlinksInPath().standardizedFileURL
        guard !relative.hasPrefix("/"), path.path.hasPrefix(root.resolvingSymlinksInPath().standardizedFileURL.path + "/") else {
            throw ETError.message("Неверный путь в manifest.")
        }
        return path
    }

    private static func fileHash(_ url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let block = try file.read(upToCount: 1024 * 1024), !block.isEmpty { hash.update(data: block) }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

enum ETError: LocalizedError {
    case message(String)
    var errorDescription: String? { if case .message(let message) = self { return message }; return nil }
}

/// Deterministic CPU noise. Same algorithm/seed within Apple runs, not PyTorch/MLX RNG parity.
private struct ETNoise {
    var state: UInt64
    var spare: Float?
    init(seed: UInt64) { state = seed }
    mutating func uniform() -> Double {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        z ^= z >> 31
        return (Double(z >> 11) + 0.5) / 9007199254740992.0
    }
    mutating func normal() -> Float {
        if let value = spare { spare = nil; return value }
        let radius = sqrt(-2 * log(uniform()))
        let angle = 2 * Double.pi * uniform()
        spare = Float(radius * sin(angle))
        return Float(radius * cos(angle))
    }
}
