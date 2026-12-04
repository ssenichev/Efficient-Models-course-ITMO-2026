import Foundation

/// Opt-in automation uses the same engine, prompts and report writer as the UI.
struct BenchmarkLaunch {
    let presets: [ModelPreset]
    let repeats: Int
    let exitWhenFinished: Bool

    static func parse(_ arguments: [String]) throws -> BenchmarkLaunch? {
        guard let index = arguments.firstIndex(of: "--benchmark-presets") else { return nil }
        func fail(_ message: String) -> NSError {
            NSError(domain: "VoiceLabBenchmark", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
        }
        guard arguments.indices.contains(index + 1) else { throw fail("Missing --benchmark-presets value") }
        let aliases: [String: ModelPreset] = [
            "et-fp32": .etFP32, "et-int8": .etINT8,
            "mlx-bf16": .bf16, "mlx-8bit": .eightBit, "mlx-4bit": .fourBit
        ]
        let names = arguments[index + 1].split(separator: ",").map(String.init)
        let presets = names.compactMap { aliases[$0] ?? ModelPreset(rawValue: $0) }
        guard !names.isEmpty, names.count == presets.count else { throw fail("Unknown benchmark preset") }
        var repeats = 1
        if let countIndex = arguments.firstIndex(of: "--benchmark-repeats") {
            guard arguments.indices.contains(countIndex + 1), let value = Int(arguments[countIndex + 1]),
                  (1...3).contains(value) else { throw fail("Benchmark repeats must be between 1 and 3") }
            repeats = value
        }
        return BenchmarkLaunch(presets: presets, repeats: repeats,
                               exitWhenFinished: arguments.contains("--benchmark-exit"))
    }
}
