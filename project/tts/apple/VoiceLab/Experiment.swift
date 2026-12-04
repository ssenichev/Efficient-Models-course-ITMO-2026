import Foundation
import Darwin
import CryptoKit

enum ModelPreset: String, CaseIterable, Identifiable, Codable, Sendable {
    case bf16 = "mlx-community/Kokoro-82M-bf16"
    case fp16 = "voicelab/Kokoro-82M-fp16"
    case eightBit = "mlx-community/Kokoro-82M-8bit"
    case fourBit = "mlx-community/Kokoro-82M-4bit"
    case etFP32 = "executorch/xnnpack/fp32"
    case etINT8 = "executorch/xnnpack/int8"

    var id: String { rawValue }
    var label: String {
        switch self {
        case .bf16: "MLX original F32"
        case .fp16: "MLX FP16 (derived weights)"
        case .eightBit: "MLX mixed 8-bit"
        case .fourBit: "MLX mixed 4-bit"
        case .etFP32: "ExecuTorch FP32 · CPU"
        case .etINT8: "ExecuTorch INT8 · CPU"
        }
    }
    var isExecuTorch: Bool { self == .etFP32 || self == .etINT8 }
    var modelRepository: String { self == .fp16 ? ModelPreset.bf16.rawValue : rawValue }
}

struct ModelInfo: Codable, Sendable {
    let repository: String
    let checkpointLabel: String
    let revision: String?
    let configSHA256: String?
    var quantizationConfig: String?
    let modelFilesBytes: Int64
    var loadSeconds: Double
    let sampleRate: Int
    var runtime: String? = nil
    var backend: String? = nil
    var runtimeVersion: String? = nil
    var artifactSHA256: String? = nil
    var parameterDTypeElements: [String: Int]? = nil
    var parameterBytes: Int64? = nil
    var processAfterLoad: ProcessSnapshot? = nil
}

struct Measurement: Codable, Identifiable, Sendable {
    let id: UUID
    let timestamp: Date
    let model: ModelInfo
    let promptID: String
    let text: String
    let voice: String
    let speed: Float
    let seed: UInt64
    let firstSynthesisAfterLoad: Bool
    let warmup: Bool
    let synthesisSeconds: Double
    let audioSeconds: Double
    let samples: Int
    let peakMLXActiveBytes: Int?
    let activeMLXBytes: Int?
    let cacheMLXBytes: Int?
    let thermalState: String
    let clippedFraction: Double
    let wavFilename: String
    var chunkCount: Int? = nil
    var noiseAlgorithm: String? = nil
    var performance: PerformanceSample? = nil
    var audioSaved: Bool? = nil

    var rtf: Double { synthesisSeconds / audioSeconds }
}

struct RenderedSpeech: Sendable {
    let measurement: Measurement
    let wavURL: URL
}

struct SessionReport: Codable, Sendable {
    let schemaVersion: Int
    let sessionID: String
    let createdAt: Date
    let platform: String
    let hardware: String
    let operatingSystem: String
    let physicalMemoryBytes: UInt64
    let buildConfiguration: String
    let runtime: String
    let backend: String
    let mlxAudioRevision: String
    let mlxVersion: String
    let timingScope: String
    let memoryDefinition: String
    let measurements: [Measurement]
    var benchmark: BenchmarkMetadata? = nil
}

enum Experiment {
    static let audioRevision = "df2a2546705f50ca267037702a34cd63aa6e35a6"
    static let mlxVersion = "0.33.0"
    static let voice = "af_heart"
    static let prompts: [(id: String, text: String)] = [
        ("short", "Hello! Your local assistant is ready."),
        ("question", "Would you like me to read the next message?"),
        ("numbers", "Your meeting starts at three thirty in room twenty four."),
        ("names", "Elizabeth and Jonathan are waiting in Cambridge."),
        ("medium", "This answer was generated and spoken entirely on your device, without sending the text to a speech service."),
        ("long", "Here is the summary of your schedule. Start with the project review in the morning, leave enough time for lunch, and finish the day by checking the results of the experiment.")
    ]

    static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    static func hardware() -> String {
        #if os(macOS)
        var size = 0
        if sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 {
            var bytes = [CChar](repeating: 0, count: size)
            let result = bytes.withUnsafeMutableBytes { buffer in
                sysctlbyname("hw.model", buffer.baseAddress, &size, nil, 0)
            }
            if result == 0 { return String(cString: bytes) }
        }
        #endif
        var info = utsname()
        uname(&info)
        let capacity = MemoryLayout.size(ofValue: info.machine)
        return withUnsafePointer(to: &info.machine) {
            $0.withMemoryRebound(to: CChar.self, capacity: capacity) {
                String(cString: $0)
            }
        }
    }

    static func report(sessionID: String, measurements: [Measurement]) -> SessionReport {
        #if os(iOS)
        let platform = "iOS"
        #else
        let platform = "macOS"
        #endif
        #if DEBUG
        let configuration = "Debug"
        #else
        let configuration = "Release"
        #endif
        var report = SessionReport(
            schemaVersion: measurements.contains(where: { $0.performance != nil }) ? 3 : 2,
            sessionID: sessionID, createdAt: Date(),
            platform: platform, hardware: hardware(),
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString,
            physicalMemoryBytes: ProcessInfo.processInfo.physicalMemory,
            buildConfiguration: configuration, runtime: "see measurement.model.runtime", backend: "see measurement.model.backend",
            mlxAudioRevision: audioRevision, mlxVersion: mlxVersion,
            timingScope: "text -> fully materialized host Float32 samples; excludes model loading, WAV writing, playback",
            memoryDefinition: "MLX allocator counters apply only to MLX; performance.footprint* and resident* are boundary samples from TASK_VM_INFO; lifetimePeakRSSBytes is Darwin getrusage.ru_maxrss including load/warmup",
            measurements: measurements)
        if let plan = try? BenchmarkLaunch.parse(CommandLine.arguments), plan.performanceCorpus,
           let data = try? PerformanceCorpus.data() {
            report.benchmark = BenchmarkMetadata(corpus: "performance-v1",
                corpusSHA256: SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
                uniquePrompts: min(plan.limit ?? 90, 90), repeats: plan.repeats, audioSaved: plan.saveAudio,
                ordering: "deterministic Fisher-Yates, seed 20261204 + pass",
                warmup: "one first prompt from each length bucket; excluded")
        }
        return report
    }
}
