import Foundation
import Darwin

struct ProcessSnapshot: Codable, Sendable {
    let footprintBytes: UInt64?
    let residentBytes: UInt64?
    let lifetimePeakRSSBytes: Int64
    let userCPUSeconds: Double
    let systemCPUSeconds: Double

    static func capture() -> ProcessSnapshot {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        var vm = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &vm) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return ProcessSnapshot(
            footprintBytes: status == KERN_SUCCESS ? vm.phys_footprint : nil,
            residentBytes: status == KERN_SUCCESS ? vm.resident_size : nil,
            lifetimePeakRSSBytes: Int64(usage.ru_maxrss),
            userCPUSeconds: Double(usage.ru_utime.tv_sec) + Double(usage.ru_utime.tv_usec) / 1e6,
            systemCPUSeconds: Double(usage.ru_stime.tv_sec) + Double(usage.ru_stime.tv_usec) / 1e6)
    }
}

struct PerformanceContext: Codable, Sendable {
    let pass: Int
    let requestIndex: Int
    let bucket: String
}

struct PerformanceSample: Codable, Sendable {
    let context: PerformanceContext
    let footprintBeforeBytes: UInt64?
    let footprintAfterBytes: UInt64?
    let residentAfterBytes: UInt64?
    let lifetimePeakRSSBytes: Int64
    let userCPUSeconds: Double
    let systemCPUSeconds: Double
    let thermalStateAfter: String
    let secondsSinceModelLoad: Double
}

struct BenchmarkPrompt: Codable, Sendable {
    let id: String
    let bucket: String
    let text: String
}

struct BenchmarkMetadata: Codable, Sendable {
    let corpus: String
    let corpusSHA256: String
    let uniquePrompts: Int
    let repeats: Int
    let audioSaved: Bool
    let ordering: String
    let warmup: String
}

enum PerformanceCorpus {
    static func data() throws -> Data {
        guard let url = Bundle.main.url(forResource: "performance_prompts", withExtension: "json") else {
            throw NSError(domain: "VoiceLabBenchmark", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Missing bundled performance corpus"])
        }
        return try Data(contentsOf: url)
    }

    static func prompts() throws -> [BenchmarkPrompt] {
        try JSONDecoder().decode([BenchmarkPrompt].self, from: data())
    }

    static func ordered(_ prompts: [BenchmarkPrompt], pass: Int) -> [BenchmarkPrompt] {
        // Deterministic Fisher-Yates; identical text order for every backend/device.
        var rows = prompts
        var state = UInt64(20261204 + pass)
        for index in stride(from: rows.count - 1, through: 1, by: -1) {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            rows.swapAt(index, Int(state % UInt64(index + 1)))
        }
        return rows
    }
}
