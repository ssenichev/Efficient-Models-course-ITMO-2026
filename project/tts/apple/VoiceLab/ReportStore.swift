import AVFoundation
import Foundation

enum ReportStore {
    static func resultsDirectory() throws -> URL {
        // CLI automation writes its own reports to Caches so SSH can collect them
        // without requesting access to the user's protected Documents folder.
        #if os(macOS)
        let directory: FileManager.SearchPathDirectory = CommandLine.arguments.contains("--benchmark-presets")
            ? .cachesDirectory : .documentDirectory
        #else
        let directory: FileManager.SearchPathDirectory = .documentDirectory
        #endif
        let root = FileManager.default.urls(for: directory, in: .userDomainMask)[0]
            .appendingPathComponent("VoiceLab", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    static func sessionDirectory(_ sessionID: String) throws -> URL {
        let root = try resultsDirectory().appendingPathComponent(sessionID, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    /// Also finds results from before an app restart. No old session is rewritten.
    static func exportableSession(preferredID: String) throws -> URL {
        let root = try resultsDirectory()
        let preferred = root.appendingPathComponent(preferredID, isDirectory: true)
        let files = FileManager.default
        if files.fileExists(atPath: preferred.appendingPathComponent("results.json").path) {
            return preferred
        }
        let sessions = try files.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
            .filter { url in
                (try? url.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true
                    && files.fileExists(atPath: url.appendingPathComponent("results.json").path)
            }
            // Session names start with an ISO timestamp, so this selects the latest.
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
        guard let latest = sessions.first else { throw VoiceError.noResults }
        return latest
    }

    static func copySession(_ source: URL, into selectedFolder: URL) throws -> URL {
        let scoped = selectedFolder.startAccessingSecurityScopedResource()
        defer { if scoped { selectedFolder.stopAccessingSecurityScopedResource() } }
        let sourcePath = source.resolvingSymlinksInPath().standardizedFileURL.path
        let selectedPath = selectedFolder.resolvingSymlinksInPath().standardizedFileURL.path
        guard selectedPath != sourcePath, !selectedPath.hasPrefix(sourcePath + "/") else {
            throw VoiceError.exportInsideSource
        }
        let files = FileManager.default
        let name = "VoiceLab-" + source.lastPathComponent
        var destination = selectedFolder.appendingPathComponent(name, isDirectory: true)
        var suffix = 2
        while files.fileExists(atPath: destination.path) {
            destination = selectedFolder.appendingPathComponent("\(name)-\(suffix)", isDirectory: true)
            suffix += 1
        }
        try files.copyItem(at: source, to: destination)
        return destination
    }

    static func writeWAV(samples: [Float], sampleRate: Int, to url: URL) throws {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate), channels: 1, interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)),
              let channel = buffer.floatChannelData?[0] else {
            throw VoiceError.audioBuffer
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { source in
            if let base = source.baseAddress { channel.update(from: base, count: source.count) }
        }
        let file = try AVAudioFile(forWriting: url, settings: format.settings,
                                   commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
    }

    @discardableResult
    static func writeReport(sessionID: String, measurements: [Measurement]) throws -> [URL] {
        let root = try sessionDirectory(sessionID)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let json = root.appendingPathComponent("results.json")
        try encoder.encode(Experiment.report(sessionID: sessionID, measurements: measurements)).write(to: json, options: .atomic)
        let columns = ["id", "model", "revision", "prompt_id", "warmup", "first_after_load", "synthesis_s", "audio_s", "rtf", "mlx_peak_active_bytes", "thermal_state", "wav", "runtime", "backend", "checkpoint", "artifact_sha256", "chunks"]
        var lines = [columns.joined(separator: ",")]
        for row in measurements {
            lines.append([
                row.id.uuidString, row.model.repository, row.model.revision ?? "unknown", row.promptID,
                String(row.warmup), String(row.firstSynthesisAfterLoad), String(row.synthesisSeconds),
                String(row.audioSeconds), String(row.rtf), row.peakMLXActiveBytes.map(String.init) ?? "",
                row.thermalState, row.wavFilename, row.model.runtime ?? "MLX Audio Swift",
                row.model.backend ?? "MLX Metal GPU", row.model.checkpointLabel,
                row.model.artifactSHA256 ?? "", row.chunkCount.map(String.init) ?? ""
            ].map(csv).joined(separator: ","))
        }
        let table = root.appendingPathComponent("results.csv")
        try (lines.joined(separator: "\n") + "\n").write(to: table, atomically: true, encoding: .utf8)
        return [json, table] + measurements.filter { $0.audioSaved != false }.map { root.appendingPathComponent($0.wavFilename) }
    }

    private static func csv(_ value: String) -> String {
        "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
}

enum VoiceError: LocalizedError {
    case noModel, wrongModel, emptyText, tooLong, invalidAudio, audioBuffer, simulator
    case noResults, exportInsideSource
    var errorDescription: String? {
        switch self {
        case .noModel: "Сначала загрузите модель."
        case .wrongModel: "Загруженная модель не является Kokoro."
        case .emptyText: "Введите английский текст."
        case .tooLong: "Для первой версии используйте текст до 500 символов."
        case .invalidAudio: "Модель вернула пустое или некорректное аудио. Попробуйте BF16."
        case .audioBuffer: "Не удалось создать аудиобуфер."
        case .simulator: "Для MLX выберите физический iPhone или My Mac вместо iOS Simulator."
        case .noResults: "Сохранённых результатов пока нет. Сначала озвучьте текст или запустите 6 фраз."
        case .exportInsideSource: "Выберите другую папку, например «Загрузки» или «Рабочий стол»."
        }
    }
}
