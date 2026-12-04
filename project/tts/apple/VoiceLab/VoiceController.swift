import AVFoundation
import Combine
import Foundation
import Darwin
#if os(iOS)
import UIKit
#endif
#if os(macOS)
import AppKit
#endif

@MainActor
final class VoiceController: ObservableObject {
    @Published var selectedPreset: ModelPreset = .bf16
    @Published var text = "Hello! I am speaking directly on this device. My voice is generated locally with Kokoro."
    @Published var repeats = 1
    @Published private(set) var busy = false
    @Published private(set) var status = "Введите текст и нажмите «Озвучить»."
    @Published private(set) var error: String?
    @Published private(set) var loadedModel: ModelInfo?
    @Published private(set) var measurements: [Measurement] = []
    @Published private(set) var exportURLs: [URL] = []
    @Published private(set) var latestAudio: URL?

    let sessionID = ISO8601DateFormatter().string(from: Date())
        .replacingOccurrences(of: ":", with: "-") + "-" + String(UUID().uuidString.prefix(6))
    private let engine = SpeechEngine()
    private var task: Task<Void, Never>?
    private var player: AVAudioPlayer?
    private var loadedPreset: ModelPreset?
    private var automationStarted = false
    private var automationRequested = false
    private var automationExit = false

    var latest: Measurement? { measurements.last(where: { !$0.warmup }) }

    func speak() {
        let input = text
        start {
            try await self.ensureModel()
            self.status = "Создаю аудио…"
            let result = try await self.engine.synthesize(
                text: input, promptID: "custom", warmup: false, sessionID: self.sessionID)
            try Task.checkCancellation()
            try self.accept(result)
            try self.play(result.wavURL)
            self.status = String(format: "Готово: %.2f с синтеза → %.2f с аудио.",
                                 result.measurement.synthesisSeconds, result.measurement.audioSeconds)
        }
    }

    func benchmark() {
        let count = repeats
        start {
            try await self.performBenchmark(count: count)
        }
    }

    func runAutomationIfRequested() {
        guard !automationStarted else { return }
        automationStarted = true
        automationExit = CommandLine.arguments.contains("--benchmark-exit")
        do {
            guard let plan = try BenchmarkLaunch.parse(CommandLine.arguments) else { return }
            automationRequested = true
            start {
                for preset in plan.presets {
                    self.selectedPreset = preset
                    self.repeats = plan.repeats
                    self.console("VOICELAB_PRESET=\(preset.rawValue)")
                    try await self.performBenchmark(count: plan.repeats)
                }
                let report = try ReportStore.sessionDirectory(self.sessionID).appendingPathComponent("results.json")
                self.console("VOICELAB_REPORT=\(report.path)")
                self.console("VOICELAB_COMPLETE=\(self.measurements.count)")
                if plan.exitWhenFinished { Darwin.exit(0) }
            }
        } catch {
            self.error = error.localizedDescription
            console("VOICELAB_ERROR=\(error.localizedDescription)")
            if automationExit { Darwin.exit(1) }
        }
    }

    private func performBenchmark(count: Int) async throws {
        try await ensureModel()
        status = "Прогрев…"
        let warmup = try await engine.synthesize(
            text: "Your local assistant is ready.", promptID: "warmup", warmup: true, sessionID: sessionID)
        try accept(warmup)
        for pass in 0..<count {
            for (index, prompt) in Experiment.prompts.enumerated() {
                try Task.checkCancellation()
                status = "Прогон \(pass + 1)/\(count), фраза \(index + 1)/\(Experiment.prompts.count)…"
                let result = try await engine.synthesize(
                    text: prompt.text, promptID: prompt.id, warmup: false, sessionID: sessionID)
                try accept(result)
                if automationRequested {
                    console("VOICELAB_MEASUREMENT=\(selectedPreset.rawValue),\(prompt.id),\(result.measurement.synthesisSeconds),\(result.measurement.audioSeconds)")
                }
            }
        }
        status = "Прогон завершён. Можно экспортировать JSON, CSV и WAV."
    }

    private func console(_ line: String) {
        FileHandle.standardOutput.write(Data((line + "\n").utf8))
    }

    func replay() {
        guard let latestAudio else { return }
        do { try play(latestAudio) }
        catch { self.error = error.localizedDescription }
    }

    func stop() {
        task?.cancel()
        player?.stop()
    }

    #if os(macOS)
    func showResultsFolder() {
        do {
            let root = try ReportStore.resultsDirectory()
            NSWorkspace.shared.open(root)
        } catch {
            self.error = error.localizedDescription
        }
    }

    func saveResultsToFolder() {
        guard !busy else { return }
        do {
            let source = try ReportStore.exportableSession(preferredID: sessionID)
            let panel = NSOpenPanel()
            panel.title = "Сохранить результаты VoiceLab"
            panel.message = "В выбранной папке появится папка VoiceLab с JSON, CSV и всеми WAV выбранной сессии."
            panel.prompt = "Сохранить сюда"
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.canCreateDirectories = true
            panel.allowsMultipleSelection = false
            panel.directoryURL = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
            guard panel.runModal() == .OK, let selectedFolder = panel.url else { return }
            self.error = nil
            let destination = try ReportStore.copySession(source, into: selectedFolder)
            status = "Результаты сохранены: \(destination.path)"
            NSWorkspace.shared.activateFileViewerSelecting([destination])
        } catch {
            self.error = "Не удалось сохранить результаты: \(error.localizedDescription)"
        }
    }
    #endif

    private func ensureModel() async throws {
        guard loadedPreset != selectedPreset else { return }
        loadedModel = nil
        loadedPreset = nil
        status = selectedPreset.isExecuTorch
            ? "Загрузка локального \(selectedPreset.label) и подготовка английского G2P…"
            : "Загрузка \(selectedPreset.label). Первый запуск скачивает модель и словари…"
        loadedModel = try await engine.load(selectedPreset)
        loadedPreset = selectedPreset
        try Task.checkCancellation()
    }

    private func accept(_ rendered: RenderedSpeech) throws {
        measurements.append(rendered.measurement)
        if !rendered.measurement.warmup { latestAudio = rendered.wavURL }
        exportURLs = try ReportStore.writeReport(sessionID: sessionID, measurements: measurements)
    }

    private func play(_ url: URL) throws {
        #if os(iOS)
        try AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio)
        try AVAudioSession.sharedInstance().setActive(true)
        #endif
        player = try AVAudioPlayer(contentsOf: url)
        player?.prepareToPlay()
        guard player?.play() == true else { throw VoiceError.audioBuffer }
    }

    private func start(_ operation: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        error = nil
        busy = true
        player?.stop()
        task = Task { @MainActor in
            #if os(iOS)
            UIApplication.shared.isIdleTimerDisabled = true
            #endif
            defer {
                busy = false
                task = nil
                #if os(iOS)
                UIApplication.shared.isIdleTimerDisabled = false
                #endif
            }
            do {
                try await operation()
            } catch is CancellationError {
                status = "Остановлено. Уже готовые результаты сохранены."
                if automationRequested {
                    console("VOICELAB_ERROR=cancelled")
                    if automationExit { Darwin.exit(2) }
                }
            } catch {
                self.error = error.localizedDescription
                status = "Запуск остановился. Скопируйте текст ошибки для диагностики."
                if automationRequested {
                    console("VOICELAB_ERROR=\(error.localizedDescription)")
                    if automationExit { Darwin.exit(1) }
                }
            }
        }
    }
}
