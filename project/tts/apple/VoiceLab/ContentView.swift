import SwiftUI

struct ContentView: View {
    @ObservedObject var controller: VoiceController
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                header
                VStack(alignment: .leading, spacing: 14) {
                    Picker("Модель", selection: $controller.selectedPreset) {
                        ForEach(ModelPreset.allCases) { preset in
                            Text(preset.label).tag(preset)
                        }
                    }
                    .pickerStyle(.menu)
                    .disabled(controller.busy)
                    Text("Английский · голос Heart · полностью локальный синтез после загрузки")
                        .font(.caption).foregroundStyle(.secondary)
                    TextEditor(text: $controller.text)
                        .font(.body)
                        .frame(minHeight: 130)
                        .padding(8)
                        .background(Color.secondary.opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
                        .disabled(controller.busy)
                    HStack {
                        Button(action: controller.speak) {
                            Label("Озвучить", systemImage: "waveform")
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(controller.busy || controller.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        Button(action: controller.replay) {
                            Image(systemName: "play.fill")
                        }
                        .disabled(controller.latestAudio == nil || controller.busy)
                        .help("Проиграть последнее аудио")
                        if controller.busy {
                            Button("Остановить", action: controller.stop)
                        }
                    }
                }
                .padding(18)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))

                if controller.busy {
                    HStack(alignment: .top, spacing: 10) {
                        ProgressView().controlSize(.small)
                        Text(controller.status).font(.callout)
                    }
                } else {
                    Text(controller.status).font(.callout).foregroundStyle(.secondary)
                }
                if let error = controller.error {
                    Text(error).font(.callout).foregroundStyle(.red).textSelection(.enabled)
                }
                if let last = controller.latest {
                    metrics(last)
                }
                Divider()
                VStack(alignment: .leading, spacing: 12) {
                    Text("Короткий замер").font(.headline)
                    Text("Прогрев, затем 6 одинаковых фраз. Результаты и аудио сохраняются автоматически.")
                        .font(.callout).foregroundStyle(.secondary)
                    Stepper("Повторов: \(controller.repeats)", value: $controller.repeats, in: 1...3)
                        .disabled(controller.busy)
                    Button("Запустить 6 фраз", action: controller.benchmark)
                        .buttonStyle(.bordered).disabled(controller.busy)
                    #if os(macOS)
                    Button(action: controller.saveResultsToFolder) {
                        Label("Сохранить результаты в папку…", systemImage: "square.and.arrow.down")
                    }
                    .disabled(controller.busy)
                    Button(action: controller.showResultsFolder) {
                        Label("Открыть папку результатов", systemImage: "folder")
                    }
                    .disabled(controller.busy)
                    Text("В папке результатов доступны и предыдущие запуски приложения.")
                        .font(.caption).foregroundStyle(.secondary)
                    #else
                    if !controller.exportURLs.isEmpty {
                        ShareLink(items: controller.exportURLs) {
                            Label("Поделиться JSON, CSV и WAV", systemImage: "square.and.arrow.up")
                        }
                        .disabled(controller.busy)
                    }
                    #endif
                }
                if let model = controller.loadedModel {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(model.repository).font(.caption.monospaced())
                        Text("Загрузка ресурсов: \(model.loadSeconds, specifier: "%.1f") с · файлы: \(ByteCountFormatter.string(fromByteCount: model.modelFilesBytes, countStyle: .file))")
                            .font(.caption)
                        if let revision = model.revision {
                            Text("Snapshot: \(revision.prefix(12))").font(.caption.monospaced())
                        }
                    }
                    .foregroundStyle(.secondary).textSelection(.enabled)
                }
                if !controller.measurements.isEmpty {
                    DisclosureGroup("Последние результаты") {
                        ForEach(Array(controller.measurements.suffix(20).reversed())) { row in
                            HStack {
                                VStack(alignment: .leading) {
                                    Text("\(row.model.checkpointLabel) · \(row.promptID)")
                                    if row.warmup { Text("Прогрев").font(.caption).foregroundStyle(.secondary) }
                                }
                                Spacer()
                                Text("RTF \(row.rtf, specifier: "%.3f")").monospacedDigit()
                            }.font(.caption).padding(.vertical, 4)
                        }
                    }
                }
                Text("\(controller.selectedPreset.isExecuTorch ? "ExecuTorch · XNNPACK CPU" : "MLX Audio Swift · Metal GPU") · \(buildLabel)")
                    .font(.caption2).foregroundStyle(.tertiary)
            }
            .padding(22)
            .frame(maxWidth: 760)
            .frame(maxWidth: .infinity)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { controller.stop() }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 12) {
                Image(systemName: "waveform.circle.fill").font(.largeTitle).foregroundStyle(.indigo)
                Text("VoiceLab").font(.largeTitle.bold())
            }
            Text("Голос на вашем устройстве").font(.title3).foregroundStyle(.secondary)
        }
    }

    private func metrics(_ row: Measurement) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 25) {
                metric("Синтез", String(format: "%.2f с", row.synthesisSeconds))
                metric("Аудио", String(format: "%.2f с", row.audioSeconds))
                metric("RTF", String(format: "%.3f", row.rtf))
            }
            Text(row.rtf < 1 ? "Быстрее реального времени" : "Синтез занял больше времени, чем длится аудио")
                .font(.caption).foregroundStyle(.secondary)
            if let peak = row.peakMLXActiveBytes {
                Text("Пик активной памяти MLX: \(Double(peak) / 1_048_576, specifier: "%.0f") MB")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("ExecuTorch · XNNPACK CPU · память процесса отдельно не измерена")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if row.firstSynthesisAfterLoad {
                Text("Первый синтез после загрузки; может включать инициализацию вычислений.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func metric(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.bold()).monospacedDigit()
        }
    }

    private var buildLabel: String {
        #if DEBUG
        "Debug"
        #else
        "Release"
        #endif
    }
}
