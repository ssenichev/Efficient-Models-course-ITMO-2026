# VoiceLab: результаты синтеза

Измерен текст → готовые host samples; загрузка, запись WAV и playback исключены.
Прогрев и первый синтез после загрузки исключены из основной таблицы.
Произвольные запросы custom исключены; сравнивается фиксированный набор.

| Платформа / hardware | Модель / backend | Snapshot / PTE SHA | Build | N | Latency p50, s | RTF aggregate | RTF p50 | RTF p95 | Peak MLX active, MiB |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| iOS / iPhone18,3 | ExecuTorch FP32 · CPU / XNNPACK CPU | f3ff3571791e / 3fe0c7a36cfa | Release | 18 | 0.418 | 0.126 | 0.124 | 0.130 | — |
| iOS / iPhone18,3 | ExecuTorch INT8 · CPU / XNNPACK CPU | f3ff3571791e / e904304b06fc | Release | 18 | 0.469 | 0.143 | 0.140 | 0.163 | — |
| iOS / iPhone18,3 | Kokoro-82M-8bit / MLX Metal GPU | 7e173a214392 | Release | 18 | 0.413 | 0.115 | 0.108 | 0.166 | 1573.6 |
| macOS / Mac17,2 | ExecuTorch FP32 · CPU / XNNPACK CPU | f3ff3571791e / 3fe0c7a36cfa | Release | 18 | 0.264 | 0.076 | 0.076 | 0.079 | — |
| macOS / Mac17,2 | ExecuTorch INT8 · CPU / XNNPACK CPU | f3ff3571791e / e904304b06fc | Release | 18 | 0.256 | 0.072 | 0.072 | 0.078 | — |
| macOS / Mac17,2 | Kokoro-82M-8bit / MLX Metal GPU | 7e173a214392 | Release | 18 | 0.195 | 0.058 | 0.054 | 0.071 | 1889.6 |
| macOS / Mac17,2 | Kokoro-82M-bf16 / MLX Metal GPU | a71e4d38b236 | Release | 18 | 0.192 | 0.056 | 0.053 | 0.071 | 1921.3 |

## Ограничения

Малый демонстрационный набор. MLX allocator memory отличается от RAM всего процесса.
Модель с названием 8-bit/4-bit может содержать участки другой точности.
Разные backend и адаптации модели сравниваются как целые системы; это не изолированная оценка квантизации. ANE не используется.
Качество оценивается отдельным прослушиванием сохранённых WAV.
