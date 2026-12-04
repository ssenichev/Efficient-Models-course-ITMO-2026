# Материалы к защите

- Код и основной README: project/tts в ветке codex/tts-project-plan.
- Презентация: slides/project-report.html и slides/project-report.pdf, 40 страниц; источник slides/content.json.
- Основной отчёт: reports/EXECUTORCH_APPLE_RESULTS.md.
- Таблица GPU / CPU / INT8 и raw JSON/CSV: reports/NATIVE_RESULTS.md и reports/data/.
- Качественная проверка: reports/EXPERT_LISTENING.md, один слушатель и три пары.
- Воспроизведение: docs/EXECUTORCH.md, uv.lock и Swift Package.resolved.
- WAV и .pte на Mac: artifacts/native-mac, artifacts/native-ios, artifacts/VoiceLabET.

Формулировка результата: реализован text → Kokoro → ExecuTorch → XNNPACK CPU →
waveform pipeline в FP32 и mixed INT8 на Mac и iPhone, рядом с MLX GPU.
INT8 уменьшает compiled program на 65.6%, но улучшение RTF наблюдалось только
на Mac. На iPhone INT8 медленнее, а слушатель слышит существенные артефакты.
Текущую схему нельзя представлять как сохраняющую качество.

Сравнение GPU / CPU включает разные реализации / адаптации графа. Неизменённый
original eager PyTorch отдельно не измерен; энергия, полный footprint,
потоковая TTFA и устойчивость между сессиями не установлены. ExecuTorch
используется по согласованию как замена PyTorch Mobile. Это учебная качественная
проверка, не многослушательский MOS.

Перед показом открыть PDF или HTML (вёрстка проверена через Chrome), подготовить демо
и выбрать FP32 CPU либо MLX для слышимого демо. Прогрев исключает первую
компиляцию из показанной latency, но не отменяет стоимость подготовки.
