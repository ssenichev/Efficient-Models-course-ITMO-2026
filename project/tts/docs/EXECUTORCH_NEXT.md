# Точка продолжения: расширенный performance benchmark

Актуальный протокол: [PERFORMANCE.md](PERFORMANCE.md). Новая серия и графики:
[PERFORMANCE_RESULTS.md](../reports/PERFORMANCE_RESULTS.md).

Ниже сохранена история первого CPU-запуска; это прежний набор из 6 фраз.


Нативный путь текст → Kokoro → ExecuTorch → XNNPACK CPU → речь проверен
на Mac и физическом iPhone в FP32 и mixed INT8. Это уже не блокер.
Данные и полный анализ: reports/EXECUTORCH_APPLE_RESULTS.md.

Проверенные сессии:
- Mac: 2026-12-04T11-16-10Z-25215F — 4 конфигурации, 3 повтора.
- iPhone CPU: 2026-12-04T11-23-37Z-B8E5FC — FP32 и INT8, 3 повтора.
- iPhone MLX: 2026-12-04T11-25-17Z-0C0E73 — mixed 8-bit, 3 повтора.

Исходные WAV/JSON/CSV в artifacts/native-mac и artifacts/native-ios на Mac.
В репозитории сохраняются компактные raw JSON/CSV и проверки; веса и WAV
передаются отдельными архивами. Код экспортера воспроизводит bundle с нуля.

Код и отчёты опубликованы в codex/tts-project-plan. При необходимости создать
PR и слить ветку в main перед сдачей. Качественные A/B-оценки получены:
reports/EXPERT_LISTENING.md. На Mac подготовлен artifacts/iphone-cpu-listening.zip; ratings.csv
остался шаблоном; реальные качественные отзывы сохранены отдельно в data/. Нельзя выдавать ASR proxy за экспертное прослушивание.

Повторение замеров: docs/EXECUTORCH.md. Чтобы подписать iOS app при недоступной
SSH keychain, открыть scripts/build_ios.command в локальном Terminal.
