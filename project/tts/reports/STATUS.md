# VoiceLab: итоговый статус 5 декабря 2026

Основная матрица завершена: **14 условий × 450 запросов = 6300**.
Корпус — 90 уникальных английских фраз, 5 проходов. Warmup исключены.

| Условие | Mac M5 | iPhone 17 |
|---|---:|---:|
| MLX F32 GPU | 450 | 450 |
| MLX F16 GPU | 450 | 450 |
| MLX mixed W8 GPU | 450 | 450 |
| MLX mixed W4 GPU | 450 | 450 |
| ExecuTorch FP32 CPU | 450 | 450 |
| ExecuTorch mixed W8A8 CPU | 450 | 450 |
| Исходная PyTorch FP32 CPU | 450 | — |
| Исходная PyTorch FP32 MPS | 450 | — |

Нативная main-серия — 5400, дополнительные eager baseline — 900.
Поздний контроль F32 iPhone — ещё 90 запросов, отдельно от основной матрицы.
Финальный app v0.4.0 собран для macOS/iOS; все 6 моделей прошли технический
smoke на обоих устройствах (по 36 синтезов, включая warmup). 14 Python tests
прошли. Рецепты, SHA, raw JSON и SVG/PNG/PDF графики включены.

## Основные результаты

- Mac: MLX F32 к ExecuTorch FP32 CPU — 1.49× по paired RTF.
- Mac: MLX F32 к исходной PyTorch MPS — 1.07×; p99 821 / 1353 ms.
- Mac: endpoint footprint MLX / MPS 1064 / 6084 MiB; cache policy различается.
  MPS использует меньше CPU time. Энергия не измерялась.
- PTE INT8 меньше FP32 на 65.6%; к исходной eager CPU даёт 1.22× на Mac,
  при разных frontend/graph/threadpool. Качество повторно не проверялось.
- iPhone: initial F32 nominal/fair, поздние варианты serious. Поздний тот же
  F32 медленнее в 1.69×; изолированный эффект backend / битности не установлен.

Полные отчёты: [PERFORMANCE_RESULTS.md](PERFORMANCE_RESULTS.md),
[PYTORCH_REFERENCE.md](PYTORCH_REFERENCE.md), [THERMAL_RECHECK.md](THERMAL_RECHECK.md).
Основные определения / ограничения: [PERFORMANCE.md](../docs/PERFORMANCE.md).
CPU/GPU обозначают backend акустической модели; общий Swift G2P имеет MLX fallback.

## Материалы

- [README](../README.md): установка, воспроизведение и итоговая таблица.
- [HTML](../slides/project-report.html) / [PDF](../slides/project-report.pdf):
  21 слайд, предоставленная автором версия VoiceLab от 5 декабря 2026.
- [Экспертная проверка](EXPERT_LISTENING.md): прежние 3 A/B-пары одного слушателя;
  FP32 предпочли во всех трёх, INT8 имел артефакты. Нового quality/ASR benchmark нет.
- [Протокол проверки презентации](../slides/validation.json).
- Ветка: [codex/tts-project-plan](https://github.com/ssenichev/Efficient-Models-course-ITMO-2026/tree/codex/tts-project-plan/project/tts).

Ранние отчёты из 6 фраз и архивный PPTX сохранены для истории. Актуальная
презентация посвящена реализации, квантизации и результатам измерений.
