# Материалы к защите

Код / результаты находятся в `project/tts`, ветка `codex/tts-project-plan`.
Основные материалы:

- `README.md` и `docs/START.md`: запуск Mac / iPhone и воспроизведение.
- `slides/project-report.html` / `slides/project-report.pdf`: 21 слайд,
  предоставленная автором версия VoiceLab от 5 декабря 2026.
- `reports/PERFORMANCE_RESULTS.md`: 12 native условий, 5400 запросов.
- `reports/PYTORCH_REFERENCE.md`: исходная eager PyTorch CPU/MPS, ещё 900 запросов.
- `reports/THERMAL_RECHECK.md`: отдельный поздний F32-контроль iPhone, 90 запросов.
- `reports/data/`: полные raw JSON, summary CSV/JSON, SHA, build/smoke receipts.
- `reports/EXPERT_LISTENING.md`: ранее выполненная экспертная A/B-проверка.
- `docs/PAPERS.md`: подробный обзор литературы; `docs/EXECUTORCH.md`: экспорт.

Реализован native text → Kokoro → waveform на Mac / iPhone: MLX GPU с
F32/F16/mixed W8/mixed W4 и ExecuTorch FP32/mixed W8A8 CPU. ExecuTorch согласован
как замена PyTorch Mobile. Акустический граф CPU запускает настоящий .pte;
общий Swift G2P имеет MLX fallback, поэтому CPU не означает отсутствие GPU
во всём frontend. MLX использует Metal GPU; ANE не заявляется.

Что показать: реальное приложение, различия footprint / latency, размер PTE,
MPS first-pass drift и iPhone thermal drift. На Mac MLX F32 к MPS даёт около
7% по paired RTF и меньший footprint при разных cache policies. На iPhone
нагрев смешан с порядком / backend; обещать чистое ускорение по этой серии нельзя.
INT8 уменьшает программу, но прежняя экспертная проверка выявила артефакты;
performance не доказывает сохранение качества.

HTML автономный; HTML и PDF заменены на предоставленные автором файлы без изменений.
Перед защитой открыть любой
из них; большой benchmark повторять для показа не требуется. Для слышимого
демо выбрать MLX либо FP32 CPU и предварительно подготовить ресурсы.
Старый PPTX — архив прежнего отчёта, не актуальная презентация.
