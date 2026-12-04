# Статус VoiceLab: 4 декабря 2026

Реализованы MLX/Metal GPU и ExecuTorch 1.5.0/XNNPACK CPU в одном SwiftUI app.

| Компонент | Проверка |
|---|---|
| MLX original / mixed 8-bit на Mac | Нативный Release, 18 фиксированных запросов каждого |
| MLX mixed 8-bit на iPhone | Нативный Release, новый прогон 18 запросов |
| ExecuTorch FP32 / mixed INT8 на Mac | Нативный Release, 18 запросов каждого |
| ExecuTorch FP32 / mixed INT8 на iPhone | Нативный Release на физическом устройстве, 18 запросов каждого |
| Экспорт с нуля | Два реальных .pte, manifest/SHA256, runtime self-checks |
| Размер программ | 310.324 / 106.625 MiB, INT8 меньше на 65.64% |
| CPU RTF Mac | FP32 0.0764 / INT8 0.0716 |
| CPU RTF iPhone | FP32 0.1258 / INT8 0.1425; INT8 медленнее |
| Проверка нативных WAV | 133 файла, mono 24 kHz, finite, без clipping |
| ASR proxy | WER 0 на небольшом наборе; не экспертное качество |
| Человеческое прослушивание | Получены предпочтения 1 слушателя: FP32 во всех 3 парах; INT8 с артефактами |
| 4-bit / ANE / offline / энергия | Не проверены / ANE не используется |

Полный анализ: [EXECUTORCH_APPLE_RESULTS.md](EXECUTORCH_APPLE_RESULTS.md).
Все числа основной новой таблицы — нативные Apple-измерения. Linux smoke test
сохранён отдельно; ранний MLX-пилот 3 декабря — в LOCAL_ANALYSIS.md.

Xcode build macOS/iOS и автоматический devicectl run выполнены агентом через
SSH. Для iOS подпись выполнена в локальном Terminal-контексте Mac; пароли
и private keys в исходниках отсутствуют. Замеры выполнены после сборки.

Получены качественные оценки слушателя (EXPERT_LISTENING.md).
Материалы опубликованы в [ветке codex/tts-project-plan](https://github.com/ssenichev/Efficient-Models-course-ITMO-2026/tree/codex/tts-project-plan/project/tts).
Код, README, raw результаты и 40-слайдовая презентация доступны в репозитории.
PR автоматически не создан: GitHub integration вернул 403, gh API — 401;
Git push выполнен через уже настроенный доступ Mac. Для review / слияния:
[создать PR](https://github.com/ssenichev/Efficient-Models-course-ITMO-2026/compare/main...codex/tts-project-plan?expand=1).

Презентация пересобрана в автономный HTML и экспортирована в PDF (40 страниц).
Все тексты, заметки, источники и порядок сверены с исходником. HTML проверен
офлайн в Chrome 146.0.7680.76: клавиатура, кнопки, обзор и увеличение графика.
Каждая PDF-страница отрендерена PyMuPDF 1.26.7 и просмотрена; обрезаний и
наложений не обнаружено. Протокол: slides/validation.json. PPTX оставлен архивом.
Замечания к историческим заметкам: slides/REVIEW_NOTES.md.
Точка продолжения: docs/EXECUTORCH_NEXT.md.
