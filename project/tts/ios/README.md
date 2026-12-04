# iPhone: VoiceLab на MLX

Общий SwiftUI app для Mac/iPhone находится в `../apple/VoiceLab`.
Актуальная инструкция: [START.md](../docs/START.md).

Нужны Xcode 26+ / Swift 6.2, iOS 18+, личная подпись и физический iPhone.
Сначала рабочая BF16-версия на Mac, затем запуск того же target на iPhone.
`bash scripts/mlx_open_xcode.sh` из корня `project/tts` генерирует и открывает проект.

Приложение выполняет нейросетевую часть через MLX/Metal GPU. Первый запуск
скачивает checkpoint и G2P; последующие проверяются без сети. Поддержаны ввод
английского текста, воспроизведение, BF16/8-bit/экспериментальный 4-bit, прогон
6 фраз, WAV/JSON/CSV export. Формального streaming playback пока нет.

Статус: приложение работает на Mac и физическом iPhone. Получен Release export
iPhone18,3 с mixed 8-bit: 6 фиксированных запросов, 29.45 s аудио за 3.824 s.
Полный разбор: [LOCAL_ANALYSIS.md](../reports/LOCAL_ANALYSIS.md).
Первый синтез существенно медленнее; офлайн-режим и экспертные оценки ещё не проверены.

Добавлено расширение ExecuTorch/XNNPACK CPU с FP32 и mixed INT8. Для него
установить bundle и пересобрать target: [EXECUTORCH.md](../docs/EXECUTORCH.md).
Новый нативный путь ещё требует проверки; прежние iPhone-цифры относятся к MLX.
