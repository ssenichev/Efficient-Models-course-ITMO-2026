# Проведённые работы и следующий этап

> Это прежний протокол / план. Актуальная серия из 90 фраз и пять проходов описана в [PERFORMANCE.md](PERFORMANCE.md); текущие результаты — в [PERFORMANCE_RESULTS.md](../reports/PERFORMANCE_RESULTS.md).

1. Выбран английский Kokoro, собран общий SwiftUI app для Mac / iPhone.
2. Проверены MLX original / 8-bit, экспорт WAV / JSON и storage checkpoint.
3. На основе открытой Apache-2.0 адаптации подготовлен pinned exporter FP32 / mixed INT8.
4. Выполнены реальный PT2E/XNNPACK export, parity, Linux smoke и ASR-проверки.
5. ExecuTorch встроен в тот же app, добавлены schema 2 и автоматические замеры.
6. Нативный Release собран на Mac и iPhone. Получены 7 условий × 6 фраз × 3 повтора.
7. Проверены 133 WAV; проведена авторская качественная A/B-проверка 3 пар.
8. README, отчёты и презентация обновлены фактическими данными.

Результат: рабочие GPU и CPU pipeline. INT8 уменьшил .pte на 65.6%, дал небольшой
выигрыш Mac RTF, но оказался медленнее на iPhone и заметно хуже по звучанию.
Следующий эксперимент — изолировать predictor / vocoder при квантизации,
повторить измерения и listening на большем наборе. Streaming, LLM и русский
язык остаются расширениями. Подробнее: reports/EXECUTORCH_APPLE_RESULTS.md.
