# Дизайн нативного эксперимента

> Это прежний протокол / план. Актуальная серия из 90 фраз и пять проходов описана в [PERFORMANCE.md](PERFORMANCE.md); текущие результаты — в [PERFORMANCE_RESULTS.md](../reports/PERFORMANCE_RESULTS.md).

4 декабря 2026: Release, 6 английских фраз × 3 повтора, af_heart, speed 1,
seed 42, один warmup на условие. Mac17,2: MLX original / 8-bit и ExecuTorch
FP32 / mixed INT8; iPhone18,3: MLX 8-bit и оба CPU-варианта.

Таймер включает G2P, alignment, шум, runtime и готовность host samples;
загрузка, SHA-проверка, WAV I/O и playback исключены. Warmup, первый синтез
и custom исключаются из таблицы. RTF aggregate = sum(synthesis) / sum(audio).
Пул Apple runtime стандартный; Linux benchmark с 4 потоками хранится отдельно.

Порядок режимов фиксирован, независимые sessions не повторены. Все записи
thermal state nominal. При фиксированном seed WAV повторов внутри условия
одинаковы; 18 записей не означают 18 уникальных текстов.

Сравнение CPU FP32 / INT8 использует общий Swift frontend и noise algorithm.
MLX / ExecuTorch — разные реализации и адаптации. Parity с неизменённым eager
PyTorch целиком не выполнена. MLX allocator memory не равен всей RAM процесса;
для CPU это поле отсутствует. Нет energy / streaming TTFA / ANE measurements.

Raw JSON/CSV и таблица: reports/NATIVE_RESULTS.md. Анализ:
reports/EXECUTORCH_APPLE_RESULTS.md. Человеческая оценка:
reports/EXPERT_LISTENING.md. Команды: EXECUTORCH.md.
