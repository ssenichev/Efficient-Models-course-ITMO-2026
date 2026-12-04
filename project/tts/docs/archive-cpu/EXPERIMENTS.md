# Протокол экспериментов

## Матрица

| ID | Устройство | Модель/runtime | Устройство вычисления | Назначение |
|---|---|---|---|---|
| M0 | MacBook M5 | Original PyTorch FP32 | CPU | Исходный baseline |
| M1 | MacBook M5 | Original PyTorch FP32 | MPS GPU | Требуемое GPU-сравнение |
| M2 | MacBook M5 | Export-adapted PyTorch FP32 | CPU | Цена изменений графа |
| M3 | MacBook M5 | ExecuTorch FP32 | XNNPACK CPU | Цена/выигрыш runtime |
| M4 | MacBook M5 | ExecuTorch mixed INT8 | XNNPACK CPU | Выигрыш квантизации M3/M4 |
| I0 | iPhone 17 | ExecuTorch FP32 | XNNPACK CPU | Мобильный baseline |
| I1 | iPhone 17 | ExecuTorch mixed INT8 | XNNPACK CPU | Главный мобильный результат I0/I1 |
| I2 | iPhone 17 | Core ML | cpuOnly | Дополнительно: другой backend |
| I3 | iPhone 17 | Core ML | cpuAndNeuralEngine | Дополнительно: разрешён ANE |

Desktop eager INT8 — только диагностический эксперимент до M4. Он не является
артефактом для iOS. Чужой предэкспортированный INT8 — sanity check, а не наша
реализация. Для Supertonic заменить названия модели во всей матрице, не сравнивать
FP32 одной модели с INT8 другой как эффект квантизации.

## Контроль условий

Один snapshot весов, голос, speed, corpus, частота дискретизации, chunking,
max tokens и random seed. Сохранять фактические token IDs и длину phonemes,
число чанков, duration в samples, hashes конфигов. Batch size = 1. Для разных
runtime проверить эквивалентность фронтенда, а не только исходного текста.

Для CPU: отдельно 1/2/4 threads; основной вывод при одинаковом числе потоков.
Для iOS фактически проверить возможность управления threads в выбранном
API; если её нет, записать default и не утверждать, что число потоков фиксировано.
Сравнивать одинаковые Release builds и версии backend. Simulator — проверка
функциональности, не iPhone benchmark.

На Mac запускать нативно, без других тяжёлых задач и Low Power Mode. На iPhone
фиксировать версию iOS, заряд, режим питания, зарядку, temperature/thermal state,
фоновые задачи. Начинать основной прогон с nominal thermal state. Не смешивать
результаты после нагрева с холодными; sustained-прогон на несколько минут отдельно.
Чередовать FP32/INT8 в сбалансированном порядке между сессиями. Порядок фраз
внутри запуска перемешивается по зафиксированному seed.

## Метрики

- **Model latency:** готовые token/voice inputs → waveform. Нужен будущий ET runner.
- **End-to-end latency:** текст → waveform, включая normalizer/G2P/chunking.
  Desktop runner сейчас реализует именно этот вариант, без загрузки и playback.
- **RTF = synthesis_seconds / generated_audio_seconds**, меньше — лучше;
  RTF < 1 означает быстрее реального времени. Показывать p50/p95 и
  `sum(synthesis_seconds)/sum(audio_seconds)`, отдельно длительность аудио:
  укороченная/сломанная речь не считается выигрышем.
- **TTFA:** время до первого готового аудиочанка. Для non-streaming чанка это
  почти время синтеза предложения. Время до звука в динамике измерять отдельно.
- **Cold start:** новый процесс → загрузка модели → первый WAV. Не смешивать с
  прогретым latency. Текущий runner сохраняет init time, но отдельного полного
  cold-start runner пока нет.
- **Размер:** каждый `.pte`, сумма всех моделей, voice/G2P resources,
  отдельно полный app bundle и установленный размер.
- **Память:** peak RSS на Mac в отдельном процессе; на iOS peak physical footprint
  через Instruments. Это разные определения, не выдавать их за одну метрику.
- **Энергия:** только если доступен пригодный инструмент. Процент батареи за
  одну фразу не даёт достоверной энергии на запрос; energy impact — proxy.

## Повторы и статистика

Первые 3 синтеза исключаются как прогрев; по 5 измеренных повторов каждой из
24 evaluation-фраз. Для убедительного отчёта повторить кампанию в трёх независимых
сессиях после охлаждения. Bootstrap единица — фраза: сначала медиана повторов,
потом парные отношения FP32/INT8 по одинаковым фразам и 95% CI. Несколько тысяч
таймерных повторов одной фразы не заменяют разнообразие текста.

Сохранять сырые per-request записи. Не удалять неудачные фразы из отчёта:
ошибки/NaN/пустой выход — отдельный failure rate. p95 на 24 фразах нестабилен;
показывать размер выборки и распределение по длине.

## Формат артефактов

`metadata.json`, `measurements.jsonl`, `summary.json`, `*.wav`, export logs,
quantization manifest и delegate profile. Метаданные включают commit/dirty flag,
checkpoint SHA, corpus SHA, package versions, device/OS, dtype, backend, threads,
seed, thermal/power conditions. Текущий desktop runner сохраняет базовую часть;
thermal/power и формы входов добавляются при реализации мобильного runner.

Ни одна строка итоговой таблицы не заполняется ожидаемыми или чужими цифрами.
Сравнение CPU Mac с CPU iPhone характеризует устройства, а не чистый эффект INT8.
