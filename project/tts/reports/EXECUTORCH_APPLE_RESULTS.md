# ExecuTorch/XNNPACK на Mac и iPhone: фактические результаты

4 декабря 2026 агент собрал Release app через Xcode 27.2 и выполнил синтез на Mac17,2 и физическом iPhone18,3. Нативные результаты получены отдельно от Linux VM.

## Постановка эксперимента

Голос af_heart, speed 1, seed 42, 6 английских фраз × 3 повтора. Один warmup для каждой конфигурации; загрузка, SHA-проверка, WAV I/O и playback не входят в таймер. Время включает G2P, host alignment/noise, runtime и готовые host samples. Пул потоков Apple runtime — стандартный; значение 4 из Linux-эксперимента сюда не переносится.

На Mac в одном app-процессе последовательно проверены MLX original, MLX mixed 8-bit, ExecuTorch FP32, ExecuTorch INT8. На iPhone FP32/INT8 выполнены последовательно в одном запуске; MLX 8-bit — в отдельном запуске той же сборки. Порядок не рандомизирован. Все фиксированные измерения имеют thermal state nominal. Прогретая latency не включает холодный старт.

Полная таблица GPU/CPU, SHA программ и raw JSON/CSV: [NATIVE_RESULTS.md](NATIVE_RESULTS.md), [data](data/).

## FP32 против mixed INT8 на CPU

| Устройство | RTF FP32 | RTF INT8 | Изменение RTF | FP32 / INT8, throughput ratio |
|---|---:|---:|---:|---:|
| macOS / Mac17,2 | 0.07638 | 0.07165 | -6.2% | 1.066× |
| iOS / iPhone18,3 | 0.12575 | 0.14252 | +13.3% | 0.882× |

INT8 дал небольшое улучшение на Mac и ухудшение на iPhone. Все конфигурации работают быстрее real time. Нельзя заявлять об универсальном ускорении INT8: нужны профилирование delegate/portable участков, контроль потоков и повторение независимых запусков.

| Платформа | Фраза | Median FP32, s | Median INT8, s | INT8 / FP32 latency |
|---|---|---:|---:|---:|
| macOS | short | 0.2244 | 0.2086 | 0.930× |
| macOS | question | 0.2034 | 0.1859 | 0.914× |
| macOS | numbers | 0.2718 | 0.2581 | 0.950× |
| macOS | names | 0.2548 | 0.2430 | 0.954× |
| macOS | medium | 0.5176 | 0.4789 | 0.925× |
| macOS | long | 0.7562 | 0.6966 | 0.921× |
| iOS | short | 0.3567 | 0.4676 | 1.311× |
| iOS | question | 0.3145 | 0.3276 | 1.042× |
| iOS | numbers | 0.4359 | 0.4568 | 1.048× |
| iOS | names | 0.4146 | 0.4417 | 1.065× |
| iOS | medium | 0.8903 | 1.0061 | 1.130× |
| iOS | long | 1.3012 | 1.4909 | 1.146× |

## Размер и фактическое выполнение

Один и тот же FP32/INT8 bundle с проверкой SHA256 использован в Linux, на Mac и iPhone. Размер `.pte`: 310.324 → 106.625 MiB, снижение 65.64%. Это размер compiled program, включая веса и delegate payload, не RAM процесса. Общий голос и config добавляют одинаковые ресурсы.

Экспорт: PyTorch 2.14.0, ExecuTorch 1.5.0, TorchAO 0.18.0; Apple runtime 1.5.0. PT2E dynamic per-channel W8A8 RTN; по 88 quantized weight tensors в predict и vocode, без Q/DQ вне XNNPACK в основных графах. Style projections, embedding и portable scan-LSTM остаются FP32. В Swift вызовы predict/vocode выполняет ExecuTorch.Module; host строит alignment и шум. MLX используется отдельным GPU-путём и для общего CPU frontend, а не для исполнения `.pte`.

## Проверка аудио и качества

Три нативные сессии дали 133 WAV (126 фиксированных запросов и 7 warmup). Все mono 24 kHz, конечные samples, длины совпадают с JSON; clipping не обнаружен. Проверки и SHA каждого WAV: data/native-audio-checks.json.

Pinned Wav2Vec2-base-960h дал WER 0 на Mac для всех четырёх условий и на iPhone для обеих CPU-точностей. Для каждой конфигурации 18 записей / 243 слова, но лишь 6 уникальных фраз / 81 уникальное слово набора; повторы при seed 42 побитово одинаковы внутри условия. Это малый ASR proxy, не оценка естественности и не экспертный MOS. Референсы/гипотезы: data/native-mac-asr.json и data/native-ios-asr.json.

Для человеческой оценки подготовлен artifacts/iphone-cpu-listening.zip: 3 пары A/B с одного iPhone, одинаковые тексты/голос; условия скрыты, ratings.csv служит пустым числовым шаблоном. Ключ сохранён отдельно, его нельзя давать слушателю до оценивания. Получена качественная оценка автора проекта: FP32 предпочли во всех трёх парах; INT8 содержит неприятные шумы и искажения. Числовые оценки не предоставлены, MOS не вычислялся. [Протокол и ограничения](EXPERT_LISTENING.md).

## Границы выводов

- MLX original repository называется bf16, но аудит snapshot обнаружил F32 storage. Runtime dtype всех операций отдельно не профилировался.
- CPU FP32 — экспортная адаптация Kokoro. Parity проверяет адаптированную eager-модель, не исходный complex/STFT PyTorch-граф. GPU/CPU сравнение описывает реализации целиком.
- 3 повтора шести фраз в одном порядке не дают оценки межсессионной вариативности. Нет доверительных интервалов, профиля энергии, полного process footprint или реального streaming TTFA.
- MLX использует Metal GPU, ExecuTorch — XNNPACK CPU с portable kernels. ANE не используется.
- ExecuTorch заменяет устаревший PyTorch Mobile по согласованию с преподавателем. В проекте реально экспортированы и исполнены `.pte` на телефоне, а не только подключён runtime.

## Воспроизведение

Сборка, автоматические команды и извлечение файлов: [docs/EXECUTORCH.md](../docs/EXECUTORCH.md). Таблица и графики пересчитываются scripts/analyze_native.py из трёх сохранённых artifact sessions. Python экспорт и bundle проверяются независимо.
