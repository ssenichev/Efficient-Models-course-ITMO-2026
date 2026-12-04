# Расширенное измерение производительности

Этот протокол заменяет пилот из 6 фраз. Оценка качества повторно не проводится.
Источник текстов: `data/performance_prompts.json`, 90 уникальных синтетических
английских ответов: 30 коротких (7 слов), 30 средних (16–18), 30 длинных (33–43).

## Матрица и процедура

На Mac и iPhone используются одинаковые app, корпус, voice af_heart, speed 1
и seed 42. Apple threadpool остаётся стандартным; число потоков не фиксировалось.
Нативные конфигурации: MLX original/F32, MLX F16, MLX mixed W8,
MLX mixed W4, ExecuTorch FP32 CPU и mixed W8A8 CPU. Каждый вариант запускается
в новом процессе приложения. Основная серия — по 5 проходов корпуса, то есть 450 запросов
на конфигурацию и 150 на группу длины. До них по одному warmup каждой длины.
Это не 450 независимых запусков приложения: процессы между проходами не меняются.

**Граница CPU/GPU:** эти подписи относятся к акустическому Kokoro graph.
Оба native backend используют `KokoroMultilingualProcessor` / Swift Misaki:
английский lexicon/rules и `EnglishFallbackNetwork` (MLX BART) для неизвестных
слов. Device fallback отдельно не фиксировался, поэтому ExecuTorch CPU не
означает доказанное отсутствие GPU во всём text frontend. Он не исполняет
акустический граф MLX. Указанная latency включает общий frontend.

Порядок текстов перемешивается детерминированным Fisher–Yates с seed
`20261204 + pass`, одинаковым для всех backend/устройств. Между конфигурациями
предусмотрена пауза; фактические thermal states сохраняются на границах запросов.
WAV не записываются: результат всё равно материализуется на host и проверяется
на непустой конечный массив. Каждый десятый запрос сохраняется в checkpoint JSON.

MLX F16 создаётся один раз из original checkpoint, сохраняется отдельным
`.safetensors` и затем загружается из этого файла. Измерение не выдаёт имя
`bf16` за фактический dtype: original хранит F32. F16 относится к весам;
dtype всех промежуточных операций не профилируется. Для всех MLX-вариантов
сохраняются SHA файла, элементы каждого dtype зарегистрированных параметров
и их байты. MLX W8/W4 имеют mixed coverage; ExecuTorch INT8 квантизует другие
части графа. Поэтому одинаковое название битности не означает одинаковую схему.

MLX acoustic load задаёт `Memory.cacheLimit = 128 MiB` для recycled Metal
buffers; это не ограничение всей памяти модели/процесса. ExecuTorch и PyTorch
MPS используют стандартную cache policy. Поэтому сравнение памяти относится
к этим настройкам целых реализаций, не изолированному эффекту framework.

## Метрики

- **Latency:** текст → полностью готовые host samples; G2P, alignment, RNG,
  inference и materialization включены. Загрузка, SHA, WAV I/O, playback и
  техническая проверка массива не входят в таймер. Приводятся p50/p95/p99,
  среднее, максимум, разброс и срезы по длине.
- **RTF:** synthesis / audio duration; aggregate RTF = sum(synthesis) / sum(audio).
  Нужен рядом с latency, поскольку длительность аудио может различаться.
- **CPU time:** разности user/system counters процесса на границах синтеза,
  суммарно по потокам. CPU seconds / audio second не является энергией.
- **Память:** `task_info(TASK_VM_INFO)` даёт resident size и phys_footprint.
  Footprint снимается до/после запроса; это не точный кратковременный peak.
  `getrusage.ru_maxrss` — lifetime peak RSS в байтах на Darwin: процесс включает
  загрузку и warmup. MLX allocator peak показан отдельно и не заменяет process RAM.
- **Подготовка:** время загрузки с уже подготовленными локальными файлами,
  G2P и SHA-проверкой. Не сравнивается с первым скачиванием по сети.
- **Состояние устройства:** thermal state до/после, номер прохода и запроса,
  время с момента загрузки модели. Позволяют видеть drift, но не устанавливают
  причину изменения скорости.

## Запуск

После сборки новой Release-версии, на Mac из `project/tts`:

```bash
python3 scripts/performance_matrix.py mac
```

Для iPhone сначала установить app и перенести модели в его собственный cache:

```bash
bash scripts/prepare_performance_iphone.sh YOUR_IPHONE_NAME
```

Или с уже установленным app / подготовленными моделями:

```bash
python3 scripts/performance_matrix.py ios --device YOUR_IPHONE_NAME --skip-install --cooldown 10
```

Результаты и журнал попыток по умолчанию: `artifacts/performance-v1-mac/index.json` и
`artifacts/performance-v1-ios/index.json`. Успешные условия пропускаются при
повторном вызове того же matrix runner. Ошибки запуска/устройства сохраняются
отдельными попытками; они не становятся нулевыми latency и не включаются в p99.

Для длительного запуска использовать отдельный фоновый процесс и сохранять
stdout/stderr в `artifacts/`, чтобы разрыв SSH не прерывал worker. Mac должен
оставаться включённым, iPhone — разблокированным при старте процесса. App
отключает idle timer во время активного benchmark. На macOS активный synthesis
удерживает `ProcessInfo.beginActivity([.userInitiated, .latencyCritical])`, а wrapper
использует `caffeinate -i`. Пилот Mac пересёкся со сном и показал сильный drift,
поэтому целиком исключён из основной серии. Перезапуск Mac сохранён под
`--tag performance-v2`; iPhone — под исходным `performance-v1`. Это разные теги
сессий, но один SHA корпуса. В основной серии cooldown — 10 секунд.

## Анализ

```bash
uv sync --frozen --extra analysis --extra dev
uv run --frozen --extra analysis python scripts/analyze_performance.py \
  artifacts/native-mac/SESSION/results.json artifacts/native-ios/SESSION/results.json
```

Передать все полные сессии нужного прогона. Анализ проверяет SHA корпуса,
все 90 текстов, одинаковое число повторов и корректность counters; неполные
условия не проходят в итоговую таблицу. Выход: `reports/PERFORMANCE_RESULTS.md`,
`reports/data/performance-summary.json` и SVG/PNG/PDF графики в `reports/figures/`.

Для переноса результатов с Mac без WAV и model weights:

```bash
python3 scripts/collect_performance.py \
  --index artifacts/performance-v2-mac/index.json \
  --index artifacts/performance-v1-ios/index.json
```

Папка `artifacts/performance-export` содержит полные JSON успешных условий и
provenance с исходными SHA. Для повторного анализа опубликованных данных
передать 12 файлов `reports/data/performance-PLATFORM-CONDITION.json`, исключив
из списка summary и provenance.

Парное ускорение — отношение медианных RTF одного и того же текста.
Bootstrap переотбирает 90 текстов, сохраняя их пары; интервал отражает различия
корпуса, не независимые сессии устройства. P99 считается линейной интерполяцией
при h=(n−1)×q. На N=450 он опирается лишь на несколько крайних запросов,
на N=150 внутри группы длины — ещё менее устойчив. Это empirical p99,
не гарантия SLO. Реальная streaming TTFA, энергия, параллельный LLM и качество
речи в новом прогоне не оцениваются.

## Дополнительный eager baseline на Mac

После native-матрицы: `bash scripts/run_pytorch_references_mac.sh`.
Исходный Kokoro `KModel` / `KPipeline`, CPU FP32 и MPS FP32, тот же 90 × 5 корпус.
MPS: штатный real STFT (`disable_complex=True`); CPU: исходный complex STFT.
Автоматический MPS fallback отключён. Python frontend / RNG отличается от Swift;
reset seed PyTorch делается перед таймером, генерация noise — внутри. В Swift
seed reset также входит в timing. PyTorch CPU имеет 4 intra-op / 1 inter-op threads,
ExecuTorch использует default pool. Три warmup не прогревают все 90 форм входа.

Полные raw JSON, environment и анализ: `reports/PYTORCH_REFERENCE.md`.
Отдельные графики показывают F32 latency/RTF, process footprint, CPU time и
RTF каждого pass. Память включает весь процесс / runtime / frontend / cache;
разделение на эти компоненты не профилировалось. Это дополнительное сравнение
полных реализаций, не изолированная стоимость одного framework.

## Диагностика нагрева iPhone

Исходный MLX F32 основной серии прошёл в nominal/fair, поздние условия —
преимущественно в serious. Поэтому эти backend/precision ratios не изолируют
эффект backend/битности от нагрева и фиксированного порядка. Native Mac-серия
вся nominal; thermal state eager PyTorch отдельно не измерялся.

После всей основной серии добавлен отдельный контроль F32: те же 90 текстов,
1 pass, 3 warmup, тот же checkpoint SHA. Это 90 дополнительных диагностических
наблюдений, не новая строка основной 450-request матрицы. Команда после
завершения основной серии, с установленным app:

```bash
VOICELAB_SKIP_INSTALL=1 bash scripts/native_benchmark_ios.sh YOUR_IPHONE_NAME mlx-bf16 1 \
  --benchmark-performance --benchmark-no-wav
```

Анализ: `scripts/analyze_thermal_recheck.py PATH_TO_RESULTS_JSON`.
В отчёте сопоставляются per-text RTF: начальная медиана пяти повторов и позднее
измерение. Такой контроль показывает drift той же конфигурации, но не
устанавливает единственную причину drift. Для строгого сравнения нужны
охлаждение и сбалансированный порядок независимых сессий.
