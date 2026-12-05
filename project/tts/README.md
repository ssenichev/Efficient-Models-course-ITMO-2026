# VoiceLab — Kokoro на Mac и iPhone: MLX и ExecuTorch

Учебный проект Efficient NN: локальная английская TTS в одном SwiftUI app,
MLX / Metal GPU и ExecuTorch / XNNPACK CPU, несколько форматов весов,
экспорт моделей и воспроизводимое сравнение производительности.
ExecuTorch согласован как актуальная замена PyTorch Mobile.

## Мотивация и задача

Локальному голосовому ассистенту нужна TTS, которая озвучивает ответ без
облачного speech API. На телефоне важны задержка и память: в дальнейшем эти
ресурсы придётся делить с локальной LLM. Сам LLM-агент в проект не входит.

Задача — запустить Kokoro на Mac и физическом iPhone, сравнить несколько
форматов весов и runtime, проверить реальное ускорение и расход памяти.
Меньший checkpoint не гарантирует меньшую latency или сохранение звучания,
поэтому размер, скорость и экспертная оценка рассматриваются отдельно.

## Результаты эксперимента

**Результаты основной серии, 4 декабря 2026:** 90 фраз × 5 проходов, 14 условий, **6300 запросов**. Три warmup на условие исключены.

| Устройство | Условие | N | p50, ms | p99, ms | RTF | Footprint, MiB | Thermal |
|---|---|---:|---:|---:|---:|---:|---|
| macOS | MLX F32 GPU | 450 | 318 | 821 | 0.0518 | 1064 | nominal |
| macOS | MLX F16 GPU | 450 | 362 | 901 | 0.0522 | 809 | nominal |
| macOS | MLX mixed W8 GPU | 450 | 331 | 837 | 0.0530 | 1021 | nominal |
| macOS | MLX mixed W4 GPU | 450 | 334 | 907 | 0.0540 | 1019 | nominal |
| macOS | ExecuTorch FP32 CPU | 450 | 467 | 1363 | 0.0791 | 2227 | nominal |
| macOS | ExecuTorch mixed W8A8 CPU | 450 | 427 | 1228 | 0.0716 | 1781 | nominal |
| macOS | PyTorch FP32 CPU | 450 | 513 | 1427 | 0.0854 | 3037 | не измерен |
| macOS | PyTorch FP32 MPS* | 450 | 360 | 1353 | 0.0664 | 6084 | не измерен |
| iOS | MLX F32 GPU | 450 | 724 | 1958 | 0.1161 | 914 | nominal/fair |
| iOS | MLX F16 GPU | 450 | 1046 | 2664 | 0.1518 | 733 | serious |
| iOS | MLX mixed W8 GPU | 450 | 1112 | 2866 | 0.1764 | 879 | serious |
| iOS | MLX mixed W4 GPU | 450 | 1302 | 3385 | 0.2080 | 862 | serious |
| iOS | ExecuTorch FP32 CPU | 450 | 1213 | 3272 | 0.1952 | 1577 | fair/serious |
| iOS | ExecuTorch mixed W8A8 CPU | 450 | 1315 | 3505 | 0.2100 | 1322 | serious |

На Mac MLX F32 даёт **1.49×** по paired RTF к ExecuTorch FP32 CPU и **1.07×** к PyTorch MPS. p99 MLX / MPS: **821 / 1353 ms**; median endpoint footprint меньше в **5.7×**. По CPU time MPS лучше; энергия не измерялась. Политики cache различаются: MLX recycled buffers ограничены 128 MiB, MPS — defaults.

**iPhone:** F32 запускался в nominal/fair, поздние варианты — в serious. Эти строки описывают последовательную нагрузку и не изолируют влияние битности/backend от нагрева. Повтор того же F32 в конце серии оказался в 1.69× медленнее по парному RTF. Поэтому чистое преимущество backend / битности на iPhone не установлено.

*MPS использует штатный real STFT Kokoro (`disable_complex=True`), CPU — original complex STFT. PyTorch CPU: 4 intra-op threads; ExecuTorch — стандартный pool. Footprint — медиана на границах запросов, не peak. Paired RTF сравнивает медианы одинаковых текстов, а aggregate RTF в таблице — сумма времени / сумма аудио.

Отчёты: [основная серия](reports/PERFORMANCE_RESULTS.md), [исходная PyTorch CPU/MPS](reports/PYTORCH_REFERENCE.md), [thermal-контроль](reports/THERMAL_RECHECK.md). Полные JSON и CSV находятся в `reports/data/`.

## Выполненные работы

Последовательность: запуск исходной модели → интеграция MLX и ExecuTorch →
экспорт / подготовка вариантов весов → измерения на устройствах → анализ и отчёт.

- Общий macOS/iOS app: ввод текста, выбор модели, речь, JSON/CSV/WAV export.
- MLX original F32, сохранённый F16, готовые mixed W8 и W4 checkpoint.
- Собственный `torch.export` / PT2E экспорт Kokoro в FP32 и dynamic W8A8 `.pte`;
  predictor/vocoder выполняются в ExecuTorch, поддержанные узлы — в XNNPACK.
- Автоматический native benchmark: 90 фраз × 5 проходов, fresh process на условие,
  p50/p95/p99, RTF, CPU time, process memory, load time и thermal state.
- Raw данные, анализ, графики и автономная [HTML-презентация](slides/project-report.html)
  / [PDF](slides/project-report.pdf). Статьи и архитектура: [docs/PAPERS.md](docs/PAPERS.md).

**Граница CPU/GPU.** Подписи относятся к акустической модели. Общий Swift G2P
использует lexicon/rules и MLX BART fallback для неизвестных слов; device этого
fallback отдельно не фиксировался. Timing включает frontend, поэтому CPU не
означает доказанное отсутствие GPU во всём приложении. MLX acoustic path
использует Metal GPU; использование ANE не заявляется.

## Модели и версии

Kokoro-82M / Apache-2.0, голос `af_heart`, speed 1, seed 42, выход 24 kHz.
Original MLX repository с именем `bf16` фактически хранит **F32**. F16 создаётся
кастом всех floating tensors и сохраняется отдельным safetensors; это утверждение
о весах, не о dtype всех промежуточных операций. MLX W8/W4 — mixed quantization:
W8 упаковывает веса, соответствующие 16,1% baseline elements. Схема ExecuTorch
W8A8 охватывает другие части графа, поэтому эти INT8 не являются одинаковыми.

MLX Audio Swift v0.1.8 / commit `df2a2546705f50ca267037702a34cd63aa6e35a6`,
MLX Swift 0.33.0; PyTorch 2.14.0 / ExecuTorch 1.5.0 / TorchAO 0.18.0.
Swift-зависимости: `apple/Dependencies/Package.resolved`; exporter: `executorch/uv.lock`.
Native Release: Xcode 27.2, Mac17,2 (M5, 16 GiB), iPhone18,3 (iPhone 17).
Ревизии / SHA: [checkpoint audit](reports/data/checkpoint-audit.json),
[F16](reports/data/mlx16-audit.json), [W4](reports/data/mlx4-audit.json),
[CPU manifest](reports/data/executorch-bundle-manifest.json).

## Модель, архитектура и использованные работы

Логическая цепочка Kokoro: текст → английский G2P → predictor длительностей
и признаков → alignment → vocoder → waveform. В CPU-экспорте predictor и
vocoder — два метода `.pte`; alignment и генерация noise выполняются на host.
Для переносимого графа адаптированы recurrent и STFT-операции. Поэтому
сравниваются полные реализации, а не один неизменный граф в разных runtime.

- **[StyleTTS 2](https://arxiv.org/abs/2306.07691)** даёт архитектурный контекст
  style conditioning и duration modeling. Kokoro использует производную
  архитектуру; ему не приписываются все блоки и результаты StyleTTS 2.
- **[iSTFTNet](https://arxiv.org/abs/2203.02395)** использует inverse STFT при
  восстановлении waveform. Для мобильного переноса важна поддержка таких
  операций: CPU-граф адаптирован, а eager MPS запускается со штатным real STFT.
- **[Jacob et al.](https://arxiv.org/abs/1712.05877)** описывают целочисленное
  представление через scale / zero point. Для проекта это основа понимания
  quantization; ускорение требует подходящих kernels, а качество TTS необходимо
  проверять отдельно. MLX weight-only и ExecuTorch dynamic W8A8 — разные схемы.

Подробный обзор, ограничения переноса выводов статей и инженерные источники:
[docs/PAPERS.md](docs/PAPERS.md). Мы используем открытые веса / реализации;
собственный вклад — интеграция, exportable CPU-граф, INT8-экспорт, F16-конверсия,
автоматизация измерений и анализ результатов.

## Сборка и демо

Нужны Apple Silicon Mac, macOS 15+, полный Xcode 26+ / Swift 6.2 и Metal Toolchain.
Публичные веса не требуют HF token; для сборки Mac не нужен GitHub PAT.
Для iPhone нужна локальная Apple Team / подпись. Пароли и private keys не входят
в репозиторий. Подробно, включая Xcode, provisioning и доверие сертификату:
[docs/START.md](docs/START.md).

Из корня репозитория:

```bash
cd project/tts
brew install xcodegen uv
bash scripts/mlx_mac.sh
```

В app выбрать MLX original F32, нажать «Озвучить». Сначала скачиваются ресурсы;
после подготовки текст озвучивается локально. Для CPU установить готовый bundle
или воспроизвести экспорт:

```bash
# Если artifacts/VoiceLabET уже получен, первый шаг пропустить.
bash scripts/prepare_executorch.sh
bash scripts/install_et_assets.sh
bash scripts/mlx_mac.sh
```

Exporter имеет отдельный frozen lockfile; его версия должна совпадать с Apple
runtime. Полная инструкция: [docs/EXECUTORCH.md](docs/EXECUTORCH.md).
Для iPhone: `bash scripts/mlx_open_xcode.sh`, выбрать Team, Bundle ID и устройство,
собрать Release и доверить Developer App на телефоне.

## Воспроизвести большую серию

Сначала подготовить закреплённые MLX snapshots, F16 и G2P:

```bash
python3 scripts/prefetch_mlx.py
bash scripts/native_benchmark_mac.sh mlx-bf16,mlx-fp16,mlx-8bit,mlx-4bit 1 \
  --benchmark-performance --benchmark-limit 3 --benchmark-no-wav
```

Проверить речь при обычном запуске; короткий smoke не включать в итоговую статистику.
Затем запускать последовательно на каждом устройстве:

```bash
python3 scripts/performance_matrix.py mac --tag performance-v2 --cooldown 10
bash scripts/prepare_performance_iphone.sh YOUR_IPHONE_NAME
```

Mac должен оставаться включённым, iPhone — разблокированным при старте процесса.
App защищает активную работу от auto-lock / App Nap, Mac wrapper использует
`caffeinate -i`. В performance mode WAV не записываются; waveform материализуется
и проверяется на непустой конечный массив. Каждые 10 запросов сохраняется JSON.
Во время обычного использования сохраняются JSON/CSV/WAV; на Mac для копирования
есть кнопка «Сохранить результаты в папку…», на iPhone — Share / AirDrop.

Протокол и определения: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
Логи попыток и ссылки на полные сессии — в `artifacts/performance-*-*/index.json`.
Для переноса результатов:

```bash
python3 scripts/collect_performance.py \
  --index artifacts/performance-v2-mac/index.json \
  --index artifacts/performance-v1-ios/index.json
```

## Анализ сохранённых данных и презентация

Для анализа данных достаточно Linux или Mac с Python 3.11 и uv;
Xcode не нужен. Полные JSON уже находятся в репозитории, веса и WAV не нужны.

```bash
uv sync --frozen --extra analysis --extra dev
uv run --frozen --extra analysis python scripts/analyze_performance.py \
  reports/data/performance-macOS-mlx32.json reports/data/performance-macOS-mlx16.json \
  reports/data/performance-macOS-mlx8.json reports/data/performance-macOS-mlx4.json \
  reports/data/performance-macOS-et32.json reports/data/performance-macOS-et8.json \
  reports/data/performance-iOS-mlx32.json reports/data/performance-iOS-mlx16.json \
  reports/data/performance-iOS-mlx8.json reports/data/performance-iOS-mlx4.json \
  reports/data/performance-iOS-et32.json reports/data/performance-iOS-et8.json
uv run --frozen --extra analysis --extra dev pytest -q
```

Актуальная презентация — предоставленная автором версия `VoiceLab` от
5 декабря 2026: 21 слайд в [HTML](slides/project-report.html) и
[PDF](slides/project-report.pdf). HTML автономный: SVG, CSS и JavaScript встроены;
шрифт — системный Arial / sans-serif. Оба файла сохранены без изменений.
Проверки и сборка прежней расширенной версии из данных:
[slides/README.md](slides/README.md). Старый PPTX оставлен как архив прежнего отчёта.

## Итоговые выводы

1. **MLX F32 оказался самым быстрым native-вариантом на Mac в этой серии.**
   Его RTF 0,0518 близок к F16 (0,0522); у F16 суммарная речь на 12% длиннее.
   F16 уменьшил tensor payload с 312 до 156 MiB и endpoint footprint с 1064
   до 809 MiB. Каст весов не доказывает полностью FP16-вычисления всего графа.
2. **Готовые mixed W8/W4 не дали ускорения на Mac.** Большая часть параметров
   остаётся F32; размер payload снизился до 276 / 270 MiB. Меньшая битность
   части весов сама по себе не определяет скорость всего pipeline.
3. **Преимущество MLX над PyTorch MPS зависит от метрики.** В этой серии paired
   RTF лучше примерно на 7%, p99 — 821 против 1353 ms, endpoint footprint —
   1064 против 6084 MiB. У MPS меньше CPU time. Cache policy и frontend различаются,
   поэтому это результат конкретных конфигураций, без изолированной оценки framework.
4. **ExecuTorch INT8 уменьшает PTE на 65,6%.** На Mac paired RTF улучшился
   в 1,11× к ET FP32 и в 1,22× к исходной eager CPU. Frontend / graph / threadpool
   различаются. В прежней экспертной проверке INT8 имел слышимые артефакты;
   этот вариант не объявляется сохраняющим качество.
5. **iPhone-серия выявила существенный drift.** Начальный F32 был nominal/fair,
   поздние условия — serious; повтор того же F32 в конце медленнее в 1,69×.
   Чистое влияние backend / битности не установлено. Следующие эксперименты:
   охлаждение и сбалансированный порядок, профиль dtype / operators, streaming
   TTFA, энергопотребление и совместный запуск с LLM.

## Границы выводов

Одна сессия на конфигурацию, один Mac и один iPhone, фиксированный порядок условий;
это не независимые аппаратные повторы. p99 по 450 наблюдениям эмпирический.
Bootstrap переотбирает тексты, не сессии устройства. На iPhone начальный F32
измерен в nominal/fair, поздние варианты — преимущественно в serious:
backend и битность не отделены от нагрева / порядка. Отдельный контроль
F32 в конце серии: [THERMAL_RECHECK.md](reports/THERMAL_RECHECK.md). Latency включает G2P, alignment,
RNG и готовность host samples; загрузка, SHA, WAV и playback исключены. RTF учитывает
изменения длительности речи. Footprint снят на границах запросов и отличается от
lifetime peak RSS; CPU time не является энергией. MLX recycled-buffer cache ограничен 128 MiB;
это не лимит всей памяти, а у MPS действует стандартная cache policy.

В расширенной performance-серии качество повторно не оценивалось. Ранее один слушатель
предпочёл FP32 во всех трёх A/B-парах с INT8; у INT8 были слышимые артефакты:
[экспертная проверка](reports/EXPERT_LISTENING.md). Performance не доказывает
сохранение качества. Streaming TTFA, энергия и совместная нагрузка с LLM — продолжение.

История ранних измерений: [NATIVE_RESULTS.md](reports/NATIVE_RESULTS.md),
[EXECUTORCH_APPLE_RESULTS.md](reports/EXECUTORCH_APPLE_RESULTS.md),
[LOCAL_ANALYSIS.md](reports/LOCAL_ANALYSIS.md). Их таблицы из 6 фраз не смешиваются
с новой серией. Root Dockerfile предназначен для прежнего Linux CPU baseline;
Metal и iOS собираются нативно на Mac.

## Зависимости и Docker

Основные воспроизводимые окружения: `apple/Dependencies/Package.resolved`,
`executorch/uv.lock`, корневой `uv.lock` и полный
`reports/data/pytorch-reference-environment.txt` для eager baseline.
Ревизии моделей / SHA и исходные измерения сохранены в `reports/data/`.

Нативные Metal / iOS-сборки требуют Apple Silicon и Xcode. Опубликованного
DockerHub image для них нет. Имеющийся [Dockerfile](Dockerfile) предназначен
для прежнего Linux CPU baseline, а не для воспроизведения Apple-измерений.

## Исходная PyTorch на Mac

Дополнительный FP32 baseline использует исходные `KModel` / `KPipeline` Kokoro:
CPU и MPS/GPU. Запускать **после завершения Mac native-матрицы**, чтобы процессы
не конкурировали за ресурсы:

```bash
bash scripts/run_pytorch_references_mac.sh
```

Runner устанавливает pinned direct dependencies, сохраняет полный environment,
подготавливает исходный checkpoint и выполняет smoke / 450 запросов в отдельных
процессах. PyTorch CPU: 4 intra-op / 1 inter-op threads. MPS использует штатный
`disable_complex=True` / real STFT, автоматический CPU fallback отключён.
Python Misaki отличается от Swift G2P; сравнение относится к целым pipeline.

Повторный анализ опубликованных данных:

```bash
uv run --frozen --extra analysis python scripts/analyze_pytorch_references.py \
  reports/data/pytorch-reference-ptmps.json reports/data/pytorch-reference-ptcpu.json
```

Результаты: [PYTORCH_REFERENCE.md](reports/PYTORCH_REFERENCE.md).
Все разрешённые версии Python packages сохранены в
`reports/data/pytorch-reference-environment.txt`; для точного повторения можно
установить этот файл в отдельное Mac venv вместо direct requirements.
