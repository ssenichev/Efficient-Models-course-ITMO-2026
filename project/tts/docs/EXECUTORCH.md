# Kokoro / ExecuTorch / XNNPACK CPU: FP32 и INT8

> Ниже сохранены инструкции экспорта и первого запуска. Актуальная performance-серия: [PERFORMANCE.md](PERFORMANCE.md) и [PERFORMANCE_RESULTS.md](../reports/PERFORMANCE_RESULTS.md).

В VoiceLab добавлены два CPU-варианта: **ExecuTorch FP32 · CPU** и
**ExecuTorch INT8 · CPU**. Экспорт и text → waveform проверены на Linux и в
нативной Release-сборке на Mac. Получены 3 прохода 6 фраз для обеих точностей,
а также MLX original/8-bit. [Результаты](../reports/NATIVE_RESULTS.md).
Обе CPU-версии также прошли нативный прогон на физическом iPhone: по 18 запросов.

## Запуск готового bundle на Mac

Из каталога `project/tts` распаковать переданные `voicelab-executorch-code.zip`
и `voicelab-executorch-models.zip`. Архив кода содержит пути относительно `tts`,
архив моделей — `artifacts/VoiceLabET/`. Настройки `Local.xcconfig` в архив не входят.

```bash
unzip -o voicelab-executorch-code.zip
unzip -o voicelab-executorch-models.zip
bash scripts/install_et_assets.sh
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer bash scripts/mlx_mac.sh
```

Имя последнего скрипта сохранено для совместимости; он собирает весь VoiceLab.
Выбрать **ExecuTorch FP32 · CPU**, нажать «Озвучить», затем «Запустить 6 фраз».
Повторить для **ExecuTorch INT8 · CPU**. Экспорт JSON/CSV/WAV работает теми же
кнопками. Для менее шумного сравнения использовать 3 повтора обоих вариантов.
Во время синтеза держать приложение на экране. Остановка применяется между
вызовами runtime; текущий C++-вызов не прерывается посередине.

## iPhone

После установки bundle выполнить `bash scripts/mlx_open_xcode.sh` и выбрать
существующую Team / устройство. Используется тот же target и ресурсы.
Проверить оба ExecuTorch-варианта, сохранить результаты. Для проверки офлайн
сначала подготовить английский G2P при наличии сети, затем озвучить новый текст
без сети. Сами `.pte` и голос включаются в приложение; во время синтеза TTS API
не вызывается.

## Экспорт с нуля

Нужны uv, сеть, Python 3.11 (uv устанавливает его автоматически) и несколько GB
диска. На Linux стандартный PyPI torch wheel также устанавливает CUDA-библиотеки;
наши операции и exported programs выполняются на CPU, GPU не требуется.
Зависимости экспортера отделены от прежнего desktop runner в `executorch/uv.lock`.

```bash
brew install uv  # только для Mac, если uv ещё нет
bash scripts/prepare_executorch.sh
bash scripts/install_et_assets.sh
```

Версии: ExecuTorch **1.5.0**, PyTorch **2.14.0**, TorchAO **0.18.0**,
Kokoro **0.9.4**, Transformers **4.57.3**. Apple Swift Package зафиксирован
на `56cc93a96d5fb8d21554ec5f00fbad5a5b228bc4` из `swiftpm-1.5.0`.
В `apple/Packages/ExecuTorch` сохранены metadata этого commit с ограничением
на Release CPU-компоненты: runtime, XNNPACK, optimized/quantized kernels,
threadpool. SHA256 бинарных downloads не изменены; исходный manifest и описание
изменений сохранены рядом с `Package.swift`. Неиспользуемые GPU/LLM/debug
frameworks и вся история PyTorch не скачиваются.
Версия экспортера и Apple runtime совпадает. Не заменять её произвольно:
`.pte` и delegate payload зависят от версии.

Исходные веса `hexgrad/Kokoro-82M` фиксированы на
`f3ff3571791e39611d31c381e3a41a3af07b4987`. Загружаются только config,
основной checkpoint и `af_heart`. SHA256 сохраняются и проверяются перед экспортом.
Готовый bundle проверяется командой без сторонних Python-библиотек:

```bash
python3 executorch/voicelab_et/verify_bundle.py artifacts/VoiceLabET
```

## Python inference и benchmark

```bash
cd executorch
uv sync --frozen
uv run --frozen python -m voicelab_et.runtime --precision fp32 --text 'Hello from Kokoro on the CPU.'
uv run --frozen python -m voicelab_et.runtime --precision int8 --text 'Hello from Kokoro on the CPU.'
uv run --frozen python -m voicelab_et.benchmark --precision both --repeats 3 --threads 4
```

WAV и JSON сохраняются в `artifacts/et-audio`; batch — в отдельную сессию
`artifacts/et-benchmark`. `--threads` настраивает и PyTorch, и процессный пул
ExecuTorch **до загрузки программ**. Менять этот пул при живых моделях нельзя.
В Apple-приложении используется стандартный пул runtime; число потоков не
приравнивается к Python-замерам. Для сводки CPU JSON подходит
`scripts/summarize_mlx.py` — он поддерживает схемы 1/2/3 и разделяет точности/runtime.

Если Linux монтирует `/tmp` с `noexec`, phonemizer может не загрузить espeak.
Скрипт подготовки задаёт исполняемый `TMPDIR=artifacts/et-tmp`. Для ручных
Python-команд в таком окружении задать абсолютный путь к этому каталогу.

## Как устроен граф

`predict(ids, style, speed)` возвращает признаки и целочисленные длительности.
Host строит alignment ровно на предсказанное число кадров, после чего
`vocode(features, alignment, style, noise)` возвращает Float32 waveform 24 kHz.
Границы: 3–256 токенов с двумя boundary IDs, до 800 кадров / 20 s на chunk.
Они записаны в manifest и могут быть изменены при повторном экспорте.
Вход не дополняется padding и не обрезается: длинные фонемные строки делятся
по пробелам. Если предсказанная длительность chunk превышает лимит, выдаётся
ошибка с просьбой сократить текст; ускорение произношения для обхода лимита
не применяется.

Шесть LSTM адаптированы в динамические scan-циклы. Weight norm запекается;
часть нормализаций и операций переписана для XNNPACK. Конвертация FP32
проверяется относительно **адаптированной eager-модели**. Это не доказательство
побитовой эквивалентности исходному complex/STFT PyTorch-графу или Swift/MLX.

## Что означает INT8

PT2E + `XNNPACKQuantizer`, per-channel symmetric INT8 weights, dynamic INT8
activations, round-to-nearest. Представительная activation calibration для
этой динамической схемы не требуется. Это не GPTQ и не INT8 всего графа.
Conv1d/ConvTranspose1d с groups=1 записываются как эквивалентные операции 2D
с высотой 1, чтобы задействовать поддерживаемый quantized backend путь.
Style-проекции, embedding и рекуррентные вычисления внутри scan остаются FP32.

Экспортер отклоняет нулевое число INT8 weights и оставшиеся вне XNNPACK
Q/DQ-операции в основных графах. `metadata.json` сохраняет количество
квантизованных weights, делегированные и portable операции, технические
проверки. Базовые portable kernels не считаются XNNPACK-операциями.

INT8 меняет длительности и waveform. Отсутствие NaN/Inf и меньший `.pte`
не доказывают качество или ускорение. Нужны повторные замеры и прослушивание.

## Сопоставимость результатов

Таймер включает G2P, host alignment, генерацию шума, CPU inference и готовность
host samples. Загрузка/хеширование, WAV I/O и playback исключены. Первые
запуски и warmup отделены. Метрики allocator MLX для ExecuTorch отсутствуют;
нули не подставляются вместо измеренной памяти. Schema 2 хранит runtime,
backend, точность и SHA программы в каждой записи.

В Python используется Torch RNG, на Apple — SplitMix64/Box–Muller. Seed 42
обеспечивает повторяемость внутри реализации, но не побитово одинаковый шум
между Python, Swift и MLX. Разбиение текста и G2P также нужно учитывать при
сопоставлении разных реализаций. FP32/INT8 внутри VoiceLab используют один
frontend и алгоритм шума.

## Проверки кода

```bash
cd executorch
uv sync --frozen --extra dev
uv run --frozen --extra dev pytest -q tests
```

Проверяются динамическая LSTM против unpadded PyTorch, эквивалентность Conv2D
перезаписи, полнота chunking и правильность alignment. Экспорт дополнительно
запускает настоящие FP32/INT8 `.pte` на двух независимых контрольных текстах.
FP32 требует совпадения durations и relative waveform L2 ≤ 0.1 относительно
адаптированной eager-модели. Для INT8 сохраняется ошибка и выполняются
технические проверки; экспертная оценка этим не заменяется.

Атрибуция и лицензия экспортной адаптации: `executorch/THIRD_PARTY/NOTICE.md`.
Наша часть — воспроизводимый FP32/INT8 workflow, проверки, manifest, CPU runner,
интеграция в существующий app и измерения. Нативная Release-сборка и CPU
inference проверены через Xcode 27.2 на Mac.

## Автоматические нативные замеры

После сборки на Mac, из `project/tts`:

```bash
bash scripts/native_benchmark_mac.sh mlx-bf16,mlx-8bit,et-fp32,et-int8 3
```

Скрипт закрывает VoiceLab, запускает app через Launch Services, выполняет
прогрев и 3 прохода в каждом режиме, затем копирует JSON/CSV/WAV в
`artifacts/native-mac/SESSION`. В этом режиме исходные Mac-отчёты находятся в
`~/Library/Caches/VoiceLab`, чтобы SSH мог собрать собственные артефакты без
доступа к защищённым Documents. Обычный UI сохраняет сессии в Documents.
Логи: `artifacts/native-mac-stdout.log` и `native-mac-stderr.log`.

Для подключённого и разблокированного iPhone сначала собрать и подписать
Release app через Xcode с `artifacts/DerivedData` как build directory:

```bash
xcodebuild -project apple/VoiceLab.xcodeproj -scheme VoiceLab -configuration Release \
  -destination 'platform=iOS,name=YOUR_IPHONE_NAME' -derivedDataPath artifacts/DerivedData \
  -allowProvisioningUpdates build
bash scripts/native_benchmark_ios.sh YOUR_IPHONE_NAME et-fp32,et-int8 3
```

Второй скрипт устанавливает app, выполняет benchmark через `devicectl` и
копирует только его сессию из app data container в `artifacts/native-ios/SESSION`.
Нужны действующая подпись, доверие Developer App и разблокированное устройство.
Если `codesign` сообщает `errSecInternalComponent`, проверить, разблокирована ли
login keychain. Команда `security unlock-keychain ~/Library/Keychains/login.keychain-db`
в Терминале Mac запрашивает пароль локально; сохранять пароль в скрипте не нужно.
Разблокировка относится к контексту сеанса. Для сборки через локальный GUI,
когда SSH не видит разблокированную связку: `open -a Terminal scripts/build_ios.command`.
Статус и лог — `artifacts/ios-gui-build.status` и `executorch-ios-gui-build.log`.
Разбор причин: [Apple DTS](https://developer.apple.com/forums/thread/712005).

Для пересчёта таблицы и проверки WAV нужны dev-зависимости корневого окружения:

```bash
uv sync --frozen --extra analysis
uv run --frozen --extra analysis python scripts/analyze_native.py \
  artifacts/native-mac/SESSION/results.json artifacts/native-ios/SESSION/results.json
```

Таблица — `reports/NATIVE_RESULTS.md`, PNG/PDF — `reports/figures/native-results.*`,
проверки samples и SHA256 — `reports/data/native-audio-checks.json`.

## Дополнительная ASR-проверка

```bash
cd executorch
uv run --frozen python -m voicelab_et.check_asr ../artifacts/et-benchmark/SESSION/results.json
```

Опционально скачивает около 360 MiB весов Wav2Vec2-base-960h с фиксированной
ревизией и вычисляет WER по сохранённым WAV после удаления пунктуации. В текущем
Linux smoke test обе точности дали 0 ошибок на 81 слове / 6 фразах. Это небольшой
ASR proxy для английской разборчивости; естественность и экспертную оценку он
не измеряет. Результаты сохранены в reports/data/executorch-asr.json.
