# INT8 TTS на CPU: Mac → iPhone

Проект курса Efficient NN. Задача — измерить компромисс между скоростью,
размером и качеством речи при квантизации TTS и перенести ту же модель на iPhone.
Практический сценарий: озвучивание ответов локального LLM без сети.

**Статус: стартовый пакет, 3 декабря 2026.** Подготовлены план, desktop runner,
протокол валидации, корпус фраз и презентация плана. Финальных результатов на
Mac/iPhone пока нет. Экспорт собственной INT8 `.pte` и iOS-приложение — следующие
этапы; этот каталог пока не является завершённым проектом для сдачи.

## Принятые решения

- Английский язык основной версии; русский — возможное продолжение.
- ExecuTorch согласован с преподавателем вместо PyTorch Mobile.
- Основной кандидат: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).
  Есть PyTorch inference-код, публичные веса, голос `af_heart`, выход 24 kHz.
- Основной мобильный backend: **ExecuTorch/XNNPACK на CPU**.
- Core ML / Neural Engine — дополнительный эксперимент после CPU-версии.
- Запасной вариант: [Supertonic для ExecuTorch](https://huggingface.co/software-mansion/supertonic-ExecuTorch).
  Решение о переключении принимается по результату короткой проверки экспорта.

Квантизация части модели называется mixed precision. В отчёте нужно перечислить
INT8-операции и оставшиеся FP32-участки. Размер файла сам по себе не доказывает
целочисленное исполнение или ускорение.

## Что находится в каталоге

| Путь | Содержание |
|---|---|
| `src/efficient_tts/` | Загрузка фиксированных весов, desktop benchmark, статистика |
| `data/prompts.jsonl` | Авторские smoke/calibration/evaluation фразы, без пересечения |
| `docs/PLAN.md` | Этапы, контрольные точки и соответствие критериям курса |
| `docs/EXPERIMENTS.md` | Матрица замеров и правила честного сравнения |
| `docs/VALIDATION.md` | Слепое прослушивание и вспомогательные метрики |
| `docs/PAPERS.md` | Обзор первоисточников и связь с экспериментами |
| `docs/START.md` | Оборудование, доступы, токены и команды для Mac |
| `ios/README.md` | Контракт будущего приложения и порядок интеграции |
| `slides/project-plan.pptx` | Подробная презентация плана; результаты помечены как ожидающие замеров |
| `reports/STATUS.md` | Что проверено и что ещё требуется |

## Воспроизводимый запуск desktop baseline

Нужны Python 3.11 и [uv](https://docs.astral.sh/uv/). Команды выполнять из этого
каталога. На Mac установить `espeak-ng` через Homebrew: `brew install espeak-ng`.
На Debian/Ubuntu: `sudo apt-get install espeak-ng libsndfile1`.

```bash
uv sync --frozen --extra model --extra dev
uv run --frozen efficient-tts doctor
uv run --frozen --extra model efficient-tts download
uv run --frozen --extra model efficient-tts benchmark \
  --device cpu --device-label macbook-m5 --precision fp32 \
  --threads 4 --warmup 1 --repeats 1 --split smoke --output runs/mac-cpu-smoke
```

Английский spaCy-пакет `en_core_web_sm` зафиксирован как зависимость по URL версии
3.8.0 и hash в lockfile, чтобы Misaki не устанавливал его скрыто во время замера.
Загрузки и инициализация исключаются из тёплых замеров. Для офлайн-демонстрации
все ресурсы предварительно прогреваются и включаются в manifest релиза.

Исходная модель на GPU Mac:

```bash
env -u PYTORCH_ENABLE_MPS_FALLBACK uv run --frozen --extra model efficient-tts benchmark \
  --device mps --device-label macbook-m5 --precision fp32 \
  --threads 4 --split smoke --output runs/mac-mps-smoke
```

Если оператор MPS не поддерживается, runner должен завершиться ошибкой. Отдельный
запуск с `PYTORCH_ENABLE_MPS_FALLBACK=1` и `--allow-mps-fallback` допустим как
**MPS+CPU fallback**, но не как доказательство чистого GPU baseline. Тогда для
строгого GPU baseline потребуется CUDA-устройство или перенос соответствующего
оператора с проверкой эквивалентности. Docker на Mac не предоставляет MPS.

Для ранней проверки чувствительности доступна **desktop-only** динамическая
INT8-квантизация Linear/LSTM в predictor/text encoder:

```bash
uv run --frozen --extra model efficient-tts benchmark \
  --device cpu --device-label macbook-m5 --precision eager-int8 \
  --threads 4 --split smoke --output runs/mac-eager-int8-smoke
```

Это отдельная диагностика. Её нельзя выдавать за ExecuTorch INT8 и переносить на
телефон как готовый результат. Desktop и mobile должны получить собственные
сравнения FP32/INT8 с совпадающим backend и одинаковыми настройками.

Окончательные desktop замеры: заменить `--split smoke` на `--split evaluation`,
оставить 3 прогрева и 5 повторов. Каталог результата должен быть новым.

```bash
uv run --frozen efficient-tts compare \
  --baseline runs/mac-cpu-eval --candidate runs/mac-eager-int8-eval \
  --output artifacts/desktop-speedup.json
uv run --frozen --extra dev pytest -q
uv sync --frozen --extra slides
uv run --frozen --extra slides python scripts/build_slides.py
```

Runner сохраняет WAV для первого повтора каждой фразы, сырые замеры JSONL,
metadata и сводку. Замер охватывает текст → waveform на host, включая G2P,
исключая запись WAV и воспроизведение. TTFA означает готовность первого целого
чанка, а не начало воспроизведения в динамике. GPU синхронизируется перед/после
замеров. `compare` сравнивает только совпадающие CPU-условия и считает парный
bootstrap по фразам.

## Docker

```bash
docker build -t efficient-tts:baseline .
docker run --rm -v "$PWD/artifacts:/app/artifacts" efficient-tts:baseline download
docker run --rm -v "$PWD/artifacts:/app/artifacts" -v "$PWD/runs:/app/runs" \
  efficient-tts:baseline benchmark --device cpu --device-label linux-cpu \
  --precision fp32 --output runs/docker-smoke
```

Dockerfile фиксирует Python, uv и Python lockfile. Digest базовых образов,
версии apt-пакетов пока не зафиксированы; это задача
этапа воспроизводимости. Docker-сборка в текущей VM не проверялась.

## Планируемые результаты

| Устройство | Режим | Результат |
|---|---|---|
| MacBook M5 | PyTorch FP32 CPU | Ожидает запуска на Mac |
| MacBook M5 | PyTorch FP32 MPS GPU | Ожидает проверки операторов без fallback |
| MacBook M5 | ExecuTorch FP32 / INT8 CPU | Ожидает экспорта и замеров |
| iPhone 17 | ExecuTorch FP32 / INT8 CPU | Ожидает iOS-интеграции и замеров |
| iPhone 17 | Core ML, разрешён ANE | Необязательное расширение |

Метрики: p50/p95 latency, RTF, TTFA, размер артефактов и peak memory. Экспертное
прослушивание обязательно; WER и предсказанный MOS дополняют его. Ускорение,
потеря качества и использование ANE не предполагаются заранее.

Связь с LLM в основной версии — фиксированный поток текстовых ответов. Полная
интеграция LLM и конкуренция за CPU/память — расширение после выполнения критериев.
