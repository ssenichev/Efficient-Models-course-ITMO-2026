# VoiceLab — Kokoro через MLX и ExecuTorch на Mac и iPhone

Текущая цель: рабочий MVP к 5 декабря 2026 — ввести английский текст, получить
локальную речь на Mac и iPhone, сохранить аудио и замеры. MLX-запуски уже
проверены на обоих устройствах. **ExecuTorch/XNNPACK CPU с FP32 и INT8**
проверен в Linux и в нативных Release-сборках Mac и iPhone. Обе программы экспортированы
из закреплённого исходного checkpoint; INT8 использует PT2E dynamic W8A8.

**Новый запуск CPU-версии:** [docs/EXECUTORCH.md](docs/EXECUTORCH.md).
Готовые FP32/INT8 модели можно установить без повторного экспорта.

**Актуальный Mac-прогон, 4 декабря:** 6 фраз × 3 повтора для каждого варианта,
76 WAV с прогревами. Все файлы проверены; thermal state `nominal`.

| Конфигурация | Фиксированные запросы | Аудио / время синтеза | Aggregate RTF | Latency p50 |
|---|---:|---:|---:|---:|
| Mac17,2, MLX original checkpoint | 18 | 87.90 / 4.942 s | 0.0562 | 192 ms |
| Mac17,2, MLX mixed 8-bit | 18 | 88.05 / 5.125 s | 0.0582 | 195 ms |
| Mac17,2, ExecuTorch FP32 CPU | 18 | 87.68 / 6.697 s | 0.0764 | 264 ms |
| Mac17,2, ExecuTorch mixed INT8 CPU | 18 | 87.68 / 6.282 s | 0.0716 | 256 ms |
| iPhone18,3, ExecuTorch FP32 CPU | 18 | 88.20 / 11.091 s | 0.1258 | 418 ms |
| iPhone18,3, ExecuTorch mixed INT8 CPU | 18 | 87.90 / 12.527 s | 0.1425 | 469 ms |
| iPhone18,3, MLX mixed 8-bit | 18 | 88.35 / 10.176 s | 0.1152 | 413 ms |

Первый синтез, warmup и произвольные запросы исключены. Все строки — нативные
прогоны 4 декабря. На Mac CPU
aggregate RTF INT8 ниже на 6.2%, размер `.pte` — 310.3 → 106.6 MiB (−65.6%).
На iPhone INT8 RTF, напротив, выше на 13.3%: уменьшение программы не гарантирует
ускорения. Обе CPU-версии работают быстрее real time. Это небольшой фиксированный набор;
результаты не гарантируют ускорения других
нагрузок. Сравнение MLX и ExecuTorch включает разные реализации/адаптации графа.
Строгое сравнение с неизменённым eager PyTorch остаётся отдельным экспериментом.
В качественной A/B-проверке одного слушателя FP32 предпочли во всех 3 парах:
текущий INT8 заметно искажает голос. ASR WER 0 этого не выявил.
Для демонстрации рекомендуются FP32 CPU или MLX; подробности:
[EXPERT_LISTENING.md](reports/EXPERT_LISTENING.md).
Таблицы и ограничения:
[NATIVE_RESULTS.md](reports/NATIVE_RESULTS.md),
[ранний пилот MLX](reports/LOCAL_ANALYSIS.md),
[презентация PDF](slides/project-report.pdf) · [автономный HTML](slides/project-report.html).

## Что используем

Один SwiftUI app target для macOS и iOS, общий engine и UI. Синтез:
`MLX Audio Swift → Kokoro → MLX/Metal GPU → WAV → AVAudioPlayer`.
Второй путь: `Kokoro → ExecuTorch 1.5.0 → XNNPACK CPU + portable kernels → WAV`.
Он запускает настоящие FP32/INT8 `.pte`; MLX не выполняет его нейросетевую часть.
Сеть нужна для первой загрузки MLX-весов и английского G2P. CPU-веса включаются
в app из проверенного bundle. После подготовки ресурсов
проверяем повторный запуск в авиарежиме. Текст не отправляется в TTS API.

Модели: `mlx-community/Kokoro-82M-bf16` и готовый `Kokoro-82M-8bit`,
голос `af_heart`, 24 kHz. `4bit` доступен как непроверенный экспериментальный
вариант. Для MLX используются готовые квантизованные веса. ExecuTorch-расширение
отдельно выполняет PT2E dynamic W8A8. Аудит точных MLX snapshots показал:
repository с именем `bf16` хранит все тензоры в F32; 8-bit упаковывает веса,
соответствующие 16.1% элементов baseline. Tensor payload сокращён на 11.6%.
Это сведения о хранении весов; точность всех операций отдельно не профилирована.

MLX Audio Swift зафиксирован на commit
`df2a2546705f50ca267037702a34cd63aa6e35a6` (v0.1.8), MLX Swift — `0.33.0`.
Это сторонняя реализация модели; наш вклад — приложение, интеграция, сборка,
сохранение результатов и оценка работы на имеющихся устройствах.
Проверенное полное дерево Swift-зависимостей сохранено в
`apple/Dependencies/Package.resolved`; скрипты восстанавливают его после XcodeGen.
Пакет ExecuTorch 1.5.0 закреплён отдельно в `apple/Packages/ExecuTorch/UPSTREAM.json`.

## Первый запуск на Mac

Нужны Apple Silicon Mac, macOS 15+, **Xcode 26+ со Swift 6.2**, полноценный
установленный Metal toolchain и сеть. Swift 6.2 требуется зависимостям проекта;
сам app target использует language mode Swift 5 для совместимости concurrency.

Из корня репозитория:

```bash
cd project/tts
brew install xcodegen
bash scripts/mlx_mac.sh
```

Скрипт генерирует Xcode-проект, собирает Release macOS app и открывает его.
Если Xcode выбран неверно, выберите установленный Xcode в Settings → Locations →
Command Line Tools. Для локального Mac-запуска Apple Account не требуется.
Первое разрешение Swift Packages и сборка MLX могут занять несколько минут.

В приложении оставить **BF16**, нажать **«Озвучить»**. Первый запуск скачивает веса
и G2P-ресурсы. Затем нажать **«Запустить 6 фраз»** и экспортировать JSON/CSV/WAV.
Повторить для **8-bit**, если BF16 уже работает. 4-bit — дополнительная проверка.

Если сборка остановилась, вернуть `artifacts/mlx-mac-build.log`; если приложение
показало ошибку, вернуть её текст. Не менять версии зависимостей вслепую.

## iPhone

```bash
bash scripts/mlx_open_xcode.sh
```

В Xcode выбрать target `VoiceLab`, Signing & Capabilities → свою Team, уникальный
Bundle Identifier, затем подключённый **реальный iPhone** и Run. Нужны iOS 18+,
Developer Mode и доверие Mac. Scheme запускает Release. На iPhone повторить BF16
и короткий прогон, затем 8-bit. Во время синтеза держать приложение на экране.
Подробные шаги: [docs/START.md](docs/START.md).

## Что сохраняется

Каждый синтез создаёт Float32 WAV, обновляет `results.json` и `results.csv` в
Documents/VoiceLab/<session>. На Mac кнопка **«Сохранить результаты в папку…»**
открывает выбор папки и копирует туда отдельную папку с JSON, CSV и WAV.
Кнопка **«Открыть папку результатов»** показывает все сессии в Finder, включая
запуски до перезапуска приложения. Если в текущем запуске ещё нет измерений,
сохранение выбирает последнюю сессию с `results.json`. Существующие копии
не перезаписываются. На iPhone файлы передаются через меню «Поделиться»/AirDrop.
JSON включает:

- устройство, ОС, build configuration и версии MLX;
- repository и snapshot revision модели, config hash, размер model resources;
- фразу, голос, seed, длину аудио, время синтеза и thermal state;
- активную/кэшированную память MLX и peak active allocation.

RTF = время синтеза / длительность аудио. RTF < 1 — быстрее реального времени.
Таймер включает G2P, GPU и готовность host samples; загрузка, WAV I/O и playback
исключены. Первый синтез помечается отдельно; batch делает один прогрев.
Память MLX allocator отличается от RAM всего приложения. Энергия и TTFA реального
потокового аудио пока не измеряются: текущий Kokoro API возвращает целую фразу.

Сводка из выгрузок, без сторонних Python-зависимостей:

```bash
python3 scripts/summarize_mlx.py /path/mac/results.json /path/iphone/results.json
```

Результат: `reports/MLX_RESULTS.md`. Не объединяются разные модели, snapshots,
устройства и Debug/Release. Для listening validation прослушать 3–6 сохранённых
фраз и записать заметные ошибки. Подготовлены 3 пары A/B; оценки пока не получены.
Первый синтез на iPhone занимает 16.415 s плюс отдельная подготовка модели
12.427 s, которая может включать сетевую загрузку. Для демонстрации полезен
предварительный синтез. Прогретые batch original/8-bit на Mac получены;
[CHECKPOINT_COMPARISON.md](reports/CHECKPOINT_COMPARISON.md) сопоставляет
медианы одинаковых фраз при разном числе повторов.

## Воспроизвести анализ и презентацию

Основной формат презентации — [HTML](slides/project-report.html) и
[PDF](slides/project-report.pdf), 40 слайдов / страниц. Шрифты и график встроены
в HTML; сеть для просмотра не нужна. PDF экспортирован через Chrome и проверен
по всем страницам. Архивный PPTX сохранён как исходный материал.

```bash
python3 scripts/build_html_slides.py
```

Экспорт PDF и автоматические проверки: [slides/README.md](slides/README.md).
Текст, порядок, данные и заметки исходника сохранены; замечания к историческим
заметкам — в [slides/REVIEW_NOTES.md](slides/REVIEW_NOTES.md).

Ниже команды для воспроизведения раннего MLX-анализа и архивного PPTX.

Для анализа нужен Python 3.11 и uv; Xcode не требуется. Исходные ZIP с WAV
передаются отдельно и не включены в репозиторий. Их имена и SHA256 находятся
в `reports/data/provenance.json`. JSON/CSV и результаты проверки включены.

```bash
uv sync --frozen --extra analysis --extra slides --extra dev
uv run --frozen --extra analysis python scripts/analyze_exports.py /path/mac-original.zip /path/local.zip /path/mac-8bit.zip
uv run --frozen --extra slides python scripts/build_slides.py --results reports/data/macOS-2026-12-03T20-32-16Z-0F2E67.json reports/data/iOS-2026-12-03T21-25-54Z-8F4027.json reports/data/macOS-2026-12-03T21-01-40Z-7332C2.json --output slides/project-report.pptx
uv run --frozen --extra dev pytest -q
```

Скрипт анализа проверяет WAV, исключает первый синтез/warmup/custom, обновляет
таблицы и графики PNG/PDF. Заголовки safetensors уже сохранены. Для повторного
получения только заголовков точных snapshots из Hugging Face без токена:

```bash
python3 scripts/inspect_checkpoint_headers.py
```

## Структура

| Путь | Содержание |
|---|---|
| `apple/VoiceLab/` | Общий SwiftUI app, actor engine, WAV/JSON/CSV export |
| `apple/project.yml` | XcodeGen specification и pins зависимостей |
| `scripts/mlx_mac.sh` | Сборка и запуск Mac Release |
| `scripts/mlx_open_xcode.sh` | Открытие проекта для iPhone |
| `scripts/summarize_mlx.py` | Таблица по реальным JSON exports |
| `scripts/analyze_exports.py` | Проверка ZIP/WAV, таблицы и графики |
| `scripts/inspect_checkpoint_headers.py` | Аудит хранения весов по точным snapshots |
| `docs/START.md` | Короткая инструкция для пользователя |
| `docs/EXECUTORCH.md` | FP32/INT8 CPU: экспорт, установка, запуск, ограничения |
| `executorch/` | Pinned exporter, CPU runner, проверки и lockfile |
| `docs/PLAN.md` | Актуальный план MVP |
| `slides/project-report.html` | Автономная презентация, 40 слайдов |
| `slides/project-report.pdf` | Проверенный PDF, 40 страниц |
| `slides/README.md` | Сборка, экспорт и проверка презентации |
| `slides/project-report.pptx` | Архив исходного PPTX |
| `reports/LOCAL_ANALYSIS.md` | Основной отчёт по Mac и iPhone |
| `reports/STATUS.md` | Проверено / осталось сделать |
| `docs/archive-cpu/` | Прежний план для продолжения после MVP |

Прежний Python desktop runner и Dockerfile сохранены отдельно. Для MLX-режима
экспорт Python не требуется. Для ExecuTorch-режимов нужен готовый bundle,
установленный через scripts/install_et_assets.sh. Собственный экспорт использует
изолированное Python-окружение executorch/; на телефоне Python не запускается.

## Источники

[MLX](https://ml-explore.github.io/mlx/),
[MLX Audio Swift v0.1.8](https://github.com/Neywa-Labs/mlx-audio-swift/tree/df2a2546705f50ca267037702a34cd63aa6e35a6),
[Kokoro BF16](https://huggingface.co/mlx-community/Kokoro-82M-bf16),
[Kokoro 8-bit](https://huggingface.co/mlx-community/Kokoro-82M-8bit).
Веса сохраняют Apache-2.0 license; сторонние библиотеки — свои лицензии.
Фактическую эффективность показываем измерениями. Превосходство над другими
backend, использование ANE и полное выполнение исходных CPU-критериев пока не заявляются.
