# Презентация VoiceLab: производительность

Основные файлы — [project-report.html](project-report.html) и
[project-report.pdf](project-report.pdf): 42 слайдов / страниц.
Пять прежних слайдов 7–11 с обзорами отдельных статей убраны. Материал
перестроен вокруг измерений; подробный обзор литературы остался в
[docs/PAPERS.md](../docs/PAPERS.md).

В презентации 21 график(ов): p50/p95/p99 в таблицах, latency/RTF,
распределения, длины фраз, paired speedup, веса, process memory, CPU time,
load time, проходы корпуса, thermal state и исходная PyTorch CPU/MPS.
Основная серия: 5 400 native + 900 eager запросов. Поздний iPhone F32-контроль
из 90 запросов показан отдельно; он не смешивается с основной матрицей.

## Просмотр

HTML открыть двойным кликом. Сеть не нужна: CSS, JavaScript, WOFF2 и SVG
встроены в один файл. Стрелки / PageUp / PageDown листают, Home / End
переходят к началу / концу, O / «Обзор» показывает монтаж. График увеличивается
по клику; Escape закрывает его. Есть полноэкранный режим и печать в PDF.
PDF получен из этого HTML через Chrome; на каждый слайд — одна страница 16:9.
Графики в PDF векторные. Старый PPTX — архив прежней версии, он не обновлялся.

## Сборка

Из `project/tts` после анализа данных:

```bash
python3 scripts/build_performance_deck.py
python3 scripts/build_html_slides.py
```

Первый скрипт читает `reports/data/performance-summary.json` и требует полные
12 native условий по 450 запросов. При наличии добавляет реальный eager
baseline и поздний thermal-контроль из их summary. Числа / тексты / таблицы
записываются в `slides/content.json`. Визуалы — из `reports/figures/`.
HTML builder использует стандартную библиотеку Python; renderer требует:

```bash
uv venv artifacts/slides-venv --python 3.11
uv pip install --python artifacts/slides-venv/bin/python -r slides/requirements-render.txt
artifacts/slides-venv/bin/python scripts/render_html_slides.py
```

На Mac автоматически используется установленный Google Chrome. На Linux:
`artifacts/slides-venv/bin/python -m playwright install chromium`.
Также поддержан `--chrome /path/to/chrome`. `--cdp` / `--browser-url` нужны
только для удалённого изолированного renderer; обычный browser profile не используется.
`--reference-pptx` не задавать: содержание этой деки намеренно изменено.

## Приёмка

Автоматически сверяются HTML и PDF: все тексты, числа, таблицы, заметки,
источники, число страниц, 16:9, границы блоков, offline opening, навигация,
обзор и увеличение графиков. Каждая страница PDF рендерится в PNG для
обязательного визуального просмотра. Шрифты DejaVu и их лицензия — в `assets/`.

Текущая версия проверена через Chrome 146.0.7680.76 и PyMuPDF 1.26.7.
Все 42 страниц просмотрены в конечном PDF. Протокол с SHA:
[validation.json](validation.json). QA-изображения остаются в
`artifacts/slides-performance/` на рабочей машине.
