# Презентация VoiceLab: HTML и PDF

Основные файлы: [project-report.html](project-report.html) и
[project-report.pdf](project-report.pdf), по 40 слайдов / страниц.
HTML автономный: CSS, JavaScript, шрифты и график встроены в один файл.
Сеть для просмотра не нужна. PDF получен из этого HTML через Google Chrome,
не через PowerPoint или Keynote.

Содержание и порядок сохранены из прежнего PPTX. Изменена вёрстка; заметки
исходника вынесены в нижнюю полосу для самостоятельного чтения. Все тексты,
заметки, источники и изображение автоматически сверяются с `content.json`
и ранее выданным PPTX. Исходный PPTX оставлен как архив, не как основной формат.
Замечания к сохранившимся историческим заметкам: [REVIEW_NOTES.md](REVIEW_NOTES.md).

## Просмотр

Открыть HTML двойным кликом в браузере. Стрелки / PageUp / PageDown листают
слайды, Home / End переходят к началу / концу. Кнопка «Обзор» или O включает
монтаж слайдов. График на слайде 25 увеличивается по клику; Escape закрывает
его. Для показа есть кнопка «На весь экран». Кнопка «Печать / PDF» использует
тот же print CSS: одна страница на слайд, 16:9.

PDF предназначен для отправки и печати, HTML — для локального просмотра.
График сохранён в векторном виде: подписи остаются чёткими при увеличении PDF.
Оригинальное PNG также встроено в HTML. Вне браузера PDF не содержит JavaScript.

## Сборка HTML

Из `project/tts`, Python 3.11+, без сторонних зависимостей:

```bash
python3 scripts/build_html_slides.py
```

Редактируемые исходники: `content.json`, `deck.css`, `deck.js`.
Шрифты DejaVu встроены из локальных WOFF2; лицензия и SHA находятся в `assets/`.
SVG графика получен из `reports/figures/native-results.pdf` без изменения данных.

## Экспорт и проверка PDF

На Mac с установленным Google Chrome:

```bash
uv venv artifacts/slides-venv --python 3.11
uv pip install --python artifacts/slides-venv/bin/python -r slides/requirements-render.txt
artifacts/slides-venv/bin/python scripts/render_html_slides.py
```

На Linux, если Chromium ещё не установлен:

```bash
artifacts/slides-venv/bin/python -m playwright install chromium
artifacts/slides-venv/bin/python scripts/render_html_slides.py
```

Можно указать собственный Chrome через `--chrome /path/to/chrome`. Для удалённого
изолированного renderer предусмотрены `--cdp` и `--browser-url`; они не нужны
для обычной локальной сборки. Обычный browser profile пользователя не используется.

Результат: `project-report.pdf`. Проверки и PNG каждой PDF-страницы сохраняются
в `artifacts/slides-html/`; компактный проверенный протокол — `validation.json`.
Проверяются 40 страниц, текст и заметки каждой страницы, источники, границы
элементов, офлайн-открытие HTML, клавиатура, кнопки, обзор и увеличение графика.
После автоматических проверок требуется просмотреть все страницы PDF: правильные
координаты сами по себе не доказывают читаемость. Для текущей версии все страницы
просмотрены после рендеринга Chrome 146.0.7680.76 / PyMuPDF 1.26.7.
