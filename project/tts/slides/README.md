# Презентация VoiceLab

Актуальные файлы — [project-report.html](project-report.html) и
[project-report.pdf](project-report.pdf): **21 слайд / страница**, формат 16:9.
Это предоставленные автором `VoiceLab.html` и `VoiceLab.pdf` от 5 декабря 2026,
скопированные без изменений под прежними именами для сохранения ссылок.

## Просмотр

HTML открыть двойным кликом. CSS, JavaScript и SVG встроены; сеть для просмотра
не нужна. Используется системный шрифт Arial / sans-serif. Можно прокручивать
страницы или листать клавишами ← / → и PageUp / PageDown; Home / End переходят
к началу / концу. PDF содержит одну страницу 960 × 540 pt на слайд.

Содержание охватывает реализацию MLX / ExecuTorch, квантизацию, протокол,
latency p50/p99, RTF, память, размер весов, CPU time, исходный PyTorch,
повторный iPhone-прогон и выводы. Подробные данные и литература находятся в
[reports/](../reports/) и [docs/PAPERS.md](../docs/PAPERS.md).

## Проверка

Контрольные суммы сверены с предоставленными файлами. Проверены все 21 страницы
PDF через PyMuPDF 1.26.7 и соответствие текстовых SVG-элементов HTML тексту PDF.
В Chrome 146.0.7680.76 проверены локальное открытие без сети, загрузка всех
встроенных изображений, клавиатурная навигация и границы текстовых SVG-элементов.
Протокол и SHA-256: [validation.json](validation.json).

## Генератор прежней расширенной версии

`content.json`, `deck.css`, `deck.js` и скрипты сборки относятся к предыдущей
версии на 42 слайда. Текущие 21 слайд редактируются непосредственно в HTML;
предоставленный PDF хранится как готовый файл. Для генерации расширенной
версии из измеренных данных используйте отдельные выходные пути:

```bash
# Из project/tts
python3 scripts/build_performance_deck.py
python3 scripts/build_html_slides.py --output artifacts/project-report-expanded.html

uv venv artifacts/slides-venv --python 3.11
uv pip install --python artifacts/slides-venv/bin/python -r slides/requirements-render.txt
artifacts/slides-venv/bin/python scripts/render_html_slides.py \
  --html artifacts/project-report-expanded.html \
  --pdf artifacts/project-report-expanded.pdf \
  --qa-dir artifacts/slides-expanded
```

На Mac renderer использует установленный Google Chrome. На Linux потребуется
`artifacts/slides-venv/bin/python -m playwright install chromium` либо
`--chrome /path/to/chrome`. Запуск сборщиков без явных выходных путей
перезаписывает актуальную презентацию прежней расширенной версией.
Старый PPTX также сохранён как архив.
