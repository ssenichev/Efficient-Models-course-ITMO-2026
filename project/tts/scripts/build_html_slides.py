"""Build the offline HTML deck from reviewed slide content. Standard library only."""
import argparse
import base64
import hashlib
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOOTER = "Efficient NN · VoiceLab · MLX / ExecuTorch · Mac и iPhone · 4 декабря 2026"


def data_uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def numbers(text):
    """Typography only: retain exactly the original characters and their order."""
    return re.sub(r"(?<![\w.,])\d+(?:[.,]\d+)*(?:[%×]|\s(?:MiB|ms|kHz))?(?![\w])",
                  lambda match: '<span class="number">' + match[0] + '</span>', html.escape(text))


def sources(text):
    return re.sub(r"https?://[^\s<>]+", lambda match:
                  f'<a href="{html.escape(html.unescape(match[0]), quote=True)}" target="_blank" rel="noopener noreferrer">{match[0]}</a>',
                  html.escape(text))


def build(output):
    content_path = ROOT / "slides/content.json"
    content = json.loads(content_path.read_text())
    assets = ROOT / "slides/assets"
    fonts = "\n".join(
        f'@font-face{{font-family:"{family}";font-style:normal;font-weight:{weight};font-display:block;'
        f'src:url("{data_uri(assets / filename, "font/woff2")}") format("woff2");}}'
        for family, weight, filename in [
            ("Deck Sans", 400, "sans.woff2"), ("Deck Sans", 700, "sans-bold.woff2"),
            ("Deck Mono", 400, "mono.woff2")])
    css = (ROOT / "slides/deck.css").read_text()
    javascript = (ROOT / "slides/deck.js").read_text()
    slides = []
    for i, item in enumerate(content, 1):
        classes = ["slide"]
        if item.get("cover"):
            classes.append("cover")
        if item.get("image"):
            classes.append("figure-slide")
        bullet_html = ''.join(f'<li data-preserved="bullet">{numbers(line)}</li>' for line in item.get('bullets', []))
        body = f'<div class="content"><ul class="bullet-list">{bullet_html}</ul></div>'
        if item.get("table"):
            table = item["table"]
            headers = ''.join(f'<th data-preserved="table-header">{html.escape(value)}</th>' for value in table["headers"])
            rows = ''.join('<tr>' + ''.join(f'<td data-preserved="table-cell">{html.escape(value)}</td>' for value in row) + '</tr>' for row in table["rows"])
            body = f'<div class="content"><table class="metrics-table"><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table></div>'
        if item.get("image"):
            original = ROOT / item["image"]
            vector = assets / "native-results.svg"
            rendered = vector if original.name == "native-results.png" and vector.exists() else original
            mime = "image/svg+xml" if rendered.suffix == ".svg" else "image/png"
            original_mime = "image/svg+xml" if original.suffix == ".svg" else "image/png"
            body = (f'<div class="content figure-body"><a class="chart-link" href="{data_uri(original, original_mime)}" '
                    f'data-original-image="{html.escape(item["image"])}" aria-label="Увеличить график">'
                    f'<img src="{data_uri(rendered, mime)}" alt="{html.escape(item["title"])}"></a></div>')
        notes = (f'<aside class="annotation"><span class="note-label">Условия<br>и вывод</span>'
                 f'<p data-preserved="notes">{html.escape(item["notes"])}</p></aside>') if item.get("notes") else '<div></div>'
        links = '<div class="sources">' + ''.join(f'<p data-preserved="source">{sources(value)}</p>' for value in item.get('sources', [])) + '</div>'
        slides.append(f'''<div class="slide-frame" id="slide-{i}" data-index="{i - 1}">
<section class="{' '.join(classes)}" data-number="{i}" aria-roledescription="slide" aria-labelledby="title-{i}">
<header><p class="eyebrow" data-preserved="section">{html.escape(item['section'])}</p>
<h1 id="title-{i}" data-preserved="title">{html.escape(item['title'])}</h1></header>
{body}{notes}{links}
<footer class="slide-footer"><span>{FOOTER}</span><span class="page-number">{i:02d} <span>/ {len(content):02d}</span></span></footer>
</section></div>''')
    payload = json.dumps(content, ensure_ascii=False).replace('</', '<\\/')
    license_payload = json.dumps((assets / "FONT-LICENSE.txt").read_text()).replace('</', '<\\/')
    document = f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="VoiceLab: Kokoro MLX GPU и ExecuTorch FP32/INT8 CPU на Mac и iPhone. Производительность, p50/p95/p99, RTF и память.">
<meta name="source-sha256" content="{hashlib.sha256(content_path.read_bytes()).hexdigest()}">
<title>VoiceLab — Efficient NN · {len(content)} слайдов</title><style>{fonts}\n{css}</style></head>
<body><nav class="toolbar" aria-label="Управление презентацией">
<strong>VoiceLab / Efficient NN</strong><span class="help">← → листать · O обзор · график увеличивается по клику</span>
<button id="previous" aria-label="Предыдущий слайд">←</button><output id="counter">1 / {len(content)}</output>
<button id="next" aria-label="Следующий слайд">→</button><button id="overview" aria-pressed="false">Обзор</button>
<button id="fullscreen">На весь экран</button><button id="print">Печать / PDF</button></nav>
<main class="deck" aria-label="Техническая презентация VoiceLab">{''.join(slides)}</main>
<dialog id="chart-dialog" aria-label="График в полном размере"><div class="dialog-bar"><strong>График в полном размере</strong>
<button id="close-chart">Закрыть</button></div><div class="zoom-scroll"><img alt="График результатов VoiceLab"></div></dialog>
<script type="application/json" id="source-content">{payload}</script>
<script type="application/json" id="font-license">{license_payload}</script>
<script>{javascript}</script></body></html>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document)
    print(f"{output}: {len(content)} slides, {output.stat().st_size:,} bytes; offline fonts and images embedded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "slides/project-report.html")
    build(parser.parse_args().output)
