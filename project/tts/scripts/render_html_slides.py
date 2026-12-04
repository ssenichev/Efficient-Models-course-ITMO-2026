"""Export HTML to PDF with Chromium; verify content/layout and render every PDF page."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

import fitz
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def compact(text):
    return re.sub(r"\s+", "", text)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_reference(content, reference_path):
    """Check preserved content against the previously delivered PPTX, without an office app."""
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    with zipfile.ZipFile(reference_path) as archive:
        names = [name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        if len(names) != len(content):
            raise ValueError("Reference slide count changed")
        for index, item in enumerate(content, 1):
            xml = ET.fromstring(archive.read(f"ppt/slides/slide{index}.xml"))
            text = compact("".join(node.text or "" for node in xml.findall(".//a:t", ns)))
            expected = [item["section"].upper(), item["title"], *item.get("bullets", []), *item.get("sources", [])]
            if not all(compact(value) in text for value in expected):
                raise ValueError(f"Reference visible content differs on slide {index}")
            notes = ET.fromstring(archive.read(f"ppt/notesSlides/notesSlide{index}.xml"))
            notes_text = compact("".join(node.text or "" for node in notes.findall(".//a:t", ns)))
            if compact(item.get("notes", "")) not in notes_text:
                raise ValueError(f"Reference notes differ on slide {index}")


LAYOUT_JS = r"""() => [...document.querySelectorAll('.slide')].map(slide => {
  const errors = [];
  const box = slide.getBoundingClientRect();
  const content = slide.querySelector('.content').getBoundingClientRect();
  for (const node of slide.querySelectorAll('[data-preserved], .slide-footer, .chart-link img')) {
    const r = node.getBoundingClientRect();
    if (r.left < box.left - 1 || r.right > box.right + 1 || r.top < box.top - 1 || r.bottom > box.bottom + 1)
      errors.push(`out of slide: ${node.dataset.preserved || node.tagName}`);
  }
  const list = slide.querySelector('.bullet-list, .metrics-table');
  if (list) {
    const r = list.getBoundingClientRect();
    if (r.top < content.top - 1 || r.bottom > content.bottom + 1) errors.push('bullet list exceeds content area');
  }
  const bands = [...slide.children].filter(node => node.getBoundingClientRect().height > 0);
  for (let i = 1; i < bands.length; ++i)
    if (bands[i].getBoundingClientRect().top < bands[i-1].getBoundingClientRect().bottom - 1) errors.push('overlapping layout bands');
  return {slide: Number(slide.dataset.number), bodyFontPx: list ? Number.parseFloat(getComputedStyle(list).fontSize) : null,
    titleFontPx: Number.parseFloat(getComputedStyle(slide.querySelector('h1')).fontSize), errors};
})"""


def run(args):
    content_path = ROOT / "slides/content.json"
    content = json.loads(content_path.read_text())
    if args.reference_pptx:
        verify_reference(content, args.reference_pptx)
    args.qa_dir.mkdir(parents=True, exist_ok=True)
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        if args.cdp:
            metadata = json.load(urllib.request.urlopen(args.cdp.rstrip("/") + "/json/version", timeout=15))
            # CDP's endpoint can advertise the remote Mac port rather than the forwarded local one.
            from urllib.parse import urlsplit
            endpoint = urlsplit(args.cdp)
            websocket = urlsplit(metadata["webSocketDebuggerUrl"])
            ws_url = f"{websocket.scheme}://{endpoint.netloc}{websocket.path}"
            browser = playwright.chromium.connect_over_cdp(ws_url)
        else:
            chrome = args.chrome
            if not chrome and sys.platform == "darwin":
                candidate = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
                if candidate.exists():
                    chrome = str(candidate)
            browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        version = browser.version
        context = browser.new_context(viewport={"width": 1640, "height": 1040}, device_scale_factor=1)
        context.set_offline(True)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(args.browser_url or args.html.resolve().as_uri(), wait_until="load")
        page.wait_for_function("document.documentElement.dataset.ready === 'true'")
        actual = page.evaluate("""() => [...document.querySelectorAll('.slide')].map(slide => ({
          section: slide.querySelector('[data-preserved=section]').textContent,
          title: slide.querySelector('[data-preserved=title]').textContent,
          bullets: [...slide.querySelectorAll('[data-preserved=bullet]')].map(node => node.textContent),
          sources: [...slide.querySelectorAll('[data-preserved=source]')].map(node => node.textContent),
          notes: slide.querySelector('[data-preserved=notes]')?.textContent || '',
          image: slide.querySelector('[data-original-image]')?.dataset.originalImage || null,
          table: slide.querySelector('.metrics-table') ? {
            headers: [...slide.querySelectorAll('th[data-preserved=table-header]')].map(node => node.textContent),
            rows: [...slide.querySelectorAll('.metrics-table tbody tr')].map(row => [...row.querySelectorAll('td')].map(cell => cell.textContent))
          } : null
        }))""")
        for index, (expected, observed) in enumerate(zip(content, actual), 1):
            for key in ["section", "title", "bullets", "sources", "notes", "image", "table"]:
                fallback = [] if key in ("bullets", "sources") else None if key in ("image", "table") else ""
                if expected.get(key, fallback) != observed[key]:
                    raise ValueError(f"HTML changed {key} on slide {index}")
        if len(actual) != len(content):
            raise ValueError("HTML slide count mismatch")
        page.keyboard.press("Home")
        page.keyboard.press("ArrowRight")
        page.wait_for_function(f"document.getElementById('counter').value === '2 / {len(content)}'")
        page.locator("#previous").click()
        page.wait_for_function(f"document.getElementById('counter').value === '1 / {len(content)}'")
        page.locator("#overview").click()
        assert page.locator(".deck.overview").count() == 1
        page.locator("#overview").click()
        page.locator(".chart-link").first.click()
        assert page.locator("dialog[open]").count() == 1
        page.locator("#close-chart").click()
        page.evaluate("voiceLabDeck.go(0)")
        page.emulate_media(media="print")
        page.evaluate("voiceLabDeck.fitContent()")
        layouts = page.evaluate(LAYOUT_JS)
        failures = [row for row in layouts if row["errors"]]
        if errors or failures:
            raise ValueError({"javascript": errors, "layout": failures})
        page.pdf(path=str(args.pdf), print_background=True, prefer_css_page_size=True,
                 display_header_footer=False, tagged=True, outline=True)
        context.close()
        browser.close()
    pdf_checks = []
    with fitz.open(args.pdf) as document:
        if len(document) != len(content):
            raise ValueError(f"PDF has {len(document)} pages, expected {len(content)}")
        for index, (item, pdf_page) in enumerate(zip(content, document), 1):
            text = compact(pdf_page.get_text())
            preserved = [item["title"], *item.get("bullets", []), *item.get("sources", []), item.get("notes", "")]
            if item.get("table"):
                preserved += item["table"]["headers"] + [cell for row in item["table"]["rows"] for cell in row]
            missing = [value for value in preserved if compact(value) not in text]
            if missing:
                raise ValueError(f"PDF text missing on slide {index}: {missing}")
            if abs(pdf_page.rect.width / pdf_page.rect.height - 16 / 9) > .001:
                raise ValueError(f"PDF aspect ratio changed on page {index}")
            pdf_page.get_pixmap(matrix=fitz.Matrix(4 / 3, 4 / 3)).save(args.qa_dir / f"slide-{index:02d}.png")
            pdf_checks.append({"slide": index, "widthPt": pdf_page.rect.width, "heightPt": pdf_page.rect.height,
                               "textPreserved": True, "links": len(pdf_page.get_links())})
        for start in range(0, len(document), 4):
            with fitz.open() as contact:
                sheet = contact.new_page(width=1600, height=900)
                for offset in range(min(4, len(document) - start)):
                    x, y = (offset % 2) * 800, (offset // 2) * 450
                    sheet.show_pdf_page(fitz.Rect(x, y, x + 800, y + 450), document, start + offset)
                sheet.get_pixmap(matrix=fitz.Matrix(1.6, 1.6)).save(args.qa_dir / f"contact-{start+1:02d}-{min(start+4,len(document)):02d}.png")
    report = {"renderer": f"Google Chrome / Chromium {version}", "pdfRasterizer": f"PyMuPDF {fitz.VersionBind}",
              "sourceSlides": len(content), "pdfPages": len(pdf_checks), "referencePPTXContentPreserved": True if args.reference_pptx else None,
              "htmlTextNotesLinksImagesPreserved": True, "offlineLocalOpeningPassed": True,
              "htmlAndPDFTableCellsPreserved": True,
              "keyboardButtonsOverviewAndChartDialogPassed": True, "javascriptErrors": errors,
              "contentSHA256": sha256(content_path), "htmlSHA256": sha256(args.html), "pdfSHA256": sha256(args.pdf),
              "layout": layouts, "pdf": pdf_checks}
    (args.qa_dir / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Exported {len(content)} pages: {args.pdf}")
    print(f"All content, notes, sources, layout bounds and navigation passed; rendered every PDF page to {args.qa_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=ROOT / "slides/project-report.html")
    parser.add_argument("--pdf", type=Path, default=ROOT / "slides/project-report.pdf")
    parser.add_argument("--qa-dir", type=Path, default=ROOT / "artifacts/slides-html")
    parser.add_argument("--chrome", help="Local Chrome executable; defaults to installed Chrome on macOS")
    parser.add_argument("--cdp", help="Optional isolated browser CDP endpoint, including an SSH tunnel")
    parser.add_argument("--browser-url", help="HTML URL on the remote renderer when using CDP")
    parser.add_argument("--reference-pptx", type=Path, help="Optional reference when only layout changes; omit for edited content")
    run(parser.parse_args())
