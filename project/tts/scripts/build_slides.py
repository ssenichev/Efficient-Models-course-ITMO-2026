"""Build the project report from editable JSON and optional measured VoiceLab exports."""
import json
import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NAVY, INK, PAPER, ORANGE = "132634", "183541", "F5F3EC", "D85A32"


def textbox(slide, x, y, w, h, text, size=20, color=INK, bold=False):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for index, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color)
        p.space_after = Pt(10)
    return shape


def build(reports=None, output=None):
    data = json.loads((ROOT / "slides/content.json").read_text())
    if reports:
        from summarize_mlx import summarize, quantile
        groups, _ = summarize(reports)
        for item in data:
            platform = item.get("resultsPlatform")
            if not platform:
                continue
            matches = [(key, rows) for key, rows in groups.items() if key[0] == platform]
            if matches:
                item["title"] = platform + ": результаты запусков"
                item["bullets"] = []
                for key, rows in matches[:4]:
                    wall = quantile([r["synthesisSeconds"] for r in rows], .5)
                    rtf = sum(r["synthesisSeconds"] for r in rows) / sum(r["audioSeconds"] for r in rows)
                    peaks = [r["peakMLXActiveBytes"] for r in rows if r.get("peakMLXActiveBytes") is not None]
                    memory = f"MLX peak {max(peaks)/1024**2:.0f} MiB" if peaks else "MLX memory n/a"
                    label = key[7] if key[5] == "ExecuTorch" else key[2].split('/')[-1]
                    item["bullets"].append(f"{label} · {key[1]} · N={len(rows)} · p50 {wall:.2f} s · RTF {rtf:.3f} · {memory}")
                item["bullets"].extend(item.get("contextBullets", [])[:4-len(item["bullets"])])
                item["notes"] = "Результаты из JSON exports. Warmup, первый синтез и custom исключены; RTF aggregate = sum(wall)/sum(audio); memory — MLX allocator. Полная таблица: scripts/summarize_mlx.py."
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for i, item in enumerate(data, 1):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        cover = item.get("cover", False)
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(NAVY if cover else PAPER)
        color = "FFFFFF" if cover else INK
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.16), prs.slide_height)
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor.from_string(ORANGE)
        bar.line.fill.background()
        textbox(slide, 0.65, 0.35, 12, 0.35, item["section"].upper(), 12, ORANGE, True)
        textbox(slide, 0.65, 0.93, 12, 1.1, item["title"], 29 if not cover else 37, color, True)
        bullets = item.get("bullets", [])
        for j, line in enumerate(bullets):
            if len(line) > 180:
                raise ValueError(f"Slide {i}: shorten long body text")
            textbox(slide, 0.72, 2.15 + j * 0.94, 11.9, 0.83, "• " + line, 20, color)
        if item.get("image"):
            from PIL import Image
            path = ROOT / item["image"]
            with Image.open(path) as picture:
                width, height = picture.size
            scale = min(12 / width, 4.5 / height)
            rendered_w, rendered_h = width * scale, height * scale
            slide.shapes.add_picture(str(path), Inches((13.333-rendered_w)/2),
                                     Inches(2.05+(4.5-rendered_h)/2),
                                     width=Inches(rendered_w), height=Inches(rendered_h))
        if item.get("sources"):
            textbox(slide, 0.72, 6.25, 11.9, 0.62, "\n".join(item["sources"]), 10, color)
        textbox(slide, 0.72, 7.03, 11.4, 0.25,
                "Efficient NN · VoiceLab · MLX / ExecuTorch · Mac и iPhone · 4 декабря 2026", 9, color)
        textbox(slide, 12.15, 7.00, 0.5, 0.3, f"{i:02d}", 11, color)
        slide.notes_slide.notes_text_frame.text = item.get("notes", "")
    target = Path(output) if output else ROOT / "slides/project-plan.pptx"
    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(target)
    print(f"{target}: {len(data)} slides")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="*", type=Path, help="Real VoiceLab JSON exports")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.results, args.output)
