"""Assemble the native-size vector reading copy and the separate paper captions."""

import argparse
import json
import os
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

PACKAGE = Path(__file__).resolve().parents[1]
FONTS = Path(os.environ.get("PAPER_TIMES_DIR", PACKAGE.parents[1] / ".runtime/observation_fonts"))
SIZE = 9
LEADING = 11.3


def lines_for_text(words, font, width, indent):
    lines = []
    line = []
    for word in words.split():
        candidate = " ".join(line + [word])
        if line and font.text_length(candidate, fontsize=SIZE) > width - (indent if not lines else 0):
            lines.append(" ".join(line))
            line = []
        line.append(word)
    return lines + [" ".join(line)]


def reader(root, plates):
    doc = pymupdf.open()
    font = pymupdf.Font(fontfile=str(FONTS / "Times.TTF"))
    bold = pymupdf.Font(fontfile=str(FONTS / "Timesbd.TTF"))
    toc = []
    for plate in plates:
        with pymupdf.open(root / (plate["path"] + ".pdf")) as figure:
            area = figure[0].rect
            blocks = []
            left = area.width * 0.035
            for key, label in [
                ("finding", plate["label"] + ".  Finding: "),
                ("implication", "Implication: "),
            ]:
                indent = bold.text_length(label, fontsize=SIZE)
                lines = lines_for_text(plate[key], font, area.width - 2 * left, indent)
                blocks.append((label, indent, lines))
            h = sum(LEADING * len(lines) + 3 for _, _, lines in blocks)
            page = doc.new_page(width=area.width, height=area.height + h + 8)
            page.show_pdf_page(area, figure, 0)
            page.insert_font(fontname="TimesRegular", fontfile=str(FONTS / "Times.TTF"))
            page.insert_font(fontname="TimesBold", fontfile=str(FONTS / "Timesbd.TTF"))
            y = area.height + SIZE
            for label, indent, lines in blocks:
                page.insert_text((left, y), label, fontsize=SIZE, fontname="TimesBold")
                for i, line in enumerate(lines):
                    x = left + (indent if i == 0 else 0)
                    page.insert_text((x, y), line, fontsize=SIZE, fontname="TimesRegular")
                    y += LEADING
                y += 3
            toc.append([1, plate["label"] + ". " + plate["title"], len(doc)])
    doc.set_toc(toc)
    doc.set_metadata({"title": "Speaker coverage and recovery · observation figures"})
    doc.save(root / "review/main_figures.pdf", garbage=4, deflate=True, no_new_id=True)
    doc.close()


def proof(root, plates):
    thumbs = []
    for p in plates:
        with pymupdf.open(root / (p["path"] + ".pdf")) as doc:
            pix = doc[0].get_pixmap(dpi=128, alpha=False)
            thumbs.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    gap = 13
    rowsets = [[thumbs[0]], thumbs[1:3], thumbs[3:5], [thumbs[5]]]
    canvas = Image.new(
        "RGB",
        (
            max(sum(im.width for im in row) + gap * (len(row) - 1) for row in rowsets) + gap * 2,
            sum(max(im.height for im in row) for row in rowsets) + gap * (len(rowsets) + 1),
        ),
        "#e6e6e6",
    )
    y = gap
    for row in rowsets:
        x = gap
        for im in row:
            canvas.paste(im, (x, y))
            x += im.width + gap
        y += max(im.height for im in row) + gap
    canvas.save(root / "review/print_proof.png", optimize=True)
    ImageOps.grayscale(canvas).save(root / "review/grayscale_proof.png", optimize=True)


def main(root):
    plates = json.loads((PACKAGE / "captions/plates.json").read_text())
    (root / "review").mkdir(exist_ok=True, parents=True)
    (root / "captions").mkdir(exist_ok=True, parents=True)
    guide = [
        "# Speaker coverage and recovery",
        "",
        "[Open the overview and four main figures with captions (PDF)](main_figures.pdf)",
        "",
    ]
    captions = ["# Paper captions", ""]
    for plate in plates:
        standalone = "../" + plate["path"]
        guide += [
            f"[![{plate['label']}. {plate['title']}]({standalone}.png)]({standalone}.pdf)",
            "",
            f"**{plate['label']}. Finding:** {plate['finding']}",
            "",
            f"**Implication:** {plate['implication']}",
            "",
        ]
        captions += [
            f"**{plate['label']}.** {plate['caption']}",
            "",
            f"{plate['source']} · [Vector figure]({standalone}.pdf)",
            "",
        ]
    guide += [(PACKAGE / "scripts/review_body.md").read_text().strip(), ""]
    (root / "review/publication_review.md").write_text("\n".join(guide))
    (root / "captions/english.md").write_text("\n".join(captions))
    reader(root, plates[:-1])
    proof(root, plates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=PACKAGE)
    main(parser.parse_args().output.resolve())
