"""Assemble the native-size vector reading copy and the separate paper captions."""

import argparse
import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageOps

PACKAGE = Path(__file__).resolve().parents[1]


def reader(root, plates):
    with pymupdf.open() as doc:
        toc = []
        for plate in plates:
            with pymupdf.open(root / (plate["path"] + ".pdf")) as figure:
                doc.insert_pdf(figure)
            toc.append([1, plate["label"] + ". " + plate["title"], len(doc)])
        doc.set_toc(toc)
        doc.set_metadata({"title": "Speaker coverage and recovery"})
        doc.save(root / "review/main_figures.pdf", garbage=4, deflate=True, no_new_id=True)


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
        ]
        captions += [
            f"**{plate['label']}.** {plate['short_caption']}",
            "",
            plate["caption"],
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
