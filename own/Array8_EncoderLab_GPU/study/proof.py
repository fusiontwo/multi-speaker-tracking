"""Place actual assets at paper width and check a real LibreOffice PPTX roundtrip."""

from pathlib import Path
import subprocess
import os
import zipfile
import tempfile
import re
import pymupdf as pdf
from .render import F


def libre(src, target, out, profile):
    subprocess.run(
        [
            "libreoffice",
            "-env:UserInstallation=" + profile.as_uri(),
            "--headless",
            "--convert-to",
            target,
            "--outdir",
            str(out),
            str(src),
        ],
        check=True,
        timeout=80,
    )


def slide_parts(f, doc):
    """Reuse original vector pages, repeating the header on long table excerpts."""
    w, h = doc[0].rect.width, doc[0].rect.height
    parts = []
    if f.stem == "table2_performance":
        with f.with_suffix(".csv").open(encoding="utf-8-sig") as src:
            count = len(src.readlines()) - 1
        end = 20 + count * 11.4
        for i in range(0, count, 18):
            parts.append(
                [(0, 20), (20 + 11.4 * i, 20 + 11.4 * min(i + 18, count)), (end, h)]
            )
    elif f.stem in ("04_unique_matches", "05_joint_errors"):
        count = round((h - 16) / 184)
        parts = [[(i * 184, i * 184 + 178), (count * 184, h)] for i in range(count)]
    else:
        yield f.stem, h, f.with_suffix(".png").read_bytes()
        return
    for i, clips in enumerate(parts):
        sheet = pdf.open()
        height = sum(b - a for a, b in clips)
        page = sheet.new_page(width=w, height=height)
        top = 0
        for a, b in clips:
            page.show_pdf_page(
                pdf.Rect(0, top, w, top + b - a), doc, 0, clip=pdf.Rect(0, a, w, b)
            )
            top += b - a
        yield f.stem + "_" + str(i + 1), height, page.get_pixmap(dpi=330).tobytes()


def main():
    paths = sorted(f for f in F.glob("*/*.pdf") if f.parent.name != "proofs")
    out = F / "proofs"
    out.mkdir(exist_ok=True)
    book = pdf.open()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        pages = []
        titles = []
        odp = tmp / "placement.odp"
        with zipfile.ZipFile(odp, "w") as z:
            z.writestr("mimetype", "application/vnd.oasis.opendocument.presentation")
            files = [
                ("/", "application/vnd.oasis.opendocument.presentation"),
                ("content.xml", "text/xml"),
                ("styles.xml", "text/xml"),
            ]
            ns = '''xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0" xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" xmlns:fo="urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0" xmlns:xlink="http://www.w3.org/1999/xlink" office:version="1.3"'''
            z.writestr(
                "styles.xml",
                f'<office:document-styles {ns}><office:automatic-styles><style:page-layout style:name="wide"><style:page-layout-properties fo:page-width="33.867cm" fo:page-height="19.05cm" style:print-orientation="landscape"/></style:page-layout></office:automatic-styles><office:master-styles><style:master-page style:name="Default" style:page-layout-name="wide"/></office:master-styles></office:document-styles>',
            )
            for i, f in enumerate(paths):
                d = pdf.open(f)
                w, h = d[0].rect.width, d[0].rect.height
                assert w <= 508 and h <= 705
                p = book.new_page(width=612, height=792)
                p.show_pdf_page(pdf.Rect(52, 54, 52 + w, 54 + h), d, 0)
                for title, h, payload in slide_parts(f, d):
                    titles.append(title)
                    k = min(32.6 / w, 18.2 / h)
                    key = f"Pictures/{len(pages)}.png"
                    z.writestr(key, payload)
                    files.append((key, "image/png"))
                    pages.append(
                        f'<draw:page draw:name="{title}" draw:master-page-name="Default"><draw:frame svg:x="{(33.867 - k * w) / 2:.4f}cm" svg:y="{(19.05 - k * h) / 2:.4f}cm" svg:width="{k * w:.4f}cm" svg:height="{k * h:.4f}cm"><draw:image xlink:href="{key}" xlink:type="simple" xlink:show="embed" xlink:actuate="onLoad"/></draw:frame></draw:page>'
                    )
            z.writestr(
                "content.xml",
                f"<office:document-content {ns}><office:body><office:presentation>"
                + "".join(pages)
                + "</office:presentation></office:body></office:document-content>",
            )
            z.writestr(
                "META-INF/manifest.xml",
                '<manifest:manifest xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
                + "".join(
                    f'<manifest:file-entry manifest:full-path="{n}" manifest:media-type="{v}"/>'
                    for n, v in files
                )
                + "</manifest:manifest>",
            )
        book.save(out / "paper_width.pdf", garbage=4, deflate=True)
        libre(odp, "pptx", tmp, tmp / "profile")
        # Impress may substitute 28 cm for the ODP wide master. Keep actual shape positions.
        with (
            zipfile.ZipFile(tmp / "placement.pptx") as source,
            zipfile.ZipFile(out / "placement.pptx", "w", zipfile.ZIP_DEFLATED) as dest,
        ):
            for f in source.namelist():
                b = source.read(f)
                if f == "ppt/presentation.xml":
                    b = re.sub(
                        b"<p:sldSz[^>]*>", b'<p:sldSz cx="12192000" cy="6858000"/>', b
                    )
                dest.writestr(f, b)
        libre(out / "placement.pptx", "pdf", tmp, tmp / "profile")
        slide = pdf.open(tmp / "placement.pdf")
        assert len(slide) == len(titles)
        (out / "slides.txt").write_text("\n".join(titles) + "\n")
        for p in slide:
            boxes = p.get_image_info()
            assert boxes and all(p.rect.contains(pdf.Rect(b["bbox"])) for b in boxes), (
                p.number,
                p.rect,
                [b["bbox"] for b in boxes],
            )
        preview = Path(os.environ.get("ARRAY8_PROOF_TMP", "/tmp"))
        preview.mkdir(parents=True, exist_ok=True)
        for name, doc in [("slides", slide), ("paper", book)]:
            for i, p in enumerate(doc):
                p.get_pixmap(matrix=pdf.Matrix(1, 1)).save(
                    str(preview / ("array8v3_" + name + str(i) + ".png"))
                )
        (out / "order.txt").write_text(
            "\n".join(str(p.relative_to(F)) for p in paths) + "\n"
        )


if __name__ == "__main__":
    main()
