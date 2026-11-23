"""Typeset the Markdown observation report with the generated vector figures and embedded Korean fonts."""

from html import escape
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from common import HERE, OUT


def inline(s):
    s = escape(s)

    def link(m):
        label, path = m.groups()
        if not path.startswith("http"):
            absolute = (HERE / "observation_report" / path).resolve()
            path = "https://github.com/fusiontwo/multi-speaker-tracking/blob/main/" + str(
                absolute.relative_to(HERE.parents[3])
            )
        return f'<a href="{path}">{label}</a>'

    return re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s))


def main():
    md = (HERE / "observation_report/research_observation_report.md").read_text().splitlines()
    blocks = []
    i = 0
    figures = {
        "Six baselines": "six_baselines",
        "Observation 1": "01_failure_landscape",
        "Observation 2": "02_speaker_coverage",
        "Observation 3": "04_target_access",
        "Observation 4": "S1_spatial_evidence",
    }
    while i < len(md):
        s = md[i]
        if s.startswith("|"):
            rows = []
            while i < len(md) and md[i].startswith("|"):
                cells = [c.strip() for c in md[i].strip("|").split("|")]
                i += 1
                if all(set(c) <= set(":- ") for c in cells):
                    continue
                tag = "td" if rows else "th"
                rows.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            blocks.append("<table>" + "".join(rows) + "</table>")
            continue
        if s.startswith("# "):
            blocks.append("<h1>" + inline(s[2:]) + "</h1>")
        elif s.startswith("## "):
            name = s[3:]
            cla = "summary" if name.startswith("The three") else "section"
            blocks.append(f'<h2 class="{cla}">' + inline(name) + "</h2>")
            key = next((k for k in figures if name.startswith(k)), None)
            if key:
                folder = "figures_supplementary" if figures[key].startswith("S") else "figures_main"
                if key == "Six baselines":
                    folder = "tables"
                p = OUT / folder / (figures[key] + ".svg")
                blocks.append(f'<img src="{p.as_uri()}" alt="{escape(key)}">')
        elif s.startswith("- "):
            blocks.append('<p class="bullet">• ' + inline(s[2:]) + "</p>")
        elif s:
            blocks.append("<p>" + inline(s) + "</p>")
        i += 1
    css = """@page { size:A4; margin:17mm 17mm 16mm; @bottom-right { content:counter(page); font:9pt sans-serif; color:#687680; } }
    body { font:9.6pt/1.63 "Noto Sans CJK KR",sans-serif; color:#22313b; margin:0; }
    h1,h2 { font-family:"DejaVu Sans","Noto Sans CJK KR",sans-serif; line-height:1.22; }
    h1 { font-size:23pt; max-width:164mm; margin:4mm 0 7mm; }
    h2 { font-size:15pt; margin:1mm 0 5mm; } .section {break-before:page}
    h2.summary {font-size:12pt;color:#23658a} p {margin:3mm 0;orphans:2;widows:2}
    img {width:100%;margin:2mm 0 3mm} table {border-collapse:collapse;font-size:9.1pt;line-height:1.56;width:100%;margin-bottom:5mm}
    td,th {vertical-align:top;text-align:left;padding:2.5mm 2mm;border-bottom:.3pt solid #c3cbd0}
    th {border-top:1pt solid #23658a;color:#194c68} tr {break-inside:avoid} strong {font-weight:700}
    a {color:#165575;text-decoration:none} .bullet {padding-left:2mm}"""
    html = (
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>Which speakers are left out?</title><style>'
        + css
        + "</style><body>"
        + "".join(blocks)
        + "</body></html>"
    )
    with TemporaryDirectory(dir="/tmp") as tmp:
        original = Path(tmp) / "report.html"
        original.write_text(html)
        path = OUT / "observation_report/research_observation_report.pdf"
        subprocess.run(
            [
                "google-chrome",
                "--headless",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-pdf-header-footer",
                "--allow-file-access-from-files",
                "--user-data-dir=" + tmp + "/profile",
                "--print-to-pdf=" + str(path),
                original.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        p1 = subprocess.check_output(["pdftotext", "-f", "1", "-l", "1", str(path), "-"], text=True)
        assert all(
            s in p1
            for s in [
                "The three strongest",
                "The most promising research problem",
                "What the evidence does not support",
            ]
        )


if __name__ == "__main__":
    main()
