"""Typeset the two local reports and the measured figure plates; system Python has markdown-it."""
import html
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from markdown_it import MarkdownIt

OUT=Path('results/baseline_reanalysis').resolve()
STYLE="""
@page { size:A4; margin:17mm 15mm 16mm; }
body { margin:0; color:#243442; font-family:"Noto Sans CJK KR",sans-serif; font-size:9.1pt; line-height:1.6; }
h1,h2,h3 { color:#173f52; line-height:1.35; break-after:avoid-page; } h1 {font-size:21pt;}
h2 {font-size:14pt; margin:1.15em 0 .45em; border-bottom:1px solid #adbdc4;padding-bottom:3px;}
h3 {font-size:11pt;margin:.95em 0 .3em;} p {margin:.5em 0; orphans:3;widows:3;}
a {color:#125477;text-decoration:none;} table {width:100%;border-collapse:collapse;font-size:8pt;margin:.6em 0 .8em;}
th,td {padding:4px 5px;text-align:left;border-bottom:1px solid #dce3e6;vertical-align:top;overflow-wrap:anywhere;}
th:first-child,td:first-child {min-width:12mm;} th {background:#eaf1f4;color:#214855;border-top:1px solid #688999;} thead {display:table-header-group;}
tr {break-inside:avoid;} code {font-size:.92em;overflow-wrap:anywhere;} table.observation td:first-child {width:24%; font-weight:600;}
.plate {break-before:page;} figure {margin:4mm 0 7mm;break-inside:avoid;} figure img {max-width:100%;height:auto;max-height:74mm;display:block;margin:0 auto;}
figcaption {font:8.1pt/1.45 "DejaVu Sans",sans-serif;color:#354751;margin-top:3mm;} strong {color:#182f40;}
"""
def main():
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    for name in ['evaluation_report','research_observation_report']:
        body=md.render((OUT/(name+'.md')).read_text())
        body=body.replace('<table>\n<thead>\n<tr>\n<th>관찰 항목', '<table class="observation">\n<thead>\n<tr>\n<th>관찰 항목')
        if name.startswith('research'):
            imgs=sorted((OUT/'figures').glob('*.svg'))
            for i in range(0,len(imgs),2):
                body+='<section class="plate"><h2>Measured figures</h2>'
                for img in imgs[i:i+2]:
                    cap=img.with_suffix('.caption.txt').read_text()
                    body+=f'<figure><img src="{img.as_uri()}"><figcaption><b>Figure {img.stem.split("_")[0].lstrip("0")}.</b> {html.escape(cap)}</figcaption></figure>'
                body+='</section>'
        with TemporaryDirectory(dir='/tmp',prefix='baseline-report-') as tmp:
            src=Path(tmp)/'report.html'
            src.write_text('<!doctype html><html lang="ko"><head><meta charset="utf-8"><base href="'+OUT.as_uri()+'/"><style>'+STYLE+'</style></head><body>'+body+'</body></html>')
            dest=OUT/(name+'.pdf')
            subprocess.run(['/usr/bin/google-chrome-stable','--headless','--no-sandbox','--disable-gpu','--disable-background-networking',
                '--allow-file-access-from-files','--no-pdf-header-footer','--user-data-dir='+tmp+'/profile','--print-to-pdf='+str(dest),
                src.as_uri()],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            assert dest.stat().st_size>50000


if __name__=='__main__':
    main()
