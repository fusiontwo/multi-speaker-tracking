"""Typeset the Korean report; preserve all numeric tables and English captions in the repository."""
import os
import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from markdown_it import MarkdownIt
folder=Path(__file__).resolve().parents[1]
target=Path(os.environ.get('DISCOVERY_SPRINT_OUT',folder))
def main():
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    body=md.render((folder/'research_feasibility_report.md').read_text())
    diagram=base64.b64encode((target/'figures/06_protected_primary.svg').read_bytes()).decode()
    plate='<figure><img src="data:image/svg+xml;base64,'+diagram+'"><figcaption>기본 ID를 보호하는 운용점에서 기한 내 추가 복구 인원과 이미 정확했던 단독 화자 구간의 추가 ID를 함께 측정했다.</figcaption></figure>'
    body=body.replace('<h2>',plate+'<h2>',1)
    css='''
    @page{size:A4;margin:15mm 17mm 16mm}
    body{font:9.5pt/1.64 "Noto Sans CJK KR",sans-serif;color:#1d3038;margin:0}
    h1{font-size:21pt;line-height:1.29;color:#173e4a;margin:0 0 6mm}
    h2{font-size:13pt;line-height:1.45;color:#185b62;border-bottom:1px solid #b6c7ca;padding-bottom:2mm;margin:.95em 0 .35em;break-after:avoid}
    figure{margin:4mm 0 0;break-inside:avoid}figure img{width:92%;max-height:51mm;display:block;margin:auto}figcaption{font-size:8pt;text-align:center;color:#405661;margin-top:2mm}
    h2:first-of-type{break-before:page} li{padding-left:1mm;margin:0 0 3mm}
    strong{color:#172b31} table{border-collapse:collapse;width:100%;font-size:8.3pt}
    th,td{padding:1.2mm;border-bottom:1px solid #d3ddd9}th{background:#edf3f2}
    a{color:#205e76;text-decoration:none}p{margin:2mm 0 3mm;orphans:3;widows:3}
    '''
    with TemporaryDirectory() as t:
        tmp=Path(t);doc=tmp/'report.html'
        doc.write_text('<meta charset="utf-8"><base href="https://github.com/fusiontwo/multi-speaker-tracking/blob/main/own/baseline/results/research_direction/active_discovery_sprint/"><title>Missing speaker discovery and identity commitment</title><style>'+css+'</style>'+body)
        out=target/'research_feasibility_report.pdf'
        subprocess.run(['google-chrome','--headless','--disable-gpu','--no-sandbox','--no-pdf-header-footer',
                        '--user-data-dir='+str(tmp/'chrome'),'--print-to-pdf='+str(out),doc.as_uri()],check=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        assert out.stat().st_size>10000
if __name__=='__main__':main()
