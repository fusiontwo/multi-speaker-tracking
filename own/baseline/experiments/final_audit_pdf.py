"""Typeset the implementation report and its appendices using the repository's report style."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from markdown_it import MarkdownIt

from experiments.reanalysis.report_pdf import STYLE


def main():
    folder=Path('docs/final_audit').resolve()
    md=MarkdownIt('commonmark',{'html':False}).enable('table')
    sections=['report','parity','bug_fixes','replay']
    body=''.join('<article>'+md.render((folder/(s+'.md')).read_text())+'</article>' for s in sections)
    style=STYLE+'article + article {break-before:page} pre {white-space:pre-wrap;overflow-wrap:anywhere;font-size:8pt} th,td {min-width:0}'
    with TemporaryDirectory(prefix='six-baseline-audit-') as tmp:
        html=Path(tmp)/'audit.html'
        html.write_text('<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>6종 Baseline 독립 구현 감사</title>'
                        +'<base href="'+folder.as_uri()+'/"><style>'+style+'</style></head><body>'+body+'</body></html>')
        subprocess.run(['/usr/bin/google-chrome-stable','--headless','--no-sandbox','--disable-gpu',
                        '--disable-background-networking','--no-pdf-header-footer','--user-data-dir='+tmp+'/profile',
                        '--print-to-pdf='+str(folder/'report.pdf'),html.as_uri()],check=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


if __name__=='__main__':
    main()
