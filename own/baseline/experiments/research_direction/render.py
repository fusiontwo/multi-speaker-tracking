"""Printable report copies with embedded vector figures and typeset equations. Use the host Python."""
import html
import re
import subprocess
import tempfile
from pathlib import Path
from markdown_it import MarkdownIt
from experiments.reanalysis.report_pdf import STYLE
from .common import OUT

NAMES=['research_observation_report','novelty_comparison_report','feasibility_experiment_report','final_research_direction_proposal']
FIGS={'research_observation_report':['01_discovery','02_identity','04_residual'],'feasibility_experiment_report':['03_budget','04_residual']}
MATH_SCRIPT="""import sys
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
math_to_image('$'+sys.argv[1]+'$',sys.argv[2],prop=FontProperties(size=float(sys.argv[3])),format='svg',dpi=100)
"""


def main():
    root=OUT.resolve()
    md=MarkdownIt('commonmark',{'html':True}).enable('table')
    for name in NAMES:
        with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:
            temp=Path(folder);idx=0
            def formula(match):
                nonlocal idx
                display=match.group(1) is not None
                equation=' '.join((match.group(1) or match.group(2)).split())
                path=temp/f'equation-{idx}.svg';idx+=1
                subprocess.run(['.venv/bin/python','-c',MATH_SCRIPT,equation,str(path),'11' if display else '9'],check=True)
                tag='<img class="math" src="'+path.as_uri()+'" alt="'+html.escape(equation,quote=True)+'">'
                return '<p>'+tag+'</p>' if display else tag
            raw=(root/(name+'.md')).read_text()
            raw=re.sub(r'\$\$(.*?)\$\$|\$([^$\n]+?)\$',formula,raw,flags=re.S)
            body=md.render(raw)
            for f in FIGS.get(name,[]):
                fig=root/'figures'/f
                body+='<figure><img src="'+fig.with_suffix('.svg').as_uri()+'"><figcaption>'+html.escape(fig.with_suffix('.txt').read_text())+'</figcaption></figure>'
            style=STYLE+' pre{white-space:pre-wrap;font-family:"Noto Sans Mono CJK KR",monospace} .math{max-width:100%;vertical-align:middle} figcaption{font-size:8pt;color:#37474f} td{word-break:normal}'
            doc=temp/'report.html'
            doc.write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><base href="'+root.as_uri()+'/"><style>'+style+'</style><body>'+body+'</body></html>')
            subprocess.run(['/usr/bin/google-chrome-stable','--headless','--no-sandbox','--disable-gpu','--disable-background-networking',
                            '--allow-file-access-from-files','--no-pdf-header-footer','--user-data-dir='+str(temp/'profile'),
                            '--print-to-pdf='+str(root/(name+'.pdf')),doc.as_uri()],
                           check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


if __name__=='__main__':
    main()
