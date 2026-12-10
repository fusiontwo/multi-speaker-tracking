"""Compare the paper's separately trained SPATEX variants with the author's released checkpoint inventory."""
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import requests


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/spatex'
revision=json.loads((base/'locks/sources.json').read_text())['spatex']['commit']
archived='9f9f2b5fe55ddbe15522a45d574526f368a05c48'


def git(*args):
    return subprocess.check_output(['git','-C',src,*args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def public(path):
    response=requests.get('https://api.github.com/repos/Wenanzhi/SPATEX/'+path,timeout=25)
    response.raise_for_status()
    return response.json()


manifest=json.loads(git('show',revision+':checkpoints/manifest.json'))
weight,=manifest
assert weight['sha256']==sha((src/weight['checkpoint']).read_bytes())
history={}
for commit in git('rev-list',revision).decode().splitlines():
    entries=git('ls-tree','-r','--name-only',commit).decode().splitlines()
    history[commit]=[f for f in entries if Path(f).suffix.lower() in ('.pt','.pth','.ckpt','.safetensors','.onnx')]
assert archived in history and set(f for files in history.values() for f in files)=={weight['checkpoint']}
tables={}
for name in ('table1','table3_pact'):
    raw=git('show',archived+':results/'+name+'.csv')
    tables[name]=dict(sha256=sha(raw),rows=list(csv.DictReader(io.StringIO(raw.decode()))))
fixed,=(r for r in tables['table3_pact']['rows'] if r['model']=='pact_fixed4')
assert fixed['checkpoint']=='97.pt' and int(fixed['n_scenes'])==500
paper_pdf=root/'docs/spatex.pdf'
paper=subprocess.check_output(['pdftotext','-raw',paper_pdf,'-'],stderr=subprocess.DEVNULL).decode()
line,=(line for line in paper.splitlines() if line.startswith('SPATEX (fixed-4) 4.57 '))
metrics=['reference_scale_invariant_signal_noise_ratio_i','delta_IPD_mean','delta_ITD_gccphat_mean']
values=line.split()[-3:]
assert all(round(float(fixed[k]),len(v.split('.')[1]))==float(v) for k,v in zip(metrics,values))
configs=[p.name for p in sorted((src/'configs').glob('*.json'))]
branches={r['name']:r['commit']['sha'] for r in public('branches')}
releases={r['tag_name']:[a['name'] for a in r['assets']] for r in public('releases')}
tags=[r['name'] for r in public('tags')]
report=dict(official_repo='https://github.com/Wenanzhi/SPATEX',released_revision=revision,
            branches=branches,tags=tags,release_assets=releases,pinned_history_weights=history,
            released_checkpoint=weight,configs=configs,archived_results_revision=archived,archived_tables=tables,
            fixed4_paper_table=3,fixed4_unreleased_checkpoint=fixed['checkpoint'],fixed4_targets=dict(zip(metrics,map(float,values))),
            paper_sha256=sha(paper_pdf.read_bytes()),scope='Archived tables identify targets and weights. They are publisher evidence only.')
(base/'evidence/inputs/spatex-checkpoint-coverage.json').write_text(json.dumps(report,indent=2)+'\n')
print(weight['name'],weight['sha256'],len(configs),'configs',fixed['checkpoint'],report['fixed4_targets'])
