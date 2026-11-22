"""Blind permutation scoring of the actual authors' public SMS-WSJ example outputs."""
import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import torch
from bs4 import BeautifulSoup
from scipy.optimize import linear_sum_assignment

from evaluation.io import digest
from evaluation.metrics import si_sdr

REV='11473a599130de39069f90e99d326e3cce560686'
WEB=f'https://raw.githubusercontent.com/ArrayDPS/ArrayDPSDemo/{REV}/'
CACHE=Path('data_external/arraydps_author_examples')
OUT=Path('results/metrics/arraydps_author_examples')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    r=requests.get(f'https://api.github.com/repos/ArrayDPS/ArrayDPSDemo/git/trees/{REV}',
                   params={'recursive':1},timeout=60)
    r.raise_for_status()
    tree=r.json()
    if tree['truncated']:
        raise ValueError('Incomplete archive tree')
    blobs={i['path']:i for i in tree['tree'] if i['type']=='blob'}
    def fetch(name):
        item=blobs[name]
        p=CACHE/name
        if not p.exists():
            response=requests.get(WEB+name,timeout=60)
            response.raise_for_status()
            contents=response.content
        else:
            contents=p.read_bytes()
        header=f'blob {len(contents)}\0'.encode()
        if hashlib.sha1(header+contents).hexdigest()!=item['sha'] or len(contents)!=item['size']:
            raise ValueError(f'Git blob verification failed: {name}')
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(contents)
        return p
    html=BeautifulSoup(fetch('index.html').read_bytes(),'html.parser')
    samples={}
    for tab in html.select('table'):
        rows={}
        for tr in tab.select('tr'):
            tag=tr.find('td')
            if tag is None:
                continue
            paths=[s['src'] for s in tr.select('source[src]')]
            if paths and paths[0].startswith(('demo_results/clean/smswsj/','demo_results/arraydps/3ch_smswsj/')):
                rows[tag.get_text(strip=True)]=paths[:2]
        if 'Clean' in rows:
            name=rows['Clean'][0].split('/')[-2]
            if name in samples or not any(k.startswith('ArrayDPS') for k in rows):
                raise ValueError('Unexpected SMS-WSJ demo structure')
            rows['Raw']=[f'demo_results/mixture/smswsj/{name}.wav']*2
            samples[name]=rows
    if len(samples)!=5:
        raise ValueError('Expected all five SMS-WSJ web examples')
    paths=sorted({p for cases in samples.values() for paths in cases.values() for p in paths})
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,paths))
    spec=importlib.util.spec_from_file_location('author_sdr','vendor/arraydps/sdr.py')
    author=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    results=[]
    def load(paths):
        signals=[]
        for name in paths:
            x,rate=sf.read(CACHE/name)
            if rate!=8000 or x.ndim!=1:
                raise ValueError('Unexpected published WAV header')
            signals.append(x)
        return np.stack(signals)
    for name,methods in samples.items():
        ref=load(methods['Clean'])
        for label,audio in methods.items():
            if label=='Clean':
                continue
            estimates=load(audio)
            if estimates.shape!=ref.shape:
                raise ValueError(f'Mismatch in sample-aligned author files: {name}/{label}')
            scores=np.array([[si_sdr(r,e) for e in estimates] for r in ref])
            ii,jj=linear_sum_assignment(-scores)
            score=float(scores[ii,jj].mean())
            upstream=float(author.batch_SDR_torch(torch.from_numpy(estimates[None]),torch.from_numpy(ref[None])).item())
            if abs(score-upstream)>1e-4:
                raise ValueError('Independent SI-SDR and upstream torch scorer disagree')
            results.append(dict(example=name,display_method=label,input_paths=audio, samples=ref.shape[-1],
                                assigned_output=jj.tolist(),si_sdr_per_target_db=scores[ii,jj].tolist(),
                                mean_si_sdr_db=score,upstream_batch_SDR_torch_db=upstream))
    ml=[x for x in results if x['display_method']=='ArrayDPS-ML']
    raw=[x for x in results if x['display_method']=='Raw']
    if len(ml)!=len(raw) or len(ml)!=len(samples):
        raise ValueError('Incomplete author-selected output set')
    import pandas as pd
    pd.DataFrame(results).to_csv('results/tables/arraydps_author_smswsj.csv',index=False)
    summary=dict(commit=REV,scoring_source_sha256=digest(__file__),upstream_scorer_sha256=digest('vendor/arraydps/sdr.py'),
        upstream_demo='https://arraydps.github.io/ArrayDPSDemo/',reference='Clean source image at reference microphone; dry virtual sources excluded',
        provenance={p:dict(git_blob=blobs[p]['sha'],sha256=digest(CACHE/p)) for p in ['index.html']+paths},
        examples=len(samples),processed_rows=len(results),unique_audio_files=len(paths),
        raw_mean_db=float(np.mean([x['mean_si_sdr_db'] for x in raw])),
        author_ML_mean_db=float(np.mean([x['mean_si_sdr_db'] for x in ml])),
        inference_run=False,scope='Five author-curated demo cases. Public mixture files contain one microphone. Author-selected ML outputs may also be listed as individual trials and are counted once in the ML mean. Corpus scores, local inference, filter-based SDR and sample selection cannot be recovered from the mono mixture.',
        rows=results)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['examples','processed_rows','unique_audio_files','raw_mean_db','author_ML_mean_db']},indent=2))

if __name__=='__main__':
    main()
