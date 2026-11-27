"""Trace the first author's EEND fork and test its Kaldi reader against released LS-EEND."""
import ast
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
INPUTS = BASE/'evidence/inputs'
API = 'https://api.github.com/repos/DiLiangWU/EEND_PyTorch'
TIP = '8b9651b5932604243f8e265f659c47bb932c8f4a'
CACHE = ROOT/'docs/lseend-author-pytorch-fork'


def remote(url):
    destination = CACHE/(hashlib.sha256(url.encode()).hexdigest()+'.json')
    if not destination.is_file():
        with urlopen(Request(url,headers={'User-Agent':'LS-EEND-reproduction'}),timeout=30) as response:
            data=response.read()
        json.loads(data)
        destination.write_bytes(data)
    return json.loads(destination.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def reader(path, label):
    spec = importlib.util.spec_from_file_location(label,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_wav


def main():
    CACHE.mkdir(exist_ok=True)
    repo=remote(API)
    branches=remote(API+'/branches?per_page=100')
    assert repo['parent']['full_name']=='Xflick/EEND_PyTorch' and any(b['commit']['sha']==TIP for b in branches)
    commits=remote(API+'/commits?sha='+TIP+'&per_page=100')
    assert len(commits)<100
    blobs={}
    history=[]
    for c in commits:
        tree=remote(API+'/git/trees/'+c['commit']['tree']['sha']+'?recursive=1')
        assert not tree['truncated']
        paths={}
        for entry in tree['tree']:
            if entry['type']!='blob':
                continue
            name=entry['path']
            paths[name]=entry['sha']
            if name.endswith(('.sh','.py','.md','.yaml','.scp','.txt','.rttm')):
                blobs.setdefault(entry['sha'],set()).add(name)
        history.append(dict(revision=c['sha'],author=c['commit']['author']['name'],files=paths))
    checks=[]
    for blob,names in sorted(blobs.items()):
        raw=base64.b64decode(remote(API+'/git/blobs/'+blob)['content'])
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==blob
        text=raw.decode()
        relevant=[dict(line=i,text=line.strip()) for i,line in enumerate(text.splitlines(),1)
                  if re.search(r'\bAMI\b|\b(?:sox|ffmpeg|resampl\w*|downsampl\w*)\b',line,re.I)]
        checks.append(dict(blob=blob,paths=sorted(names),relevant=relevant))
        if blob==history[0]['files']['eend/kaldi_data.py']:
            (CACHE/'kaldi_data.py').write_bytes(raw)
    released=ROOT/'src/lseend/LS-EEND/datasets/kaldi_data.py'
    fork=CACHE/'kaldi_data.py'
    def function(path):
        fun,=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='load_wav']
        return ast.dump(fun,include_attributes=False)
    names=['released','fork']
    loaders=[reader(released,names[0]),reader(fork,names[1])]
    dev=ROOT/'data/ami-dev'
    row,=[r for r in json.loads((dev/'manifest.json').read_bytes()) if r['session']=='IS1008a']
    wave=dev/row['file']
    earlier=json.loads((INPUTS/'lseend-kaldi-reader.json').read_bytes())
    assert digest(wave)==row['sha256']==earlier['raw_16k_sha256']
    values=[load(str(wave),start=0,end=16000) for load in loaders]
    assert values[0][1]==values[1][1]==16000 and values[0][0].shape==values[1][0].shape==(16000,)
    np.testing.assert_array_equal(values[0][0],values[1][0])
    report=dict(repository=repo['html_url'],parent=repo['parent']['html_url'],public_branches=branches,tip=TIP,
                commits=history,searched_text_blobs=checks,release_reader_sha256=digest(released),fork_reader_sha256=digest(fork),
                identical_load_wav_ast=function(released)==function(fork),development_recording=row['session'],
                raw_sha256=digest(wave),raw_sample_rates=[v[1] for v in values],prefix_frames=16000,
                reader_output_sha256=[hashlib.sha256(v[0].tobytes()).hexdigest() for v in values],
                scope='The author account owns this upstream fork. Reading original AMI WAVs by filename preserves 16 kHz in both readers. The fork alone does not identify the 8 kHz conversion used for LS-EEND.')
    target=INPUTS/'lseend-author-fork-recipe.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(len(history),len(blobs),report['identical_load_wav_ast'],[(r['paths'],r['relevant']) for r in checks if r['relevant']],flush=True)


if __name__=='__main__':
    main()
