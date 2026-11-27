"""Compare the archived M2M-TSE test-room example with the SPATEX author protocols."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

import requests

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE/'.artifacts').resolve()
REPO = 'kaistss/M2M-TSE'
REV = 'c0d266fff0e5d0f651c6cb3be8a3e200d90cea36'


def main():
    commit_url=f'https://api.github.com/repos/{REPO}/git/commits/{REV}'
    commit_response=requests.get(commit_url,timeout=25)
    commit_response.raise_for_status()
    commit=commit_response.json()
    assert commit['sha']==REV
    tree_url=commit['tree']['url']+'?recursive=1'
    tree_response=requests.get(tree_url,timeout=25)
    tree_response.raise_for_status()
    tree=tree_response.json()
    assert not tree['truncated'] and tree['sha']==commit['tree']['sha']
    blobs={r['path']:r for r in tree['tree'] if r['type']=='blob'}
    assets={}
    texts={}
    for name in ('README.md','assets/RIR_test_00000000_reverb.txt'):
        url=f'https://raw.githubusercontent.com/{REPO}/{REV}/{name}'
        response=requests.get(url,timeout=25)
        response.raise_for_status()
        raw=response.content
        git_hash=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        assert len(raw)==blobs[name]['size'] and git_hash==blobs[name]['sha']
        texts[name]=raw.decode()
        assets[name]=dict(url=url,git_blob=git_hash,sha256=hashlib.sha256(raw).hexdigest())
    room=texts['assets/RIR_test_00000000_reverb.txt']
    rt60=float(re.search(r'^RT60: ([0-9.]+)s$',room,re.M)[1])
    source_count=len(re.findall(r'^\d+: \(',room,re.M))
    assert 'dataset/FSD2018_TAU2019' in texts['README.md']
    src=ROOT/'src/spatex'
    rev=json.loads((BASE/'locks/sources.json').read_bytes())['spatex']['commit']
    protocols={}
    for subset in ('1_4ch_fixed','3_var_match','4_var_unmatch'):
        path=f'data_protocol/{subset}/meta.json'
        raw=subprocess.check_output(['git','-C',src,'show',rev+':'+path])
        assert raw==(src/path).read_bytes()
        cfg=json.loads(raw)['config']
        low,high=cfg['rt60_range']
        protocols[subset]=dict(url=f'https://github.com/Wenanzhi/SPATEX/blob/{rev}/{path}',
                               sha256=hashlib.sha256(raw).hexdigest(),rt60_seconds=[low,high],sources=1+cfg['n_interferers'],
                               source_splits=cfg['subsets'],rir_compatible=low<=rt60<=high and source_count==1+cfg['n_interferers'])
    assert all(not r['rir_compatible'] for r in protocols.values())
    result=dict(upstream_commit=REV,commit_url=commit_url,tree_url=tree_url,tree_id=tree['sha'],inspected_blobs=len(blobs),files=assets,
                upstream_room_rt60_seconds=rt60,upstream_source_locations=source_count,spatex_public_protocols=protocols,
                scope='The publicly supplied test RIR example in the predecessor uses a different source corpus and room protocol. No inference about unpublished SPATEX scenes.')
    (BASE/'evidence/inputs/spatex-predecessor-rir.json').write_text(json.dumps(result,indent=2)+'\n')
    print(rt60,source_count,protocols.keys())


if __name__=='__main__':
    main()
