"""Restore and verify the five release-date NeMo imports for the AMI source-version control."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib
from zipfile import ZipFile

import requests

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
docs=root/'docs/nemo-weights-history'
upstream='https://github.com/NVIDIA-NeMo/Speech'
rev='058046ecdbf9b6e5a1589b5e429328988520413f'
source=root/'src'/('nemotron-publication-'+rev)
overlay=root/'env/nemotron-first-score-card-imports'
names={'nv-one-logger-core','nv-one-logger-training-telemetry','nv-one-logger-pytorch-lightning-integration','lightning','pytorch-lightning'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(install):
    score_history=json.loads((base/'evidence/inputs/nemo-weight-publication-history.json').read_bytes())
    card=next(r for r in score_history['revisions'] if r['revision']==score_history['first_scoring_card'])
    query='https://api.github.com/repos/NVIDIA-NeMo/Speech/commits'
    metadata=docs/'github-release-date-commit.json'
    if not metadata.is_file():
        response=requests.get(query,params={'until':card['date'],'per_page':1},timeout=30)
        response.raise_for_status()
        metadata.write_bytes(response.content)
    commit,=json.loads(metadata.read_bytes())
    assert commit['sha']==rev and commit['commit']['committer']['date']<=card['date']
    if install and not (source/'.git').exists():
        subprocess.run(['git','init',source],check=True)
        subprocess.run(['git','-C',source,'remote','add','origin',upstream],check=True)
        subprocess.run(['git','-C',source,'sparse-checkout','init','--cone'],check=True)
        subprocess.run(['git','-C',source,'sparse-checkout','set','nemo','examples/speaker_tasks/diarization/neural_diarizer'],check=True)
        subprocess.run(['git','-C',source,'fetch','--depth=1','--filter=blob:none','origin',rev],check=True)
        subprocess.run(['git','-C',source,'checkout','--detach',rev],check=True)
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip()==rev
    raw=subprocess.check_output(['git','-C',source,'show',rev+':uv.lock'])
    assert raw==(source/'uv.lock').read_bytes()
    blobs={}
    overlay.mkdir(exist_ok=True)
    cache=overlay/'dist'
    cache.mkdir(exist_ok=True)
    for pkg in tomllib.loads(raw.decode())['package']:
        if pkg['name'] not in names:
            continue
        w,=pkg['wheels']
        path=cache/w['url'].split('/')[-1]
        if install and not path.exists():
            response=requests.get(w['url'],timeout=30)
            response.raise_for_status()
            assert sha(response.content)==w['hash'].split(':')[1]
            path.write_bytes(response.content)
        assert path.stat().st_size==w['size'] and sha(path.read_bytes())==w['hash'].split(':')[1]
        blobs[pkg['name']]=dict(version=pkg['version'],url=w['url'],sha256=w['hash'].split(':')[1],file=path.name)
    assert blobs.keys()==names
    if install:
        subprocess.run([root/'tools/bin/uv','pip','install','--python',root/'env/nemotron/bin/python','--target',overlay,
                        '--no-deps',*[cache/q['file'] for q in blobs.values()]],check=True)
    for q in blobs.values():
        with ZipFile(cache/q['file']) as archive:
            count=0
            for member in archive.infolist():
                if member.is_dir() or not member.filename.endswith(('.py','.pyi','/METADATA','/WHEEL')):
                    continue
                assert (overlay/member.filename).read_bytes()==archive.read(member),member.filename
                count+=1
        q['verified_code_and_metadata_files']=count
    output=dict(github=upstream,as_of_card=card['revision'],card_date=card['date'],github_revision=rev,
                github_commit_date=commit['commit']['committer']['date'],commit_response_sha256=sha(metadata.read_bytes()),
                github_api=query+'?until='+card['date']+'&per_page=1',upstream_lock_sha256=sha(raw),
                packages=blobs,scope='Restored import-time dependencies for the September public snapshot. The original authors’ installed environment is unknown.')
    (base/'evidence/inputs/nemo-first-score-card-dependencies.json').write_text(json.dumps(output,indent=2)+'\n')
    print(rev,{name:q['verified_code_and_metadata_files'] for name,q in blobs.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--install',action='store_true')
    main(p.parse_args().install)
