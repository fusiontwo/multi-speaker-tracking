"""Obtain evaluation metadata by pinned Git blob and rebuild the authors' test cutsets."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
references = root/'data/dicow-mixture-metadata'
manifests = root/'data/manifests'


def download():
    for family in ('librispeechmix','librimix'):
        lock=json.loads((base/'locks'/(family+'-test.json')).read_text())
        for item in lock['files']:
            data=references/family/item['path']
            data.parent.mkdir(parents=True,exist_ok=True)
            if not data.exists():
                url=f"https://raw.githubusercontent.com/{lock['repo']}/{lock['commit']}/{item['path']}"
                part=data.with_suffix('.part')
                subprocess.run(['curl','-fsSL','--retry','4','-o',str(part),url],check=True)
                part.replace(data)
            content=data.read_bytes()
            digest=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
            assert (len(content),digest)==(item['size'],item['sha'])


def prepare():
    sys.path.insert(0,str(root/'src/lhotse-butf'))
    from lhotse import CutSet, fix_manifests
    from lhotse.recipes.librispeech import prepare_librispeech
    from lhotse.recipes.librispeechmix import prepare_librispeechmix
    libre=manifests/'librispeech'
    part=prepare_librispeech(root/'data/libri-verified/LibriSpeech',output_dir=libre,dataset_parts=['test-clean'])['test-clean']
    cuts=CutSet.from_manifests(*fix_manifests(part['recordings'],part['supervisions']))
    assert len(cuts)==2620
    cuts.to_file(libre/'librispeech_cutset_test-clean.jsonl.gz')
    sets=prepare_librispeechmix(libre,references/'librispeechmix/list',manifests/'librispeechmix',num_jobs=1)
    for name,row in sorted(sets.items()):
        count=sum(1 for _ in (references/'librispeechmix/list'/(name+'.jsonl')).open())
        assert len(row['cutset'])==count
        print(name,count,flush=True)

def prepare_librimix():
    sys.path.insert(0,str(root/'src/lhotse-butf'))
    from lhotse import CutSet, Recording, RecordingSet
    from lhotse.recipes.librimix import _process_metadata_file
    noise_dir=root/'data/wham-test'
    files=json.loads((noise_dir/'manifest.json').read_text())['files']
    assert len(files)==len({r['file'] for r in files})==3000
    recordings=[]
    for row in files:
        path=noise_dir/row['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
        recordings.append(Recording.from_file(path,recording_id=path.stem))
    noises=RecordingSet.from_recordings(recordings)
    output=manifests/'librimix'
    output.mkdir(exist_ok=True)
    for count in (2,3):
        md=references/'librimix/metadata'/f'Libri{count}Mix'
        name=f'libri{count}mix_test-clean'
        extended=noise_dir/f'extended-{count}'
        extended.mkdir(exist_ok=True)
        clean,noisy=_process_metadata_file(name+'.csv',md,count,manifests/'librispeech',{'test':noises},extended,3)
        assert len(clean)==len(noisy)==3000
        for cuts,suffix in [(clean,''),(noisy,'_noisy')]:
            cset=CutSet.from_cuts(cuts)
            assert len({c.id for c in cset})==3000
            cset.to_file(output/('librimix_cutset_'+name+suffix+'.jsonl.gz'))
        print(name,len(clean),len(noisy),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',nargs='?',default='librispeechmix',choices=['librispeechmix','librimix'])
    args=parser.parse_args()
    download()
    if args.family=='librimix':prepare_librimix()
    else:prepare()
