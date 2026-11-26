"""Obtain evaluation metadata by pinned Git blob and rebuild the authors' test cutsets."""
import argparse
import csv
import fcntl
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
    from lhotse import CutSet, fix_manifests, load_manifest
    from lhotse.recipes.librispeech import prepare_librispeech
    from lhotse.recipes.librispeechmix import prepare_librispeechmix
    libre=manifests/'librispeech'
    inputs={k:libre/f'librispeech_{k}_test-clean.jsonl.gz' for k in ('recordings','supervisions')}
    if all(path.is_file() for path in inputs.values()):
        part={key:load_manifest(path) for key,path in inputs.items()}
    else:
        part=prepare_librispeech(root/'data/libri-verified/LibriSpeech',output_dir=libre,dataset_parts=['test-clean'])['test-clean']
    source=libre/'librispeech_cutset_test-clean.jsonl.gz'
    if not source.exists():
        cuts=CutSet.from_manifests(*fix_manifests(part['recordings'],part['supervisions']))
        assert len(cuts)==2620
        pending=source.with_name('pending-'+source.name)
        cuts.to_file(pending)
        pending.replace(source)
    assert len(part['recordings'])==2620 and {cut.recording_id for cut in CutSet.from_file(source)}==set(part['recordings'].ids)
    sets=prepare_librispeechmix(libre,references/'librispeechmix/list',manifests/'librispeechmix',num_jobs=4)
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
        paths=[output/('librimix_cutset_'+name+suffix+'.jsonl.gz') for suffix in ('','_noisy')]
        with (md/(name+'.csv')).open() as stream:
            expected={row['mixture_ID'] for row in csv.DictReader(stream)}
        assert len(expected)==3000
        order=None
        for path in paths:
            if path.is_file():
                ids=[cut.id for cut in CutSet.from_file(path)]
                assert len(ids)==3000 and set(ids)==expected and (order is None or ids==order)
                order=ids
        if all(path.is_file() for path in paths):
            print(name,len(expected),'verified existing cutsets',flush=True)
            continue
        extended=noise_dir/f'extended-{count}'
        extended.mkdir(exist_ok=True)
        clean,noisy=_process_metadata_file(name+'.csv',md,count,manifests/'librispeech',{'test':noises},extended,4)
        assert len(clean)==len(noisy)==3000
        if order is None:
            order=[cut.id for cut in clean]
        for path,generated in zip(paths,(clean,noisy)):
            if path.is_file():
                continue
            by_id={cut.id:cut for cut in generated}
            assert set(by_id)==set(order)==expected
            pending=path.with_name('pending-'+path.name)
            CutSet.from_cuts(by_id[uid] for uid in order).to_file(pending)
            pending.replace(path)
        print(name,len(clean),len(noisy),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('family',nargs='?',default='librispeechmix',choices=['librispeechmix','librimix'])
    args=parser.parse_args()
    with (root/'staging/dicow-prepare-mixtures.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        download()
        if args.family=='librimix':prepare_librimix()
        else:prepare()
