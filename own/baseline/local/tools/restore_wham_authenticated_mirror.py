"""Recover WHAM! files only after matching the canonical S3 WAV and the prior lossless-input hashes."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=root/'data/wham-test'
cache=root/'staging/wham-test-verified'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def publish(staged, dest, digest):
    assert sha(staged)==digest
    if not dest.is_file():
        try:
            os.link(staged,dest)
        except FileExistsError:
            pass
    assert sha(dest)==digest


def verify_wav(name,raw,official,canonical):
    origin=official[name]
    spec=canonical[name]
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=origin['original_sha256']:
        raise ValueError(f'{name}: the mirror WAV has SHA-256 {digest}, canonical is {origin["original_sha256"]}')
    assert digest==spec['original_sha256'] and len(raw)==origin['size']
    samples,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
    assert rate==16000 and samples.shape==(spec['frames'],2)
    canonical_file=cache/spec['file']
    with tempfile.TemporaryDirectory(dir=cache) as work:
        tmp=Path(work)/spec['file']
        if tmp.suffix=='.flac':
            bits=16 if np.array_equal(samples*32768,np.rint(samples*32768)) else 24
            sf.write(tmp,samples,rate,subtype=f'PCM_{bits}')
        else:
            tmp.write_bytes(raw)
        copy,copy_rate=sf.read(tmp,dtype='float32',always_2d=True)
        assert copy_rate==rate and np.array_equal(copy,samples)
        publish(tmp,canonical_file,spec['sha256'])
    with tempfile.TemporaryDirectory(dir=out) as work:
        tmp=Path(work)/spec['file']
        tmp.write_bytes(canonical_file.read_bytes())
        publish(tmp,out/spec['file'],spec['sha256'])
    return dict(wav=name,wav_sha256=digest,official_input_sha256=spec['sha256'])


def restore(shards, pilot, viewer_wav):
    lock=json.loads((base/'locks/wham-subset-input-mirror.json').read_bytes())
    release=json.loads(gzip.decompress((base/'locks/wham-test-zip.json.gz').read_bytes()))
    manifest=out/'manifest.json'
    assert sha(manifest)==json.loads((base/'evidence/inputs/dicow-libri2-both-waveforms.json').read_bytes())['raw_wham_manifest_sha256']
    official={Path(r['name']).name:r for r in release['entries']}
    canonical={Path(r['member']).name:r for r in json.loads(manifest.read_bytes())['files']}
    assert official.keys()==canonical.keys() and len(official)==3000
    cache.mkdir(exist_ok=True)
    if viewer_wav is not None:
        raw=viewer_wav.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        name,=[key for key,r in official.items() if r['original_sha256']==digest]
        row=verify_wav(name,raw,official,canonical)
        proof=dict(mirror=lock['id'],revision=lock['sha'],split='test',row=0,official_url=release['url'],
                   served_by='https://datasets-server.huggingface.co/rows',result=row)
        (base/'evidence/inputs/wham-mirror-exact-viewer.json').write_text(json.dumps(proof,indent=2)+'\n')
        print('Original test WAV and release-input SHA-256 matched:',name,flush=True)
        return
    restored=[]
    for member in lock['files'][:1 if pilot else None]:
        path=shards/member['rfilename']
        assert path.stat().st_size==member['size'] and sha(path)==member['lfs']['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1,columns=['audio','label']):
            entry=batch['audio'][0].as_py()
            assert batch['label'][0].as_py()==2
            name=Path(entry['path']).name
            raw=entry['bytes']
            restored.append(dict(shard=member['rfilename'],**verify_wav(name,raw,official,canonical)))
            if pilot:
                break
    assert len(restored)==len({r['wav'] for r in restored})==(1 if pilot else 600)
    dest=base/'evidence/inputs'/('wham-mirror-exact'+('-pilot' if pilot else '')+'.json')
    proof=dict(mirror=lock['id'],revision=lock['sha'],official_url=release['url'],original_split_wavs=3000,recovered=restored)
    with tempfile.NamedTemporaryFile('w',dir=dest.parent,delete=False) as f:
        json.dump(proof,f,indent=2)
        f.write('\n')
    Path(f.name).replace(dest)
    print(len(restored),'canonical WAV byte matches',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('shards',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--viewer-wav',type=Path,help='Verify the pinned first test-row WAV served by the dataset viewer.')
    args=p.parse_args()
    restore(args.shards,args.pilot,args.viewer_wav)
