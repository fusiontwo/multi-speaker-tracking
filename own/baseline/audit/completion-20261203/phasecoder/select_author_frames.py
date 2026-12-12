"""Join an externally supplied frame-selection manifest to both frozen posterior archives.

CSV columns: dataset (rsl or locata), split (dev/test for RSL, dev/eval for LOCATA),
recording (RSL archive member or LOCATA dev/taskN/recordingN), audio_sha256,
start_sample_16k, and speech (0/1). Extra columns such as speaker targets pass through.
Requires an externally supplied digest of the entire manifest. Emits an input to the
author's scoring command. The adapter itself assigns no verdict or metric weights.
"""
import argparse
import csv
import hashlib
import io
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
ARCHIVE=ROOT/'.artifacts/outputs/phasecoder-paperfaithful-20261202'

# Local A and B indices agreed byte for byte when bound on December 4.
RSL_INDEX_SHA256 = {
    'dev': 'bd7b7626e330aabf146c7c8202c3003aeb0d4b6a07629330f97f47455a3a77e3',
    'test': '6b5fb80d328d3af3a5cb131a98cee9cc4bbe20bcc190e8a8ea379f5e8369f7ff',
}

def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Digest mismatch for {path}')
    return data

@contextmanager
def checked_archive(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
            raise ValueError(f'Posterior archive digest mismatch for {path}')
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as archive:
            yield archive

def publish(output, arrays):
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,suffix='.npz') as tmp:
        np.savez_compressed(tmp,**arrays)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name,output)
        except FileExistsError:
            with np.load(output,allow_pickle=False) as saved:
                if set(saved.files)!=set(arrays):
                    raise ValueError(f'Existing selection has different fields: {output}')
                for key,expected in arrays.items():
                    actual=saved[key]
                    if actual.dtype!=expected.dtype or not np.array_equal(actual,expected):
                        raise ValueError(f'Existing selection conflicts on {key}: {output}')
    fd=os.open(output.parent,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def select(manifest,expected,normalization,output):
    manifest_bytes=checked_bytes(manifest,expected)
    rows=list(csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8-sig'),newline='')))
    if not rows or not {'dataset','split','recording','start_sample_16k','speech','audio_sha256'} <= rows[0].keys():
        raise ValueError('Expected official roster, speech masks, audio binding and aligned offsets')
    groups={}
    for i,r in enumerate(rows):
        key=r['dataset'],r['split'],r['recording']
        if r['speech'] not in ('0','1'):
            raise ValueError('Speech mask must be explicit for every listed frame')
        start=int(r['start_sample_16k'])
        if start<0 or start%4000:
            raise ValueError(f'{key} requires fresh inference with the supplied frame alignment')
        ix=start//4000
        block=groups.setdefault(key,{})
        if ix in block:
            raise ValueError(f'Duplicate frame {key}/{ix}')
        block[ix]=i
    frozen=json.loads((ROOT/'evidence/inputs/phasecoder-paperfaithful-20261202.json').read_bytes())['components']['6M_spatial_encoder']
    bound={}
    for side in ('A','B'):
        base=ARCHIVE/side
        records=json.loads(checked_bytes(base/'locata/recordings.json',frozen['runs'][side+'/locata']['sha256']))['recordings']
        locata={r['recording']:r for r in records}
        preds=np.empty((len(rows),38),dtype='f4')
        assigned=np.zeros(len(rows),bool)
        for ds,split in sorted({k[:2] for k in groups}):
            if ds=='rsl' and split in ('dev','test'):
                prefix=base/'rsl'/f'rsl-{split}'
                doc=json.loads(checked_bytes(prefix.with_suffix('.json'),RSL_INDEX_SHA256[split]))
                with checked_archive(prefix.with_suffix('.npz'),doc['npz_sha256']) as archive:
                    post=archive['post__'+normalization]
                    rec_index=archive['rec_index']
                members={r['member']:(i,r) for i,r in enumerate(doc['recordings'])}
                counts=np.asarray([r['frames'] for r in doc['recordings']])
                offsets=np.r_[0,np.cumsum(counts)]
                frames=frozen['ab_equality']['rsl_'+split][normalization]['frames']
                if len(members)!=len(counts) or offsets[-1]!=frames or post.shape!=(frames,38):
                    raise ValueError('RSL posterior dimensions differ from the receipt')
                if not np.array_equal(rec_index,np.repeat(np.arange(len(counts)),counts)):
                    raise ValueError('RSL posterior ordering differs from bound roster')
            elif ds!='locata' or split not in ('dev','eval'):
                raise ValueError(f'Unknown corpus/split {ds}/{split}')
            for (dataset,partition,rec),pos in groups.items():
                if (dataset,partition)!=(ds,split):
                    continue
                if ds=='rsl':
                    index,info=members[rec]
                    selected=post[offsets[index]:offsets[index+1]]
                    h=info['raw_sha256']
                else:
                    if rec.split('/')[0]!=split:
                        raise ValueError(f'Wrong partition for {rec}')
                    info=locata[rec]
                    path=base/'locata'/(info['tag']+'.npz')
                    with checked_archive(path,info['npz_sha256']) as z:
                        selected=z['post__'+normalization]
                    h=info['files_sha256']['audio_array_benchmark2.wav']
                if selected.shape!=(info['frames'],38):
                    raise ValueError(f'Posterior dimensions differ from the receipt for {rec}')
                if any(rows[i]['audio_sha256']!=h for i in pos.values()):
                    raise ValueError(f'Wrong waveform for {rec}, new inference required')
                indices=np.fromiter(pos,int)
                target=np.fromiter(pos.values(),int)
                if indices.max()>=len(selected):
                    raise ValueError(f'Uncovered frame in {rec}')
                preds[target]=selected[indices]
                assigned[target]=True
        if not assigned.all() or not np.isfinite(preds).all():
            raise ValueError('Incomplete or nonfinite posterior selection')
        bound[side]=preds
    publish(output,dict(**bound,manifest_sha256=np.asarray(expected),normalization=np.asarray(normalization),
                        manifest_csv=np.frombuffer(manifest_bytes,dtype='u1')))
    print(json.dumps(dict(recordings=len(groups),frames=len(rows),speech=sum(r['speech']=='1' for r in rows),
                          A_B_max_posterior_difference=float(np.max(np.abs(bound['A']-bound['B']))),output=str(output))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--normalization',required=True,choices=('raw','gain'))
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    select(args.manifest,args.sha256,args.normalization,args.out)
