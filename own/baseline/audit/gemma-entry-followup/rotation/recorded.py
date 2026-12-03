"""Verify RSL shared scenes from archive PCM through registered channel order and tensor slices."""
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import C, DATA, HERE, ROOT, rosters, rot, run, write


def audio(sc, multi):
    x=np.zeros((sc['n_samples'],4),'f4')
    for s in sc['sources']:
        if not s['dropped']:
            seg=multi[s['member']][:s['n']]
            x[s['start']:s['start']+len(seg)]=seg
    return x


def main():
    plan=json.loads((HERE/'selection.json').read_text())
    scenes=rosters('rsl')
    source=run.read_scenes(DATA/'specs-rslsub-rot90.jsonl')
    candidates=run.read_scenes(DATA/'specs-rsl-candidates.jsonl')
    ids={r['id'] for r in plan['selected']['rsl']}
    need={s['member'] for sid in ids for s in scenes[sid]['sources']}
    multi={}
    with tarfile.open(C.ART/'data/rsl2019-archive-20261202/RSL2019.tar.gz','r|gz') as archive:
        for member in archive:
            if member.name in need:
                x,hz=sf.read(io.BytesIO(archive.extractfile(member).read()),dtype='int16')
                assert hz==48000 and x.shape[1]==4
                multi[member.name]=resample_poly(x.astype('f4')/32768,1,3,axis=0).astype('f4')
                if multi.keys()==need:
                    break
    assert multi.keys()==need
    geometry=json.loads((C.ART/'outputs/phasecoder-paperfaithful-20261202/A/rsl/array-geometry.json').read_text())['meters']
    stores={}
    for arm,arr,idx in [('reference',DATA/'emb-rsl.npy',DATA/'index-rsl.json'),
                        ('plus90',ROOT/'controls/emb-rsl-rot90.npy',ROOT/'controls/index-rsl-rot90.json')]:
        stores[arm]=np.load(arr,mmap_mode='r'),json.loads(idx.read_text())
    z=np.load(DATA/'rsl-mono.npz')
    by_member=dict(zip(z['keys'].tolist(),np.split(z['data'],np.cumsum(z['lens'])[:-1])))
    rows=[]
    for entry in plan['selected']['rsl']:
        sid=entry['id']
        original,turned=scenes[sid],source[sid]
        assert original['mics_rel']==turned['mics_rel']==geometry
        assert len(original['sources'])==len(turned['sources'])
        for a,b in zip(original['sources'],turned['sources']):
            assert b==dict(a,az=(a['az']+90)%360)
        x=audio(original,multi)
        assert np.array_equal(x,audio(turned,multi)) and np.array_equal(x,audio(candidates[sid],multi))
        m=np.zeros(original['n_samples'],'f8')
        for s in original['sources']:
            if s['dropped']:
                continue
            pcm=by_member[s['member']][:s['n']]
            assert np.array_equal(pcm,np.clip(np.round(multi[s['member']][:s['n']].mean(axis=1)*32768),-32768,32767).astype('i2'))
            m[s['start']:s['start']+len(pcm)]+=pcm.astype('f8')/32768
        row=dict(entry,K=(len(x)+C.HOP-1)//C.HOP,channels_sha256=rot.digest(x.tobytes()),
                 mono_sha256=rot.digest((m*10**0.5).astype('f4').tobytes()))
        for arm,(E,idx) in stores.items():
            o,k=idx[sid]['offset'],idx[sid]['K']
            block=E[o:o+k+1]
            assert row['K']==k and block.shape==(k+1,256) and np.isfinite(block).all()
            row[arm+'_sha256']=rot.digest(block.tobytes())
        rows.append(row)
    write(HERE/'recorded.json',dict(verified_archive_members=len(need),shared_scenes=len(ids),rows=rows))


if __name__=='__main__':
    main()
