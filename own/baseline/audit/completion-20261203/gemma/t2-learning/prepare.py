"""Bind the physical-pair roster, then render and run the published frozen spatial encoder."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
GEM=HERE.parent
ROOT=GEM.parents[2]
sys.path.insert(0,str(ROOT/'recipes/phasecoder_llm_20261202'))
import pllm_common as C

OUT=C.OUT/'gemma-runs'/'t2-physical-20261203'
def read(path):return json.loads(path.read_bytes())
def h(data):return hashlib.sha256(data).hexdigest()
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def store(path,obj):
    encoded=(json.dumps(obj,indent=1,allow_nan=False)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==encoded,path
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(encoded);stream.flush();os.fsync(stream.fileno())
    os.replace(stream.name,path)

def prepare_roster():
    used=read(GEM/'g3-roster.json')
    exclude={sid for st in used['stages'] for sid,_ in st['examples']}
    exclude.update(sid for val in used['heldout'].values() for sid,_ in val)
    result={};all_speakers=set();all_utts=set()
    for split in ['train','val']:
        r=sorted(map(json.loads,(C.OUT/'data'/f'specs-{split}.jsonl').read_bytes().splitlines()),key=lambda row:row['id'])
        rows=[];speakers=set()
        for scene in r:
            if not scene['id'].startswith(split+'-t2-') or scene['id'] in exclude:continue
            audible=[s for s in scene['sources'] if not s['dropped']]
            if len(audible)!=1 or audible[0]['spk'] in speakers:continue
            s=audible[0];assert s['spk'] not in all_speakers and s['utt'] not in all_utts
            speakers.add(s['spk'])
            rows.append(dict(scene=scene,utterance_sha256=sha(C.LIBRI/s['utt'])))
            if len(rows)==4:break
        assert len(rows)==4
        all_speakers.update(speakers);all_utts.update(s['utt'] for v in rows for s in v['scene']['sources'] if not s['dropped'])
        result[split]=rows
    return dict(splits=result,system=C.PROMPTS['T2']['system'],question=C.PROMPTS['T2']['user']['Single speaker azimuth front'][0],
                protocol=sha(HERE/'registration.md'),parent=read(GEM/'kv/g3-training.json')['sha256'])

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    r=prepare_roster()
    store(HERE/'roster.json',r)
    import pllm_render as render
    encoder=render.Encoder()
    assert encoder.backend=='cpu' and encoder.digest==read(GEM/'spatial-binding.json')['restored_encoder_state']
    reports={}
    for split,items in r['splits'].items():
        bucket=[]
        for item in items:
            scene=item['scene'];sid=scene['id']
            s,=[x for x in scene['sources'] if not x['dropped']]
            json_path=OUT/(sid+'.json');npz=OUT/(sid+'.npz')
            if json_path.exists():
                row=read(json_path)
                assert row['bundle']==sha(npz) and row['source']==item['utterance_sha256'] and row['registration']==r['protocol']
                bucket.append(row);continue
            _,wave=render.render(json.dumps(scene))
            W=np.concatenate([render.windows(wave),np.zeros((1,C.WIN,8),np.float32)])
            wave_hash=h(W.tobytes())
            mics=np.asarray(scene['mics_rel'])
            xyz=np.asarray(s['pos'])-scene['array_center']
            assert np.abs((np.degrees(np.arctan2(xyz[1],xyz[0]))-s['az']+180)%360-180)<1e-7
            assert bool(xyz[1]>0)==bool(C.is_front(s['az']))
            dist=np.linalg.norm(xyz[None]-mics,axis=1)
            rotation=np.array([-1.,-1.,1.])
            np.testing.assert_array_equal(dist,np.linalg.norm(xyz[None]*rotation-mics*rotation,axis=1))
            starts=np.arange(len(W)-1)*C.HOP
            eligible=np.flatnonzero((starts>=s['start'])&(starts+C.WIN<=s['start']+s['n'])&(starts+C.WIN<=len(wave)))
            assert len(eligible)
            mono=wave.mean(1,dtype=np.float32)
            if split=='train':
                mono=np.zeros(scene['n_samples'],np.float32)
                dry=render.read_dry(s['utt'],s['n'])
                n=min(len(dry),len(mono)-s['start']);mono[s['start']:s['start']+n]=dry[:n]
            arrays={'mono':mono}
            row=dict(id=sid,source=item['utterance_sha256'],mono=h(mono.tobytes()),wave_sha256=h(wave.tobytes()),
                     windows=wave_hash,source_vector=xyz.tolist(),eligible=eligible.tolist(),registration=r['protocol'],conditions={})
            for name,factor in [('native',np.ones(3)),('rotated',rotation)]:
                geometry=mics*factor
                mic=encoder.mic_emb(geometry)
                outputs=[encoder.run(W[k:k+render.BATCH],mic) for k in range(0,len(W),render.BATCH)]
                e=np.concatenate([o[0] for o in outputs]).astype(np.float16)
                cls=np.concatenate([o[1] for o in outputs])[:,0]
                assert h(W.tobytes())==wave_hash and e.shape==(len(W),256)
                padded=np.repeat(e[-1:],C.N_SPATIAL,axis=0);padded[:len(e)-1]=e[:-1]
                arrays[name]=padded
                yes=bool((xyz*factor)[1]>0)
                # 0 and 180 degrees are boundary classes and supply no positive
                # sign evidence. Count either boundary as a miss for both labels.
                pred=(10*cls[eligible].astype('i4')-180)%360
                hits=(cls[eligible]!=37)&(pred!=0)&(pred!=180)&(((pred>0)&(pred<180))==yes)
                row['conditions'][name]=dict(answer='yes' if yes else 'no',geometry_sha256=h(geometry.tobytes()),
                    spatial_sha256=h(padded.tobytes()),hits=int(hits.sum()),n=len(eligible),classes=cls[eligible].tolist())
            assert row['conditions']['native']['answer']!=row['conditions']['rotated']['answer']
            tmp=npz.with_suffix('.pending')
            with tmp.open('wb') as f:
                np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
            os.replace(tmp,npz)
            row['bundle']=sha(npz);store(json_path,row);bucket.append(row)
        reports[split]=bucket
    passes={split:sum(all(2*v['hits']>v['n'] for v in row['conditions'].values()) for row in rows) for split,rows in reports.items()}
    store(HERE/'upstream.json',dict(roster_sha256=sha(HERE/'roster.json'),code_sha256=sha(Path(__file__)),state=encoder.digest,
                                  pairs=reports,majorities=passes,admitted=min(passes.values())>=3))

if __name__=='__main__':
    main()
