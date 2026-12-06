"""Bind fixed-question physical scene pairs and independently render their soft tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'recipes/phasecoder_llm_20261202'))
import pllm_common as C
import numpy as np

SOURCE=C.OUT/'data'
OUT=C.OUT/'gemma-runs/fixed-question'
TASKS=('T1','T2','T3','T4')
REGIONS={'left':C.is_left,'right':C.is_right,'front':C.is_front,'back':C.is_back}


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def targets(sc,q):
    present=[s for s in sc['sources'] if not s['dropped']]
    task=q['task']
    def answer(src):
        if task=='T1':return C.answer_t1(src)
        if task=='T3':return C.answer_t3(src)
        cat=q['category']
        if task=='T2' and cat.startswith('Single speaker azimuth ') and len(src)==1:
            return 'yes' if REGIONS[cat.split()[-1]](src[0]['az']) else 'no'
        if task=='T4' and len(src)==2:
            if cat in ('Azimuth comparison left','Azimuth comparison right'):
                key=lambda s:C.leftness(s['az'])
                if abs(key(src[0])-key(src[1]))<1e-8:return None
                return C.answer_t4((max if cat.endswith('left') else min)(src,key=key))
            if cat.startswith('Area '):
                inside=[s for s in src if REGIONS[cat.split()[-1]](s['az'])]
                if len(inside)==1:return C.answer_t4(inside[0])
        return None
    if not present:return
    native=answer(present)
    if native is None:return
    assert native==q['answer'],(sc['id'],q['category'],q['answer'],native)
    rotated=answer([dict(s,az=(s['az']+180)%360) for s in present])
    if rotated is not None and native!=rotated:return [native,rotated]


def seal(path,value):
    if path.exists():
        if json.loads(path.read_bytes())!=value:raise ValueError(f'Existing receipt differs: {path}')
        return
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n')
    temp.replace(path)


def reserves(sc):
    return (set(s['spk'] for s in sc['sources']),set(s['utt'] for s in sc['sources']),
        {sc['id']},{hashlib.sha256(np.array(sc['mics_rel'],dtype='<f8').tobytes()).hexdigest()})


def roster():
    data={split:[json.loads(v) for v in (SOURCE/f'specs-{split}.jsonl').read_bytes().splitlines()]
          for split in ('train','val','test')}
    prior=json.loads((HERE/'g3-roster.json').read_bytes())
    used_ids={s for stage in prior['stages'] for s,_ in stage['examples']}
    used_ids.update(s for rows in prior['heldout'].values() for s,_ in rows)
    for fname in [HERE/'t2-learning/roster.json',HERE/'t2-learning/diversity/roster.json']:
        for group in json.loads(fname.read_bytes())['splits'].values(): used_ids.update(v['scene']['id'] for v in group)
    prior_sets=[set() for _ in range(4)]
    for rows in data.values():
        for sc in rows:
            if sc['id'] in used_ids:
                for a,b in zip(prior_sets,reserves(sc)):a.update(b)
    groups={}
    blocked=prior_sets
    prior_prompts=set()
    for split,n in [('val',4),('test',4),('train',16)]:
        selected={task:[] for task in TASKS};new=[set() for _ in range(4)];phrases=set()
        for sc in sorted(data[split],key=lambda s:s['id']):
            fields=reserves(sc)
            if any(a&b for a,b in zip(fields,blocked)):continue
            for qi,q in enumerate(sc['qa']):
                task=q['task']
                if len(selected[task])==n or q['user'] in prior_prompts:continue
                pair=targets(sc,q)
                if pair:
                    selected[task].append(dict(id=sc['id'],qi=qi,question=q['user'],answers=pair,
                        geometry=next(iter(fields[3])),speakers=sorted(fields[0]),utterances=sorted(fields[1])))
                    for a,b in zip(new,fields):a.update(b)
                    phrases.add(q['user'])
                    break
        groups[split]=selected
        for a,b in zip(blocked,new):a.update(b)
        prior_prompts.update(phrases)
    return dict(groups=groups,files={split:digest(SOURCE/f'specs-{split}.jsonl') for split in data},
        design=digest(HERE/'counterfactual-registration.md'),counts={k:{t:len(r) for t,r in v.items()} for k,v in groups.items()})


def prepare(plan):
    import os
    import pllm_render as render
    render.BATCH=16
    OUT.mkdir(parents=True,exist_ok=True)
    encoder=render.Encoder()
    assert encoder.backend=='cpu' and encoder.digest==json.loads((HERE/'spatial-binding.json').read_bytes())['restored_encoder_state']
    bind=dict(roster=digest(HERE/'counterfactual-roster.json'),encoder=encoder.digest,code=digest(Path(__file__)),
              backend=encoder.backend,batch=render.BATCH,mono='channel mean for all splits')
    bundle=[]
    for split,groups in plan['groups'].items():
        scenes={s['id']:s for s in (json.loads(line) for line in (SOURCE/f'specs-{split}.jsonl').read_bytes().splitlines())}
        for task,rows in groups.items():
            for row in rows:
                sid=row['id']
                receipt=OUT/(sid+'.json')
                npz=receipt.with_suffix('.npz')
                if receipt.is_file():
                    rec=json.loads(receipt.read_bytes())
                    assert rec['binding']==bind and rec['bundle']==digest(npz)
                else:
                    sc=scenes[sid]; sources=sc['sources']
                    assert targets(sc,sc['qa'][row['qi']])==row['answers']
                    hashes={s['utt']:digest(C.LIBRI/s['utt']) for s in sources}
                    mics=np.array(sc['mics_rel'])
                    axes=np.array([-1.,-1.,1.])
                    for source in sources:
                        point=np.array(source['pos'])-sc['array_center']
                        assert C.circ_diff(np.degrees(np.arctan2(point[1],point[0])),source['az'])<1e-6
                        np.testing.assert_array_equal(np.linalg.norm(point-mics,axis=1),np.linalg.norm(point*axes-mics*axes,axis=1))
                    _,wave=render.render(json.dumps(sc))
                    windows=np.concatenate([render.windows(wave),np.zeros((1,C.WIN,8),np.float32)])
                    assert len(windows)-1<=C.N_SPATIAL
                    arrays={'mono':wave.mean(1,dtype=np.float32)}
                    for name,geometry in [('native',mics),('rotated',mics*axes)]:
                        mic=encoder.mic_emb(geometry)
                        out=[encoder.run(windows[i:i+render.BATCH],mic) for i in range(0,len(windows),render.BATCH)]
                        emb=np.concatenate([o[0] for o in out]).astype(np.float16)
                        assert emb.shape==(len(windows),256) and np.isfinite(emb).all()
                        padded=np.repeat(emb[-1:],C.N_SPATIAL,axis=0)
                        padded[:len(emb)-1]=emb[:-1]
                        arrays[name]=padded
                    assert not np.array_equal(arrays['native'],arrays['rotated'])
                    tmp=npz.with_suffix('.partial')
                    with tmp.open('wb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
                    os.replace(tmp,npz)
                    rec=dict(binding=bind,bundle=digest(npz),source=hashes,id=sid,task=task,split=split,
                        wave=hashlib.sha256(wave.tobytes()).hexdigest(),arrays={k:hashlib.sha256(a.tobytes()).hexdigest() for k,a in arrays.items()})
                    seal(receipt,rec)
                bundle.append([sid,digest(receipt)])
    assert len(bundle)==96 and len({r[0] for r in bundle})==96
    seal(HERE/'counterfactual-inputs.json',dict(binding=bind,bundles=bundle))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    plan=roster()
    print(plan['counts'],flush=True)
    assert all(len(rows)==(16 if split=='train' else 4) for split,g in plan['groups'].items() for rows in g.values())
    seal(HERE/'counterfactual-roster.json',plan)
    if args.prepare:prepare(plan)
