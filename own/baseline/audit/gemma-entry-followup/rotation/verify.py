"""Independent input checks, followed by publication of the verified two-arm input manifest."""
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import DATA, HERE, OUT, ROOT, hash_obj, rot, run, write
import pllm_model as M  # shared Store only
import pllm_gemma3n as G
from transformers.models.gemma3n.feature_extraction_gemma3n import Gemma3nAudioFeatureExtractor


def field(text, unit):
    hits=re.findall(r'(\d+(?:\.\d+)?)'+unit,text)
    assert len(hits)==1
    return float(hits[0])


def check_question(a,b,s,t):
    assert a['target_source']==b['target_source'] and a['answer']==b['answer']
    tgt=a['target_source']
    for q,sc in [(a,s),(b,t)]:
        az=field(q['user'],' degrees')
        distance=field(q['user'],'m')
        sources=[(i,v) for i,v in enumerate(sc['sources']) if not v['dropped']]
        if tgt is None:
            assert q['answer']=='none' and all(abs((v['az']-az+180)%360-180)>=90 for _,v in sources)
        else:
            hits=[]
            for i,v in sources:
                dist=min(np.linspace(0.1,6,12),key=lambda d:abs(d-v['dist']))
                if (int(round(v['az']/10))*10)%360==az and round(dist,1)==distance:
                    hits.append(i)
            assert hits==[tgt] and q['answer']=='['+sc['sources'][tgt]['text']+']'
    a0,a1=[int(field(q['user'],' degrees')) for q in (a,b)]
    assert (a1-a0)%360==90 and re.sub(r'\d+ degrees','<az>',a['user'])==re.sub(r'\d+ degrees','<az>',b['user'])
    return [a0,a1]


def mono_overlap(store):
    # Different sample lengths disprove equality without rendering. Hash every remaining candidate.
    scenes=store.scenes
    pools={'full_T1':[s for s in scenes if scenes[s]['qa'][0]['task']=='T1'],
           'full_T3':[s for s in scenes if scenes[s]['qa'][0]['task']=='T3'],
           'indexed_rotations':list(json.loads((ROOT/'controls/index-test-rot90.json').read_text()))}
    t4=[s for s in scenes if scenes[s]['qa'][0]['task']=='T4']
    cache={}
    def h(s):
        if s not in cache:
            cache[s]=rot.digest(store.eval_mono(s).tobytes())
        return cache[s]
    out={}
    for name,pool in pools.items():
        lengths={scenes[s]['n_samples'] for s in t4}&{scenes[s]['n_samples'] for s in pool}
        candidates=[s for s in t4 if scenes[s]['n_samples'] in lengths]
        available={h(s) for s in pool if scenes[s]['n_samples'] in lengths}
        out[name]=dict(same_length_T4=len(candidates),same_mono_bytes_T4=sum(h(s) in available for s in candidates))
    return out


def main():
    selection=json.loads((HERE/'selection.json').read_text())
    for name,digest in selection['assets'].items():
        assert run.sha(ROOT/name)==digest
    enc=json.loads((HERE/'encoder.json').read_text())
    recorded=json.loads((HERE/'recorded.json').read_text())
    replay=json.loads((HERE/'replay.json').read_text())
    stores={split:M.Store(split) for split in ('test','rsl')}
    rows={'test':enc['rows'],'rsl':recorded['rows']}
    for r in rows['test']:
        assert replay[r['id']]['replayed_wave_sha256']==r['channels_sha256']
        r['mono_sha256']=rot.digest(stores['test'].eval_mono(r['id']).tobytes())
    for split in stores:
        assert [(r['id'],r['qa'],r['task']) for r in rows[split]]==[
            (r['id'],r['qa'],r['task']) for r in selection['selected'][split]]
    plan=dict(selection_sha256=run.sha(HERE/'selection.json'),state_digest=enc['state_digest'],
              test_index=enc['test_index'],rows=rows)
    summary={}
    probes=[]
    fe=Gemma3nAudioFeatureExtractor()
    tok=G.ByteTok()
    ids=dict(bos=G.BOS,sot=G.SOT,eot=G.EOT,bsa=G.BSA_ID,esa=G.ESA_ID)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        for name in ('data','controls'):
            (root/name).symlink_to(ROOT/name,target_is_directory=True)
        folder=root/rot.FOLDER
        folder.mkdir(parents=True)
        write(folder/'inputs.json',plan)
        for arm in ('reference','plus90'):
            name='test-'+arm+'.npy'
            (folder/name).symlink_to(OUT/name)
        for split,store in stores.items():
            ordinary,turned=[run.cases(root,split,arm) for arm in rot.PAIR]
            s0,l0=ordinary
            s1,l1=turned
            assert len(l0)==len(l1)==len(rows[split])
            readers=[rot.Inputs(root,split,arm,store) for arm in rot.PAIR]
            counts=Counter()
            for (sid,qi,q),(sid2,qi2,r),entry in zip(l0,l1,rows[split]):
                assert (sid,qi)==(sid2,qi2)==(entry['id'],entry['qa'])
                sc,rc=s0[sid],s1[sid]
                mic=np.array(sc['mics_rel'])
                assert np.array_equal(rc['mics_rel'],np.column_stack([-mic[:,1],mic[:,0],mic[:,2]]))
                assert sc['n_samples']==rc['n_samples'] and len(sc['sources'])==len(rc['sources'])
                for a,b in zip(sc['sources'],rc['sources']):
                    assert {k:v for k,v in a.items() if k not in ('az','pos')}=={k:v for k,v in b.items() if k not in ('az','pos')}
                    assert math.isclose((b['az']-a['az'])%360,90,abs_tol=1e-9)
                    if 'pos' in b:
                        dx,dy,_=np.array(b['pos'])-np.array(rc['array_center'])
                        assert abs((np.degrees(np.arctan2(dy,dx))-b['az']+180)%360-180)<1e-9
                audio=[]
                for scenes in (s0,s1):
                    view=copy.copy(store)
                    view.scenes=scenes
                    audio.append(view.eval_mono(sid))
                assert np.array_equal(*audio)
                prompt=[]
                features=[]
                for arm,reader,qa,mono in zip(rot.PAIR,readers,(q,r),audio):
                    p,_=G.encode_example(tok,ids,G.C.PROMPTS[qa['task']]['system'],qa['user'],None)
                    assert p.count(G.SPATIAL_PH)==188 and p.count(262273)==188
                    prompt.append(p)
                    f,m=G.features(fe,mono)
                    features.append((rot.digest(f.numpy().tobytes()),rot.digest(m.numpy().tobytes())))
                    spatial=reader.spatial(sid,qi,mono).numpy()
                    assert spatial.shape==(188,256) and np.isfinite(spatial).all()
                    k=entry['K']
                    block=reader.store.E[reader.store.index[sid]['offset']:reader.store.index[sid]['offset']+k+1]
                    np.testing.assert_array_equal(spatial[:k],block[:k])
                    assert np.all(spatial[k:]==block[-1])
                assert features[0]==features[1]
                if q['task']=='T4':
                    bearings=check_question(q,r,sc,rc)
                    assert prompt[0]!=prompt[1]
                    counts['speaker' if q['target_source'] is not None else 'none']+=1
                    counts['silent_T4']+=int(all(s['dropped'] for s in sc['sources']))
                    counts['wraparound_T4']+=int(bearings[1]<bearings[0])
                    probes.append(dict(split=split,id=sid,qa=qi,azimuth=bearings,distance=field(q['user'],'m'),
                                       target=q['target_source'],answer_sha256=rot.digest(q['answer'].encode()),
                                       mono_sha256=entry['mono_sha256'],feature_sha256=features[0][0],
                                       original_query=q['user'],rotated_query=r['user']))
                else:
                    assert q['task']=='T3' and prompt[0]==prompt[1]
                    assert re.findall(r'transcript_\d+=(\[.*?\]|none)',q['answer'])==re.findall(r'transcript_\d+=(\[.*?\]|none)',r['answer'])
                    for n,s in enumerate([s for s in rc['sources'] if not s['dropped']],1):
                        az=int(re.search(rf'azimuth_degrees_{n}=(\d+)',r['answer'])[1])
                        assert az==(int(round(s['az']/10))*10)%360
                counts[q['task']]+=1
                counts['distinct_tensor_pairs']+=int(entry['reference_sha256']!=entry['plus90_sha256'])
            summary[split]=counts
        # Publish only after every frozen ID, query and input slice passes.
        run.install(OUT/'inputs.json',(folder/'inputs.json').read_bytes())
    evidence=dict(protocol_sha256=selection['protocol_sha256'],selection_sha256=plan['selection_sha256'],
                  input_manifest_sha256=run.sha(OUT/'inputs.json'),eligible_and_selected=selection['coverage'],
                  paired_checks=summary,synthetic_mono_identity=mono_overlap(stores['test']),
                  synthetic_rotation_files={p.name:run.sha(p) for p in OUT.glob('*.npy')},
                  rsl_members_checked=recorded['verified_archive_members'],t4_probes=probes)
    write(HERE/'validation.json',evidence)
    print(json.dumps(summary,indent=1))


if __name__=='__main__':
    main()
