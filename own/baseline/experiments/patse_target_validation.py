"""Dev-selected continuation of the trained PATSE and fixed-identity room validation."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import numpy as np
import soundfile as sf
import torch
from pystoi import stoi

from baselines.patse import simulated_dialogues as sim
from baselines.patse.train_dialogues import windows
from baselines.patse.training import atomic_save, configure, objective, restore_rng, train_batch
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.session_inference import extract_session
from baselines.patse.model import phases_from_geometry
from experiments.patse_recovered_training import SceneAudio
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.metrics import si_sdr
from scripts.serial_experiments import save

OUT=Path('results/metrics/four_model_validation/patse')
OLD=Path('results/metrics/patse_full_dialogue_recovery')
WEIGHT=Path('results/metrics/baseline_qualification/patse/room_71.pt')
SCRATCH=Path('/dev/shm/four_model_patse')
PLAN=OUT/'plan.json'
SEED=20261123


def read(p):return json.loads(p.read_text())


def fixed(p,obj):
    if p.exists():
        if read(p)!=obj:raise ValueError(f'Frozen artifact differs: {p}')
    else:save(p,obj)


def key(s):return sha256((str(SEED)+'|'+s).encode()).hexdigest()


def cache():
    paths={}
    for root in [Path('/dev/shm/multispeaker_spatialnet_first_epoch'),*Path('data_external/spatialnet_original/audio_cache').iterdir()]:
        paths.update({p.stem:p for p in root.glob('*.flac')})
    return paths


def register():
    if PLAN.exists():return read(PLAN)
    scenes=read_jsonl(sim.ROOT/'scenes.jsonl')
    done={r['session'] for r in read(OLD/'room_history.json')}|{'train_0000','dev_0000'}
    devspeakers=sorted({s['speaker'] for r in scenes if r['split']=='dev' for s in r['speakers']},key=key)
    historical={s['speaker'] for r in scenes if r['session']=='dev_0000' for s in r['speakers']}
    development=set(devspeakers[:12])|historical
    heldout=set(devspeakers)-development
    paths=cache()
    def rank(r):
        missing={e['path'] for sp in r['speakers'] for e in sp['events'] if Path(e['path']).stem not in paths and not Path(e['path']).exists()}
        return len(missing),key(r['session'])
    sets={}
    for role,limit in [('train',9),('dev',3),('test',6)]:
        pool=[r for r in scenes if r['session'] not in done and r['split']==('train' if role=='train' else 'dev')]
        if role!='train':
            ids=development if role=='dev' else heldout
            pool=[r for r in pool if {s['speaker'] for s in r['speakers']}<=ids]
        bycount=[sorted((r for r in pool if len(r['speakers'])==k),key=rank)[:limit] for k in (2,3)]
        if min(map(len,bycount))<limit:raise ValueError('Insufficient rooms')
        sets[role]=[r['session'] for pair in zip(*bycount) for r in pair]
    obj=dict(seed=SEED,rooms=sets,manifest=digest(sim.ROOT/'scenes.jsonl'),initial=digest(WEIGHT),
             optimizer=digest(OLD/'milestone_71.pt'),recipe=digest(OLD/'protocol.json'),source=digest(__file__),
             rule='Initial checkpoint and every six new rooms, minimum mean Eq12-14 loss across fixed evenly spaced eligible windows in six speaker-disjoint development rooms. Stop after two consecutive failures to improve or 18 train rooms. No test selection.',
             test='12 previously unused rooms, six per original two/three-speaker roster. Re-render the first source alone in each two-speaker test room for the single-source control. Entire 60 s evaluated. All DOAs and mic-zero source images are physical simulation labels.',
             roster='Rank by fewest non-cached original FLACs then SHA256(seed|scene). Alternate 2/3. Train, Dev and Test speaker sets disjoint. Test uses only held-out validation speakers outside the earlier pilot dev scene.')
    OUT.mkdir(parents=True,exist_ok=True)
    fixed(PLAN,obj)
    return obj


class Renderer:
    def __init__(self):
        self.plan=register()
        if self.plan['source']!=digest(__file__) or self.plan['manifest']!=digest(sim.ROOT/'scenes.jsonl'):raise ValueError('Changed registration')
        self.scenes={r['session']:r for r in read_jsonl(sim.ROOT/'scenes.jsonl')}
        self.paths=cache()
        self.remote=SceneAudio()
        SCRATCH.mkdir(exist_ok=True)
        (SCRATCH/'noise').mkdir(exist_ok=True)
    def get(self,sid,solo=False):
        scene=copy.deepcopy(self.scenes[sid])
        if solo:scene['speakers']=scene['speakers'][:1]
        tag=sid+('_single' if solo else '')
        path=SCRATCH/(tag+'.npz')
        if not path.is_file():
            for speaker in scene['speakers']:
                for e in speaker['events']:
                    original=Path(e['path'])
                    p=original if original.exists() else self.paths.get(original.stem,SCRATCH/original.name)
                    if not p.exists():
                        audio=self.remote.audio.fetch(self.remote.indices[original.stem])
                        if sha256(audio).hexdigest()!=e['sha256']:raise ValueError('Source digest mismatch')
                        p.write_bytes(audio)
                    e['path']=str(p)
            x,y,silent,info=sim.render(scene,read(sim.CONFIG)['dns_commit'],SCRATCH/'noise')
            if not np.isfinite(y).all() or x.shape!=(4,960000) or y.shape!=(len(scene['speakers']),960000):raise ValueError('Unaligned render')
            if any(float(np.max(np.abs(v[m]),initial=0))>2e-5 for v,m in zip(y,silent)):raise ValueError('Silent target mask mismatch')
            np.savez(path,x=x,y=y,m=np.stack(silent),plan=digest(PLAN))
            save(OUT/(tag+'_render.json'),dict(room=sid,solo=solo,source_audio=[[e['sha256'] for e in sp['events']] for sp in scene['speakers']],
                 samples=960000,microphones=scene['microphones'],positions=[s['xyz'] for s in scene['speakers']],
                 reference='reverberant target image at microphone zero, same joint gain and clock as mixture',**info))
        with np.load(path) as z:
            if str(z['plan'])!=digest(PLAN):raise ValueError('Stale temporary room')
            return scene,z['x'],z['y'],z['m']


def dev(model,renderer):
    model.eval()
    values=[]
    with torch.inference_mode():
        for sid in renderer.plan['rooms']['dev']:
            scene,x,y,m=renderer.get(sid)
            items=list(windows(scene,x,y,m))
            for i in np.linspace(0,len(items)-1,min(8,len(items)),dtype=int):
                values.append(float(objective(model,items[i],1e-8,'cuda')[0]))
    return float(np.mean(values))


def train(renderer):
    if (OUT/'selected.json').exists():return
    configure(2026)
    model,_=load_supervised(WEIGHT,'cuda')
    state=torch.load(OLD/'milestone_71.pt',map_location='cpu',weights_only=True,mmap=True)
    if digest(OLD/'milestone_71.pt')!=renderer.plan['optimizer']:raise ValueError('Optimizer provenance')
    opt=torch.optim.Adam(model.parameters(),lr=5e-4)
    opt.load_state_dict(state['optimizer']);restore_rng(state['rng'])
    info=read(OLD/'protocol.json')
    del state
    history=[];bestpath=WEIGHT;best=dev(model,renderer);updates=2152;stale=0
    history.append(dict(rooms=0,updates=updates,dev_loss=best,weight=str(WEIGHT)))
    print('initial development loss',best,flush=True)
    for i,sid in enumerate(renderer.plan['rooms']['train'],1):
        if shutil.disk_usage(OUT).free<2*1024**3:raise OSError('Insufficient checkpoint headroom')
        start=time.perf_counter()
        scene,x,y,m=renderer.get(sid)
        items=list(windows(scene,x,y,m))
        model.train()
        losses=[train_batch(model,opt,items[n],1e-8,5.,'cuda')['loss'] for n in np.random.default_rng([2026,1,scene['seed']]).permutation(len(items))]
        updates+=len(items)
        save(OUT/(sid+'_training.json'),dict(room=i,updates=updates,n=len(items),loss=float(np.mean(losses)),seconds=time.perf_counter()-start))
        print('trained',i,sid,updates,flush=True)
        if i%6==0:
            v=dev(model,renderer)
            if v<best:
                best=v;stale=0;bestpath=OUT/f'rooms_{71+i}.pt'
                atomic_save(dict(kind='patse_supervised_dev_best',state_dict=model.state_dict(),config=info['model'],dev_loss=v,
                                 protocol_sha256=digest(PLAN),training_updates=updates),bestpath)
            else:stale+=1
            history.append(dict(rooms=i,updates=updates,dev_loss=v,best=best,weight=str(bestpath)))
            save(OUT/'development.json',dict(history=history,plan=digest(PLAN)))
            print('validation',i,v,flush=True)
            if stale==2:break
    save(OUT/'selected.json',dict(weight=str(bestpath),sha256=digest(bestpath),history=history,plan=digest(PLAN)))


def test(renderer):
    sel=read(OUT/'selected.json');weight=Path(sel['weight'])
    if sel['sha256']!=digest(weight):raise ValueError('Weight changed')
    model,_=load_supervised(weight,'cuda')
    freq=torch.arange(model.win//2+1,device='cuda')*model.sample_rate/model.win
    rows=[]
    for sid in renderer.plan['rooms']['test']:
        for solo in ([False,True] if len(renderer.scenes[sid]['speakers'])==2 else [False]):
            scene,x,y,m=renderer.get(sid,solo)
            xyz=torch.tensor(scene['microphones'],device='cuda',dtype=torch.float32)[None]
            dirs=np.array([s['xyz'] for s in scene['speakers']])-scene['center']
            dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
            p=torch.cat([phases_from_geometry(xyz,torch.tensor(d,dtype=torch.float32,device='cuda')[None],freq,343.) for d in dirs])
            outputs,_=extract_session(model,torch.from_numpy(x).cuda(),p,seam_policy='midpoint_cut_with_zero_tail_padding')
            yp=outputs.cpu().numpy()
            for k,sp in enumerate(scene['speakers']):
                pair=[si_sdr(ref,yp[k]) for ref in y]
                rows.append(dict(room=sid,speakers=len(y),target=sp['speaker'],target_slot=k,raw=si_sdr(y[k],x[0]),output=pair[k],
                    raw_estoi=float(stoi(y[k],x[0],16000,extended=True)),output_estoi=float(stoi(y[k],yp[k],16000,extended=True)),
                    best_matches_requested=bool(np.argmax(pair)==k),cross_reference_SI_SDR=pair,output_sha256=sha256(yp[k].tobytes()).hexdigest()))
        print('scored',sid,flush=True)
    write_jsonl(OUT/'targets.jsonl',rows)
    groups={}
    for k in (1,2,3):
        g=[r for r in rows if r['speakers']==k]
        groups[str(k)]=dict(rooms=len({r['room'] for r in g}),targets=len(g),correct_id=sum(r['best_matches_requested'] for r in g),
                            **{c:float(np.mean([r[c] for r in g])) for c in ('raw','output','raw_estoi','output_estoi')})
    save(OUT/'test.json',dict(groups=groups,selection=digest(OUT/'selected.json'),ledger=digest(OUT/'targets.jsonl')))
    print(groups,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['register','run']);a=parser.parse_args()
    plan=register()
    if a.stage=='run':
        r=Renderer();train(r);test(r)
    else: print(plan['rooms'])
