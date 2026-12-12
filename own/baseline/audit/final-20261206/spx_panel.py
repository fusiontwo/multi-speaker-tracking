"""Development and single-factor generalization measurements at a saved matched interval."""
import json
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

here=Path(__file__).resolve().parent
arm,stage,point=sys.argv[1:]
if arm=='corrected':
    sys.path.insert(0,str(here.parent/'spatex-full-pair-training/direction/corrected'))
    import local
    local.modules()
sys.path.insert(0,str(here.parent/'completion-20261203/spatex/single'))
import functional as f
from functional import s,torch,np
from gates import collate

def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest=here/'spx-dev'/arm/stage/(point+'.json')
    if dest.exists():return
    dest.parent.mkdir(exist_ok=True,parents=True)
    ck=here/'spx-endpoints'/arm/stage/(point+'.pt')
    cp=torch.load(ck,map_location='cpu',mmap=True,weights_only=False)
    assert cp['binding']['stage']==stage and cp['binding']['arm']==arm and cp['stage_step']==int(point)
    cfg=s.read(s.CFG)
    model=f.net.Net(**cfg['model_params']).eval()
    model.load_state_dict(cp['model'])
    meta=s.read(s.HERE/'preflight.json')
    pools={k:f.scene_table(k,meta) for k in ('gate','validation')}
    dataset=f.ds.LibriSpeechTSEDataset(**cfg['train_data'],random_seed=230,return_source_components=True)
    dataset.set_epoch(0)
    row=meta['sets']['gate']['rows'][0]
    source_paths=[Path(x) for x in row['source_utterances']]
    enroll_path=Path(row['enrollment_utterance'])
    valrow=meta['sets']['validation']['rows'][0]
    original_load=f.ds._load_wav
    def variant(kind,seed=0):
        other_paths={}
        if kind=='different_utterance':
            for i,src in enumerate(source_paths[:2]):
                candidates=[p for p in sorted(src.parent.parent.rglob('*.flac')) if p not in (src,enroll_path)]
                other_paths[str(src)]=candidates[seed%len(candidates)]
        elif kind=='different_speaker':
            # The speaker and its utterance change together. The speech content is not held fixed here.
            other_paths={str(source_paths[0]):Path(valrow['source_utterances'][0]),
                         str(enroll_path):Path(valrow['enrollment_utterance'])}
        def load(path,sr,n,rng=None):
            value=original_load(path,sr,n,rng)
            if str(path) in other_paths:
                return original_load(str(other_paths[str(path)]),sr,n,random.Random(12060+seed))
            return value
        sampler=dataset._sample_azimuths
        def angles(*args):
            original=sampler(*args)
            return [original[1],original[0],*original[2:]] if kind=='swapped_bearings' else original
        with patch.object(f.ds,'_load_wav',load),patch.object(dataset,'_sample_azimuths',angles):
            item=dataset[0]
        scene=dict(batch=collate([item]),images=item['source_components'],
                   cues=torch.stack([dataset._get_azim_vector(a) for a in item['metadata']['source_azimuths_deg']]))
        scene['enrollments']=(scene['batch']['enrollment'],pools['gate'][0]['enrollments'][1])
        assert torch.equal(scene['batch']['mic_xyz'],pools['gate'][0]['batch']['mic_xyz'])
        if kind!='swapped_bearings':
            assert torch.equal(scene['cues'],pools['gate'][0]['cues'])
        return scene
    tests=[('train_equal',i,pools['gate'][i],0,2,False) for i in range(4)]
    tests.extend(('A_same_speakers_new_speech',i,variant('different_utterance',i),0,2,False) for i in range(4))
    tests.extend([('B_swapped_bearings',0,variant('swapped_bearings'),0,2,False),
                  ('E_replaced_speaker_at_fixed_bearing',0,variant('different_speaker'),0,2,False)])
    for i,sc in enumerate(pools['validation']):
        for name,level in [('E_dev_equal',0),('D_dev_quiet_first',9),('D_dev_quiet_second',-9)]:
            tests.append((name,i,sc,level,2,False))
        tests.extend([('F_dev_three_equal',i,sc,0,3,False),('G_dev_three_natural',i,sc,0,3,True)])
    tick=time.monotonic()
    rows=[]
    with torch.inference_mode():
        for name,i,scene,level,n,natural in tests:
            cached=dest.parent/(point+'-rows')/(name+'-'+str(i)+'.json')
            if cached.exists():
                rows.append(s.read(cached))
                continue
            began=time.monotonic()
            im=scene['images'][:n].clone()
            if not natural:
                e=im[:,0].double().square().mean(-1)
                im*=torch.sqrt(e[0]/e).to(im.dtype)[:,None,None]
                im[1]*=10**(level/20)
            mix=sum(im[1:],im[0])[None]
            energy=im[:,0].double().square().mean(-1)
            row=dict(condition=name,idx=i,power=energy.tolist(),level=level,n=n,outputs=[])
            for target,enroll in [(0,0),(1,0),(1,1)]:
                b=dict(scene['batch'],mixture=mix,target=im[target:target+1],
                       enrollment=scene['enrollments'][enroll],azim_vec=scene['cues'][target:target+1])
                x,gt,en,cue,mask,xyz,_=f.ds.unpack_batch(b,'cpu')
                opts={'enrolled_activity_target':im[enroll:enroll+1]} if arm=='corrected' else {}
                infer_start=time.monotonic()
                pred,loss=model(x,gt,en,cue,mic_mask=mask,mic_xyz=xyz,**opts)
                inference_seconds=time.monotonic()-infer_start
                ref=im[:,0].double().numpy()
                scores=np.array([f.si_snr(pred[0,0].double().numpy(),v) for v in ref])
                row['outputs'].append(dict(target=target,enrollment=enroll,inference_seconds=inference_seconds,loss=float(loss),chosen=int(scores.argmax()),
                        sisnri=float(scores[target]-f.si_snr(x[0,0].double().numpy(),ref[target]))))
            row['seconds']=time.monotonic()-began
            cached.parent.mkdir(exist_ok=True)
            s.dump(cached,row)
            rows.append(row)
    s.dump(dest,dict(global_step=cp['global_step'],arm=arm,stage=stage,stage_step=int(point),rows=rows,
                     evaluation_seconds=time.monotonic()-tick,dtype='CPU float32',independent=False))
if __name__=='__main__':run()
