import math
from statistics import mean
from unittest.mock import patch
from common import *
from src.training import dataset
import pyroomacoustics as pra

def delta_angle(a,b):
    return abs((a-b+180)%360-180)

def db(x,y):
    return 10*math.log10(x/y)

def placement(module,ds,i):
    positions=[]
    setup={}
    render=module._generate_room_rirs
    add=pra.ShoeBox.add_source
    def observe_render(azimuths,**kwargs):
        setup.update(room_dim=kwargs['room_dim'],distance=kwargs['source_distance'])
        return render(azimuths,**kwargs)
    def add_source(room,position,*a,**kw):
        positions.append(list(position))
        return add(room,position,*a,**kw)
    with patch.object(module,'_generate_room_rirs',observe_render),patch.object(pra.ShoeBox,'add_source',add_source):
        item=ds[i]
    angles=item['metadata']['source_azimuths_deg']
    assert len(positions)==len(angles)==3
    cx,cy=[x/2 for x in setup['room_dim'][:2]]
    rendered=[math.degrees(math.atan2(x-cx,y-cy))%360 for x,y,_ in positions]
    return item,dict(**setup,positions=positions,requested=angles,rendered=rendered,
                     error_deg=[delta_angle(a,b) for a,b in zip(angles,rendered)],
                     encoded_degree_mismatch=[round(a)%360!=round(b)%360 for a,b in zip(angles,rendered)])

def power_row(images,mask):
    mic0=images[:,0].double().square().mean(-1)
    active=images[:,mask].double().square().mean((-1,-2))
    out={}
    for k,p in [('mic0',mic0),('active',active)]:
        out[k]=dict(power=p.tolist(),rank0=1+int((p[1:]>p[0]).sum()),sir01_db=db(p[0],p[1]),
                    sir02_db=db(p[0],p[2]))
    agg=images[1:,mask].sum(0).double().square().mean()
    out['aggregate_sir_db']=db(active[0],agg)
    return out

def main():
    rows=[]
    oracle=model('hold3').eval()
    train={}
    for arm in ('standard','paired'):
        path=job/f'train-{arm}'/'done.json'
        train[arm]=read(path)
        assert train[arm]['initial']==manifest['common_initial']
        assert sha(path.parent/'endpoint.pt')==train[arm]['weights_sha256']
    requests={arm:[] for arm in train}
    for split,seed,key in [('gate',230,'train_data'),('validation',42,'val_data')]:
        ds=dataset.LibriSpeechTSEDataset(**cfg[key],random_seed=seed,return_source_components=True)
        endpoints={}
        for name in ('85','initial','standard','paired'):
            path=job/f'eval-{name}-{split}'/'done.json'
            if path.is_file():
                endpoints[name]=read(path)
        for i in range(16):
            item,actual=placement(dataset,ds,i)
            frozen=scene(split,i)
            images=item['source_components']
            b=frozen['batch']
            assert torch.equal(images,frozen['images']) and torch.equal(item['mixture'],b['mixture'][0])
            assert torch.equal(item['target'],images[0]) and torch.equal(item['azim_vec'],frozen['cues'][0])
            data=power_row(images,item['mic_mask'].bool())
            # Match the actual encoder frame count for the padded 16,000-sample signal.
            padded,_=oracle.pad_signal(b['mixture'])
            frames=1+padded.shape[-1]//oracle.hop
            labels=[oracle._compute_oracle_activity(image[None],b['mic_mask'],frames) for image in images[:2]]
            data['activity_mismatched_frames']=int((labels[0]!=labels[1]).sum())
            data['activity_frames']=frames
            data['stored_sir_db']=item['metadata']['sir_db']
            assert abs(data['stored_sir_db']-data['active']['sir02_db'])<2e-5
            receipt={}
            for name,x in endpoints.items():
                r=x['rows'][i]
                assert r['mix']==tensor_hash(b['mixture']) and x['weights_sha256']=={'initial':HOLD,'85':RELEASE,**{k:v['weights_sha256'] for k,v in train.items()}}[name]
                receipt[name]={}
                for cue in ('0','1','zero','shuffle0','shuffle1'):
                    v=r['cues'][cue]
                    receipt[name][cue]=dict(pair_winner=int(v['si_snr'][1]>v['si_snr'][0]),
                                            best_of_three=max(range(3),key=v['si_snr'].__getitem__),
                                            original_gain=v['si_snri'][0],switched_gain=v['si_snri'][1])
            if split=='gate' and i<4:
                for name,t in train.items():
                    for j,u in enumerate(t['updates']):
                        if u['scene']!=i:
                            continue
                        assert u['adam_step']==2841+j and u['seed']==8000+j
                        for cue,obs in zip(u['targets'],u['delivered'],strict=True):
                            assert obs['mix']==tensor_hash(b['mixture']) and obs['cue']==tensor_hash(frozen['cues'][cue])
                            assert obs['target']==tensor_hash(images[cue])
                            power=data['mic0']['power']
                            requests[name].append(dict(scene=i,step=j+1,cue=cue,req_louder=power[cue]>power[1-cue],
                                                      req_loudest=power[cue]==max(power)))
            rows.append(dict(split=split,i=i,placement=actual,level=data,receipts=receipt))
    for arm,req in requests.items():
        assert len(req)==24
    finish('levels.json',dict(rows=rows,requests=requests,train_receipt_sha={arm:sha(job/f'train-{arm}'/'done.json') for arm in train},
                              root=str(job.relative_to(ROOT))))
if __name__=='__main__':
    main()
