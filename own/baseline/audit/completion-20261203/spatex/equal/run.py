"""Complete the 0-dB physical intervention on the existing whole-record fixed-4 roster."""
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[3]
FULL=BASE/'audit/spatex-level-followup/full-duration'
OLD=FULL/'attempt-001'
sys.path.insert(0,str(FULL))
from verify import scores as np_scores
sys.path.insert(0,str(BASE/'tools/spatex_fixed4_compat'))
import direction_controls as dc
import numpy as np
import torch


def read(p):
    return json.loads(p.read_bytes())


def write(p,x):
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
    tmp.replace(p)


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261203)
    native=read(dc.OUT)
    assert dc.sha(dc.OUT.read_bytes())=='914d6037873fd40512614437406cac1c38b5f262237204ad4e256c3e93942249'
    cfg_path=dc.RUN/'run/config.json'
    assert dc.sha(cfg_path.read_bytes())==native['config_sha256']
    cfg=read(cfg_path)
    ds=dc.LibriSpeechTSEDataset(**cfg['test_data'],random_seed=20261203,return_source_components=True)
    ds.set_epoch(0)
    scenes=dc.make_scenes(ds)
    roster=read(OLD/'roster.json')['rows']
    assert len(scenes)==len(roster)==16
    release=read(OLD/'run.json')['checkpoints']
    fixed=HERE.parent/'corrected/endpoint.pt'
    models=[('85.pt',dc.TREE/native['release']['checkpoint'],release['85.pt']),
            ('hold3',dc.RUN/'gates/gate3_state.pt',release['hold3']),
            ('corrected',fixed,read(fixed.with_name('trained.json'))['sha256'])]
    historical=tuple(map(json.loads,(OLD/'scores.jsonl').read_text().splitlines()))
    results={}
    for name,path,sha in models:
        model,_=dc.load_model(path,sha,cfg['model_params'])
        levels=(0,-9,9) if name=='corrected' else (0,)
        for i,((refmix,pristine,mask,xyz,_,cues,original),scene) in enumerate(zip(scenes,roster,strict=True)):
            assert original==native['sets']['unseen']['scenes'][i]
            assert digest(refmix)==scene['mixture_sha256'] and digest(refmix)==digest(((pristine[0]+pristine[1])+pristine[2])[None])
            assert [digest(t) for t in pristine]==scene['full_image_sha256']
            assert [digest(t) for t in cues]==scene['cue_sha256'] and digest(mask)==scene['mask_sha256'] and digest(xyz)==scene['mic_xyz_sha256']
            power=pristine[:,0].double().square().mean(dim=1)
            for db in levels:
                images=pristine.clone()
                images[1]*=math.sqrt(float(power[0]/power[1]))*10**(db/20)
                mixture=((images[0]+images[1])+images[2])[None]
                realized=images[:,0].double().square().mean(dim=1)
                assert abs(10*math.log10(float(realized[1]/realized[0]))-db)<1e-5
                if db:
                    assert digest(mixture)==scene['arms']['low' if db<0 else 'high']['mixture']
                base=np_scores(mixture.numpy(),images.numpy())
                key=f'{name}-{i:02d}-{db}'
                receipt=HERE/(key+'.json')
                binding=dict(scene=i,model=name,checkpoint=sha,level_db=db,mix_sha=digest(mixture),
                             reference_sha=[digest(x) for x in images],powers=realized.tolist())
                if receipt.is_file():
                    scored=read(receipt)
                    assert scored['binding']==binding
                    for j,out in enumerate(scored['cues']):
                        cached=np.load(HERE/(key+f'-{j}.npy'),allow_pickle=False)
                        assert dc.sha(cached.tobytes())==out['sha']
                        np.testing.assert_allclose(np_scores(cached,images.numpy()),out['si_snr'],rtol=0,atol=1e-8)
                    continue
                row=[]
                for j in (0,1):
                    with torch.inference_mode():
                        wave=model(mixture,gt=None,enrollment=None,azim_vec=cues[j],mic_mask=mask,mic_xyz=xyz)
                    assert torch.isfinite(wave).all() and wave.shape==refmix.shape
                    values=np.asarray(dc.scores(wave,images))
                    np.testing.assert_allclose(np_scores(wave.numpy(),images.numpy()),values,atol=1e-8,rtol=0)
                    np.save(HERE/(key+f'-{j}.npy'),wave.numpy(),allow_pickle=False)
                    row.append(dict(si_snr=values.tolist(),si_snri=(values-base).tolist(),sha=digest(wave)))
                assert not all(row[0]['si_snr'][j] > row[0]['si_snr'][1-j] for j in (0,1))
                write(receipt,dict(binding=binding,cues=row))
        del model
        for cohort,indices in [('all',list(range(16))),('primary',[i for i in range(16) if i not in (0,5,10,15)])]:
            for level in (-9,0,9):
                hits=[0,0]
                joint=0
                for i in indices:
                    if level in levels:
                        rows=read(HERE/f'{name}-{i:02d}-{level}.json')['cues']
                    else:
                        rows=sorted([x for x in historical if x['scene']==i and x['model']==name and x['arm']==('low' if level==-9 else 'high')],key=lambda r:r['cue'])
                    assert len(rows)==2
                    correct=[x['si_snr'][j]>x['si_snr'][1-j] for j,x in enumerate(rows)]
                    joint+=all(correct)
                    hits=[n+int(h) for n,h in zip(hits,correct)]
                results[f'{name}/{cohort}/{level}']=dict(scenes=len(indices),hits=hits,joint=joint)
        write(HERE/'results.json',results)
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    main()
