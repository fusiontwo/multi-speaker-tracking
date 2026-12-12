"""Check the native 6M azimuth readout on the actual E4B training and failed G3 input panels."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
GEM=HERE.parent
ROOT=GEM.parents[2]
sys.path.insert(0,str(ROOT/'recipes/phasecoder_llm_20261202'))
import pllm_common as C

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def delta(angle, reference):
    return np.abs((angle-reference+180)%360-180)

def checkpoint_head():
    from pllm_render import Encoder
    enc=Encoder()
    assert enc.backend=='cpu' and enc.digest==read(GEM/'spatial-binding.json')['restored_encoder_state']
    head=enc.model.dense_azimuth
    kernel,bias=np.asarray(head.kernel.value),np.asarray(head.bias.value)
    assert kernel.shape==(256,38) and bias.shape==(38,)
    out=HERE/'azimuth-head.npz'
    if not out.exists():
        np.savez(out,kernel=kernel,bias=bias,fingerprint=enc.digest)
    with np.load(out,allow_pickle=False) as saved:
        assert np.array_equal(saved['kernel'],kernel) and np.array_equal(saved['bias'],bias)

def source_windows(scene, source, k):
    import soundfile as sf
    start=source['start']
    t=np.arange(k)*C.HOP
    mask=(t>=start)&(t+C.WIN<=min(start+source['n'],scene['n_samples']))
    for other in scene['sources']:
        if other is not source and not other['dropped']:
            mask &= (t+C.WIN<=other['start'])|(t>=other['start']+other['n'])
    indices=np.flatnonzero(mask)
    dry,rate=sf.read(C.LIBRI/source['utt'],dtype='float64')
    assert rate==C.FS and dry.ndim==1
    energy=np.array([np.sum(dry[o-start:o-start+C.WIN]**2) for o in t[indices]])
    return indices,energy

def assess(active, ids, energies, az, reference):
    pred=active[ids]
    bearings=(10*pred.astype(int)-180)%360
    heard=pred!=37
    error=delta(bearings,reference)
    good=heard&(error<=10)
    crossed=heard&(delta(bearings,az)<=10)
    return dict(n=len(ids),direction_decisions=int(heard.sum()),within_10=int(good.sum()),crossed_within_10=int(crossed.sum()),
        active_mae=float(error[heard].mean()) if heard.any() else None,
        no_source_fraction=float(1-heard.mean()) if len(ids) else None,
        dry_energy_accuracy=float(energies@good/energies.sum()) if energies.sum() else None,
        quadrants=np.bincount((bearings[heard]//90).astype(int),minlength=4).tolist(),
        frames=ids.tolist(),classes=pred.tolist())

def get_azimuth(x, kernel, bias, archived):
    features=x.astype('f8')
    logits=features@kernel+bias
    pred=logits.argmax(1)
    bad=np.flatnonzero(pred!=archived) if archived is not None else []
    for i in bad:
        # The renderer stored the post-ReLU representation at half precision. Include
        # both operand quantization and a conservative FP32 GEMM accumulation bound.
        a,b=pred[i],archived[i]
        half_ulp=np.maximum(np.abs(np.spacing(x[i]).astype('f8')),2**-24)/2
        quant=half_ulp@np.abs(kernel[:,a]-kernel[:,b])
        roundoff=(256*np.finfo('f4').eps)*(features@(np.abs(kernel[:,a])+np.abs(kernel[:,b])))[i]+1e-5
        assert logits[i,a]-logits[i,b]<=quant+roundoff
    return pred,len(bad)

def main():
    import torch
    from torch import nn
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    state=read(GEM/'kv/g3-training.json')
    assert sha(Path(state['checkpoint']))==state['sha256']
    checkpoint=torch.load(state['checkpoint'],map_location='cpu',weights_only=False)
    projector=nn.Sequential(nn.Linear(256,2048),nn.GELU(),nn.Linear(2048,2048))
    projector.load_state_dict({k.removeprefix('net.'):v for k,v in checkpoint['proj'].items()},strict=True)
    projector.eval()
    del checkpoint
    roster=read(GEM/'g3-roster.json')
    native=np.load(HERE/'azimuth-head.npz')
    kernel,bias=native['kernel'].astype('f8'),native['bias'].astype('f8')
    assert str(native['fingerprint'])==read(GEM/'spatial-binding.json')['restored_encoder_state']
    data=C.OUT/'data'
    rotated_idx=read(C.OUT/'controls/index-test-rot90.json')
    rotated_emb=np.load(C.OUT/'controls/emb-test-rot90.npy',mmap_mode='r')
    rows=[]
    for split in ('train','test'):
        scenes={s['id']:s for line in (data/f'specs-{split}.jsonl').read_bytes().splitlines() if (s:=json.loads(line))}
        index=read(data/f'index-{split}.json')
        emb=np.load(data/f'emb-{split}.npy',mmap_mode='r')
        archived=np.load(data/f'enc-{split}.npy',mmap_mode='r')
        selections=([pair for stage in roster['stages'] for pair in stage['examples']] if split=='train'
                    else [pair for items in roster['heldout'].values() for pair in items])
        for sid,qi in selections:
            s=scenes[sid]
            task=s['qa'][qi]['task']
            row=dict(id=sid,qa=qi,task=task,split=split,source=[])
            k=index[sid]['K']
            off=index[sid]['offset']
            ref=archived[off:off+k+1,0]
            inputs={'nominal':emb[off:off+k+1]}
            if split=='test' and task!='T4':
                r=rotated_idx[sid]
                assert r['K']==k
                inputs['plus90']=rotated_emb[r['offset']:r['offset']+k+1]
            predictions={}
            for mode,x in inputs.items():
                pred,mismatches=get_azimuth(x,kernel,bias,ref if mode=='nominal' else None)
                predictions[mode]=pred
                if mode=='nominal':
                    row.update(rounding_ties=mismatches,nominal_windows=k+1)
                if split=='test':
                    modes=(['sft','query'] if task=='T4' else ['rotation_reference']) if mode=='nominal' else ['rotation_plus90']
                    spatial=np.repeat(x[-1:].astype('f4'),C.N_SPATIAL,axis=0)
                    spatial[:k]=x[:-1]
                    with torch.inference_mode():
                        proj=projector(torch.from_numpy(spatial)[None]).flatten(0,1)
                    h=hashlib.sha256(proj.numpy().tobytes()).hexdigest()
                    for name in modes:
                        assert h==read(GEM/f'g3-predictions/{name}-{sid}-{qi}.json')['projected_sha256'],(name,sid)
                    row[mode+'_projected_sha256']=h
            for source in s['sources']:
                xyz=np.array(source['pos'])-s['array_center']
                az=np.degrees(np.arctan2(xyz[1],xyz[0]))%360
                assert delta(az,source['az'])<1e-8
                if source['dropped']:
                    continue
                idx,energy=source_windows(s,source,k)
                source_row=dict(speaker=source['spk'],az=float(az),quadrant=int(az//90))
                for mode,pred in predictions.items():
                    bearing=(az+90)%360 if mode=='plus90' else az
                    cross=az if mode=='plus90' else (az+90)%360
                    source_row[mode]=assess(pred,idx,energy,cross,bearing)
                if 'plus90' in predictions and len(idx):
                    source_row['both_majority']=all(2*source_row[m]['within_10']>len(idx) for m in predictions)
                row['source'].append(source_row)
            rows.append(row)
    assert [sum(r['split']==k for r in rows) for k in ('train','test')]==[40,8]
    report=dict(state_digest=str(native['fingerprint']),adapter_sha256=state['sha256'],registration_sha256=sha(HERE/'registration.md'),
                code_sha256=sha(Path(__file__)),rows=rows)
    output=HERE/'measured.json'
    encoded=json.dumps(report,indent=1,allow_nan=False)+'\n'
    if output.exists():
        assert output.read_text()==encoded
    else:
        tmp=output.with_suffix('.pending')
        tmp.write_text(encoded)
        tmp.replace(output)

if __name__=='__main__':
    if sys.argv[1]=='export':
        checkpoint_head()
    elif sys.argv[1]=='measure':
        main()
    else:
        raise ValueError(sys.argv[1])
