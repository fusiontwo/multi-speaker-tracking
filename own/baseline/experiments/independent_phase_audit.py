"""Prospective physical-bearing verification and traced release geometry layout."""
import json
from pathlib import Path
from experiments.independent_paths import AUDIT
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import soundfile as sf
from baselines.phasecoder.extractor import PhaseCoderExtractor
from evaluation.io import digest
from evaluation.locata import load_recording
from experiments.method_audit_phase import decode
from scipy.signal import resample_poly

OUT=AUDIT/'phasecoder'
PLAN=Path('configs/independent_phase_bearings.json')

def record(model,x,mic,label,truth,layout="release"):
    pred=model.extract(x,16000,mic,geometry_layout=layout)
    out=[]
    for i,g in enumerate(truth):
        if g is None:continue
        k=int(pred['azimuth'][i].argmax());az=decode(k,'signed')
        out.append(dict(group=label,frame=i,bin=k,azimuth=az,known=g,azimuth_error=None if az is None else abs((az-g[0]+180)%360-180),
                        distance_bin=int(pred['distance'][i].argmax()),elevation_bin=int(pred['elevation'][i].argmax())))
    return out

def parity(adapter,x,mic):
    from phasecoder_jax import utils, phasecoder_model
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    from baselines.phasecoder.extractor import VENDOR
    ref,_=load_published_ocdbt(VENDOR/'checkpoints/v1')
    features=utils.get_mag_phase_features(x[None]);positions=phasecoder_model.arbitrary_mic_geometry_embeddings(mic)
    shared=adapter._features(x[None]); mpe=adapter._geometry(mic)
    diffs={'magphase':float(np.max(np.abs(shared-features))),'geometry':float(np.max(np.abs(positions-mpe)))}
    def trace(model,feat,geometry):
        layers=[model.proj_layer,model.sin_embedding_layer_frames,*model.transformer_block_list,model.dense_1,model.dense_2,model.dense_azimuth,model.dense_dist,model.dense_elevation]
        names={id(layer):str(i)+'_'+type(layer).__name__ for i,layer in enumerate(layers)}
        values={}
        def attach(cls):
            original=cls.__call__
            def hook(self,*args,**kw):
                out=original(self,*args,**kw)
                if id(self) in names:values[names[id(self)]]=np.asarray(out)
                return out
            return hook
        with ExitStack() as stack:
            for cls in {type(layer) for layer in layers}:stack.enter_context(patch.object(cls,'__call__',attach(cls)))
            out=model(feat,geometry.reshape(1,len(mic),-1),train=False)
        return values,[np.asarray(v) for v in out]
    a,heads=trace(ref,features,positions);b,_=trace(adapter.model,shared,mpe)
    assert a.keys()==b.keys() and len(a)>=10
    diffs.update({k:float(np.max(np.abs(v-b[k]))) for k,v in a.items()})
    exported=adapter.extract(x,16000,mic,batch_size=1)
    for key,v in zip(('azimuth','distance','elevation','embeddings'),heads):
        diffs[key]=float(np.max(np.abs(exported[key]-v)))
    # Constant geometry removes the index ambiguity. Any remaining difference
    # measures implementation differences outside the index transformation.
    from baselines.phasecoder.frame_major import eval_step as aligned_step
    equal=np.broadcast_to(np.asarray(positions).reshape(len(mic),-1)[:1],(len(mic),np.shape(positions)[-1])).copy()
    rel=adapter._step(adapter.model,features,equal)
    fixed=aligned_step(adapter.model,features,equal)
    control=[float(np.max(abs(np.asarray(a)-np.asarray(b)))) for a,b in zip(rel,fixed,strict=True)]
    assert max(control)<5e-5
    T=features.shape[1];C=len(mic)
    return dict(max_abs=diffs,constant_geometry_layout_control=control,frames=T,channels=C,patch_geometry_index_disagreements=int(sum(np.repeat(np.arange(C),T)!=np.tile(np.arange(C),T))),total=T*C)

def main():
    cfg=json.loads(PLAN.read_text()); OUT.mkdir(exist_ok=True,parents=True)
    p=OUT/'protocol.sha256'
    if p.exists():assert p.read_text()==digest(PLAN)
    p.write_text(digest(PLAN))
    model=PhaseCoderExtractor()
    mic=np.array([[.09,0,.01],[.03,.09,-.02],[-.07,.06,.04],[-.08,-.03,-.01],[-.01,-.1,.02],[.06,-.04,-.04]])
    mic-=mic.mean(0)
    rows=[];aligned=[];sources={};par=None
    for n,who in enumerate(cfg['speakers']):
        f=next(iter(sorted(Path('data_external/four_model_patse_sources').glob(who+'-*.flac'))))
        dry,sr=sf.read(f);assert sr==16000
        chunks=dry[:len(dry)//4600*4600].reshape(-1,4600)
        src=chunks[np.argmax((chunks**2).sum(1))];sources[str(f)]=digest(f)
        frames=[];truth=[]
        for az in cfg['azimuths_deg']:
            for e in cfg['elevations_deg']:
                d=cfg['distance_m'][n];a,b=np.deg2rad([az,e])
                loc=d*np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
                r=np.linalg.norm(mic-loc,axis=1);lag=(r-r.min())*16000/343
                frames.append(np.stack([np.interp(np.arange(4000)+160-k,np.arange(len(src)),src)/v for k,v in zip(lag,r)],1))
                truth.append([az,e,d])
        x=np.concatenate(frames).astype('float32');x*=.9/abs(x).max()
        if par is None:par=parity(model,x[:4000],mic)
        rows+=record(model,x,mic,'synthetic_'+who,truth)
        aligned+=record(model,x,mic,'synthetic_'+who,truth,'paper_frame_major')
    for folder in sorted(Path('data_external/locata/eval/task1').glob('*/benchmark2')):
        w,m,r,_=load_recording(folder,cfg['channels']);x=w.reshape(-1,len(m));x*=.9/abs(x).max()
        truth=[]
        for frame in r:
            active=[s for s in frame['sources'] if s['activity_fraction']>=.5]
            truth.append([active[0][k] for k in ('azimuth_degrees','elevation_degrees','distance_m')] if len(active)==1 else None)
        rows+=record(model,x,m,str(folder),truth)
        aligned+=record(model,x,m,str(folder),truth,"paper_frame_major")
    (OUT/'results.json').write_text(json.dumps(dict(protocol=digest(PLAN),weights=model.checkpoint_sha256,sources=sources,parity=par,rows=rows,frame_major=aligned),indent=2))
if __name__=='__main__':main()
