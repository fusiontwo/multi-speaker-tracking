"""Compare the feature API with independent official forward artifacts for every LOCATA evaluation frame."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from baselines.phasecoder.extractor import PhaseCoderExtractor,HEADS
from evaluation.locata import load_recording,angular_error
from evaluation.io import digest,write_jsonl

OUT=Path('results/metrics/four_model_validation/phasecoder')
ARCHIVE=Path('results/metrics/phasecoder_locata/eval')
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model=PhaseCoderExtractor()
    provenance=json.loads((ARCHIVE/'provenance.json').read_text())
    assert model.loaded_leaves==provenance['loaded_checkpoint_leaves']==95 and model.checkpoint_sha256==provenance['checkpoint_tree_sha256']
    recordings=json.loads((ARCHIVE/'protocol_lock.json').read_text())['cohort']
    colab_diff={};rows=[];maxdiff={k:0. for k in HEADS};batch_delta={}
    for i,p in enumerate(map(Path,recordings)):
        x,xyz,refs,_=load_recording(p,list(range(8)))
        out=model.extract(x.reshape(-1,8),16000,xyz)
        if i==0:
            from phasecoder_jax import utils,checkpoint_utils,phasecoder_model,model_hparams
            hp=model_hparams.HParams();size=(hp.num_frames-1)*hp.hop_size+hp.window_size
            audio=x.reshape(-1,8)[:size*2]
            colab=model.extract(audio,16000,xyz,batch_size=2,framing='colab')
            direct=checkpoint_utils.eval_step(model.model,utils.get_mag_phase_features(audio.reshape(2,size,8)),phasecoder_model.arbitrary_mic_geometry_embeddings(xyz))
            for name,array in zip(HEADS,direct,strict=True):
                colab_diff[name]=float(np.abs(colab[name]-np.asarray(array)).max())
                np.testing.assert_allclose(colab[name],array,rtol=2e-5,atol=4e-5)
            alt=model.extract(x[:5].reshape(-1,8),16000,xyz,3)
            for k in HEADS:
                batch_delta[k]=float(np.abs(alt[k]-out[k][:5]).max());np.testing.assert_allclose(alt[k],out[k][:5],atol=4e-5,rtol=2e-5)
        with np.load(ARCHIVE/(p.parents[1].name+'_'+p.parent.name+'.npz')) as z:
            for k in HEADS:
                np.testing.assert_allclose(out[k],z[k],atol=4e-5,rtol=2e-5)
                maxdiff[k]=max(maxdiff[k],float(np.abs(out[k]-z[k]).max()))
        for j,r in enumerate(refs):
            active=[s for s in r['sources'] if s['activity_fraction']>=.5]
            idx={k:int(out[k][j].argmax()) for k in ('azimuth','distance','elevation')}
            row=dict(folder=str(p),frame=j,num_active=len(active),**idx)
            if len(active)==1:
                s=active[0];row.update(gt=s,azimuth_error=None if idx['azimuth']==37 else float(angular_error(idx['azimuth']*360/37,s['azimuth_degrees'])),
                    distance_error=None if idx['distance']==12 else float(abs(.1+idx['distance']*5.9/12-s['distance_m'])))
            rows.append(row)
    single=[r for r in rows if r['num_active']==1]
    valid=lambda k:[r[k] for r in single if r[k] is not None]
    az=valid('azimuth_error');d=valid('distance_error')
    write_jsonl(OUT/'frames.jsonl',rows)
    obj=dict(recordings=len(recordings),frames=len(rows),single_active=len(single),checkpoint=model.checkpoint_sha256,leaves=model.loaded_leaves,
        colab_waveform_samples=size,colab_direct_max_abs_error=colab_diff,archived_forward_max_abs_error=maxdiff,batch_partition_max_abs_error=batch_delta,azimuth_finite=len(az),azimuth_conditional_MAE_deg=float(np.mean(az)) if az else None,
        azimuth_Acc10_including_abstentions=sum(e<=10 for e in az)/len(single),distance_finite=len(d),distance_conditional_MAE_m=float(np.mean(d)) if d else None,
        elevation_bin_histogram=dict(Counter(r['elevation'] for r in single)),elevation_physical_error=None,
        elevation_scope='Official notebook returns class index only. A unique bin-to-degree mapping for the trained weights is undocumented. Native GT signed elevation and zenith retained.',
        decoder='Official Colab angle/distance bin centres and README final no-source class. Only one active source for both physical errors. No oracle nearest-speaker match.',
        transfer='NOTSOFAR speaker identity is scored separately in results/metrics/phasecoder_full_probe',archive=digest(ARCHIVE/'protocol_lock.json'),code=digest(__file__),extractor=digest('baselines/phasecoder/extractor.py'))
    (OUT/'summary.json').write_text(json.dumps(obj,indent=2))
if __name__=='__main__':main()
