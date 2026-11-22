"""Post-hoc dev-only diagnostic; never replaces the frozen original outputs.

Diagnoses amplitude/label-contract ambiguities after observing failed localization.
Shared gain preserves all interchannel ratios/delays. Signed-grid scores are a
hypothesis prompted by Appendix B atan2, not verified original training labels.
"""
from pathlib import Path
import datetime,json,sys,time
import numpy as np
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.locata import load_recording,angular_error

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'vendor/phasecoder'))


def main():
    out=Path('results/metrics/phasecoder_locata_contract_dev')
    if out.exists():raise FileExistsError('Preserve prior diagnostic')
    out.mkdir(parents=True)
    folders=json.loads(Path('results/metrics/phasecoder_locata/dev/protocol_lock.json').read_text())['cohort']
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status='posthoc_development_only_contract_diagnostic',
        reason='Unchanged original code returned no-source on most active frames and near-opposite directions on remaining task1 frames',
        shared_gain='One scalar per whole recording: 0.9 / peak(abs(first8 native selected channels after shared resampling)); no per-channel gain',
        grid_hypothesis='37 bins from -180 to +180 inclusive, suggested by Appendix B atan2 output range, but unverified training label bounds',
        restrictions='Not a tuned baseline, no eval-set rerun, no claim signed grid or gain is original training protocol',
        runner_sha256=digest(__file__),cohort=folders)
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    model,leaves=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    rows=[];costs=[]
    for folder in map(Path,folders):
        start=time.perf_counter();windows,xyz,records,meta=load_recording(folder,list(range(8)))
        peak=float(np.max(np.abs(windows)));gain=.9/peak if peak else 1.
        batch_audio=windows*gain;mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz);heads=[[],[],[],[]]
        for first in range(0,len(batch_audio),8):
            x=batch_audio[first:first+8];n=len(x)
            if n<8:x=np.pad(x,((0,8-n),(0,0),(0,0)))
            features=utils.get_mag_phase_features(x)
            preds=[np.asarray(v)[:n] for v in checkpoint_utils.eval_step(model,features,mic)]
            for i,v in enumerate(preds):heads[i].extend(v)
        arrays=dict(zip(['azimuth','distance','elevation','embeddings'],map(np.asarray,heads)))
        task,rec=folder.parents[1].name,folder.parent.name;name=f'{task}_{rec}'
        np.savez_compressed(out/(name+'.npz'),**arrays)
        raw=read_jsonl(Path('results/metrics/phasecoder_locata/dev')/(name+'.jsonl'))
        for i,r in enumerate(records):
            active=[s for s in r['sources'] if s['activity_fraction']>=.5]
            for mode,pred in [('original_gain',raw[i]['azimuth_bin']),('shared_peak_gain',int(arrays['azimuth'][i].argmax()))]:
                for grid,minimum in [('readme_0_360',0),('signed_grid_hypothesis',-180)]:
                    angle=None if pred==37 else minimum+10*pred
                    error=min([float(angular_error(angle,s['azimuth_degrees'])) for s in active],default=None) if angle is not None else None
                    rows.append(dict(recording=f'dev/{task}/{rec}',frame=i,task=task,mode=mode,grid=grid,
                        active_source_count=len(active),peak=peak,gain=gain if mode=='shared_peak_gain' else 1.,
                        predicted_bin=pred,abstention=angle is None,nearest_error=error,
                        correct=error is not None and error<=10,posthoc=True,split='dev'))
        costs.append(dict(recording=f'dev/{task}/{rec}',seconds=time.perf_counter()-start,gain=gain,peak=peak))
    write_jsonl(out/'frame_scores.jsonl',rows)
    (out/'provenance.json').write_text(json.dumps(dict(loaded_leaves=leaves,costs=costs,
        stage='completed_posthoc_dev_only_diagnostic',plan_sha256=digest(out/'plan.json')),indent=2))
    print(json.dumps(dict(records=len(rows),recordings=len(costs))))


if __name__=='__main__':main()
