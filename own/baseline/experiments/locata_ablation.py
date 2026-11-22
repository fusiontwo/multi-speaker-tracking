"""Explicit inference-time channel/MPE ablations, separate from official baseline."""
from pathlib import Path
import datetime,json,sys,time
import numpy as np
from evaluation.locata import load_recording
from evaluation.io import digest,write_jsonl

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/phasecoder'))


def main():
    config=Path('configs/phasecoder_locata_ablation.json');cfg=json.loads(config.read_text())
    out=Path('results/metrics/phasecoder_locata_ablation')
    if out.exists():raise FileExistsError('Preserve previous measurements')
    out.mkdir(parents=True)
    cohort=[]
    for split in ['dev','eval']:
        lock=json.loads((Path('results/metrics/phasecoder_locata')/split/'protocol_lock.json').read_text())
        cohort.extend(lock['cohort'])
    (out/'protocol_lock.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        config=cfg,config_sha256=digest(config),runner_sha256=digest(__file__),adapter_sha256=digest(ROOT/'evaluation/locata.py'),
        cohort=cohort,baseline_protocol_sha256=digest('configs/phasecoder_locata.json')),indent=2))
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    model,leaves=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    costs=[]
    for profile in cfg['profiles']:
        target=out/profile['name'];target.mkdir()
        for folder in map(Path,cohort):
            start=time.perf_counter();windows,xyz,records,meta=load_recording(folder,profile['channels'])
            preprocessing=time.perf_counter()-start
            mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
            if profile['MPE']=='zero':mic=np.zeros_like(mic)
            split=folder.parents[2].name;task=folder.parents[1].name;rec=folder.parent.name
            rid=f'{split}/{task}/{rec}/benchmark2';heads=[[],[],[],[]];feature_time=model_time=0.
            for first in range(0,len(windows),8):
                batch=windows[first:first+8];n=len(batch)
                if n<8:batch=np.pad(batch,((0,8-n),(0,0),(0,0)))
                begin=time.perf_counter();features=utils.get_mag_phase_features(batch);features.block_until_ready();feature_time+=time.perf_counter()-begin
                begin=time.perf_counter();preds=[np.asarray(x)[:n] for x in checkpoint_utils.eval_step(model,features,mic)];model_time+=time.perf_counter()-begin
                for i,x in enumerate(preds):
                    if not np.isfinite(x).all():raise ValueError('nonfinite output')
                    heads[i].extend(x)
            arrays=dict(zip(['azimuth','distance','elevation','embeddings'],map(np.asarray,heads)))
            name=f'{split}_{task}_{rec}'
            np.savez_compressed(target/(name+'.npz'),**arrays)
            for i,r in enumerate(records):
                r.update(dataset='LOCATA',split=split,task=task,recording=rid,session=rid,profile=profile['name'],
                    channel_subset=profile['channels'],ablation_scope=profile['scope'],
                    azimuth_bin=int(arrays['azimuth'][i].argmax()),distance_bin=int(arrays['distance'][i].argmax()),
                    elevation_bin=int(arrays['elevation'][i].argmax()),azimuth_confidence=float(arrays['azimuth'][i].max()),
                    no_source_probability=float(arrays['azimuth'][i,-1]))
            write_jsonl(target/(name+'.jsonl'),records)
            costs.append(dict(profile=profile['name'],recording=rid,**meta,preprocessing_seconds=preprocessing,
                feature_seconds=feature_time,model_seconds=model_time,wall_seconds=time.perf_counter()-start,
                GPU_peak_memory_bytes=None,FLOPs=None))
            (out/'costs.json').write_text(json.dumps(costs,indent=2))
            print(json.dumps(dict(profile=profile['name'],recording=rid,frames=len(records))),flush=True)
    (out/'provenance.json').write_text(json.dumps(dict(status='completed_inference_time_ablations_not_retrained_baselines',
        profiles=len(cfg['profiles']),recordings=len(cohort),loaded_leaves=leaves,
        checkpoint_reference='results/metrics/phasecoder_locata/dev/provenance.json',
        code_sha256=digest(__file__),config_sha256=digest(config)),indent=2))


if __name__=='__main__':main()
