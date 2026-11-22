"""Original trained PhaseCoder on LOCATA task1/2, with explicit protocol gaps."""
from pathlib import Path
import argparse, datetime, hashlib, json, sys, time
import numpy as np
from evaluation.io import digest, write_jsonl
from evaluation.locata import load_recording

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/phasecoder'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',default='data_external/locata')
    parser.add_argument('--output',default='results/metrics/phasecoder_locata')
    parser.add_argument('--config',default='configs/phasecoder_locata.json')
    parser.add_argument('--split',choices=['dev','eval'],required=True)
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
    out=Path(args.output)/args.split
    if out.exists():raise FileExistsError('Use a new result directory; preserve previous outputs')
    out.mkdir(parents=True)
    acquisition=json.loads((Path(args.data)/'acquisition.json').read_text())
    acquired=next(x for x in acquisition if x['split']==args.split)
    if not acquired['members']:raise ValueError('Download with member integrity validation first')
    folders=sorted({Path(x['path']).parent for x in acquired['members'] if x['path'].endswith('audio_array_benchmark2.wav')})
    expected={Path(args.data)/x['name'] for x in json.loads((Path(args.data)/f'{args.split}_archive_listing.json').read_text())
        if x['name'].endswith('/benchmark2/audio_array_benchmark2.wav') and
        ('/task1/' in x['name'] or '/task2/' in x['name'])}
    if {p/'audio_array_benchmark2.wav' for p in folders}!=expected:raise ValueError('Incomplete archive cohort')
    lock=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        config=cfg,config_sha256=digest(args.config),adapter_sha256=digest(ROOT/'evaluation/locata.py'),
        runner_sha256=digest(__file__),cohort=[str(p) for p in folders],
        acquisition_sha256=digest(Path(args.data)/'acquisition.json'),seed=cfg['seed'])
    (out/'protocol_lock.json').write_text(json.dumps(lock,indent=2))
    import jax
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    start=time.perf_counter()
    model,leaves=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    load_seconds=time.perf_counter()-start
    costs=[]
    for ri,folder in enumerate(folders):
        begin=time.perf_counter();windows,xyz,records,meta=load_recording(folder,cfg['channels'])
        io_seconds=time.perf_counter()-begin
        task=folder.parent.parent.name;recording=folder.parent.name
        rid=f'{args.split}/{task}/{recording}/benchmark2'
        mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
        heads=[[],[],[],[]];feature_seconds=0.;model_seconds=0.
        for first in range(0,len(windows),cfg['batch_size']):
            batch=windows[first:first+cfg['batch_size']];n=len(batch)
            if n<cfg['batch_size']:batch=np.pad(batch,((0,cfg['batch_size']-n),(0,0),(0,0)))
            tick=time.perf_counter();features=utils.get_mag_phase_features(batch);features.block_until_ready()
            feature_seconds+=time.perf_counter()-tick
            tick=time.perf_counter();preds=[np.asarray(x)[:n] for x in checkpoint_utils.eval_step(model,features,mic)]
            model_seconds+=time.perf_counter()-tick
            for i,x in enumerate(preds):
                if not np.isfinite(x).all():raise ValueError('nonfinite original model output')
                heads[i].extend(x)
        arrays=dict(zip(['azimuth','distance','elevation','embeddings'],map(np.asarray,heads)))
        filename=f'{task}_{recording}'
        np.savez_compressed(out/(filename+'.npz'),**arrays)
        for i,record in enumerate(records):
            record.update(dataset='LOCATA',split=args.split,task=task,recording=rid,session=rid,
                channel_subset=cfg['channels'],spatial_metadata='measured original global Cartesian coordinates',
                azimuth_bin=int(arrays['azimuth'][i].argmax()),distance_bin=int(arrays['distance'][i].argmax()),
                elevation_bin=int(arrays['elevation'][i].argmax()),
                azimuth_confidence=float(arrays['azimuth'][i].max()),
                no_source_probability=float(arrays['azimuth'][i,-1]))
        write_jsonl(out/(filename+'.jsonl'),records)
        costs.append(dict(recording=rid,frames=len(records),**meta,io_resample_gt_seconds=io_seconds,
            feature_seconds=feature_seconds,model_seconds=model_seconds,
            wall_seconds=time.perf_counter()-begin,FLOPs=None,peak_GPU_memory_bytes=None,
            cost_scope='CPU measured; read-only dataset loading, resampling, label IO, features, model, output saving; first call includes JIT compilation; model load separate'))
        (out/'costs.json').write_text(json.dumps(costs,indent=2))
        print(json.dumps(dict(recording=rid,frames=len(records),wall_seconds=costs[-1]['wall_seconds'])),flush=True)
    h=hashlib.sha256()
    for f in sorted((ROOT/'vendor/phasecoder/checkpoints/v1').rglob('*')):
        if f.is_file():h.update(str(f.relative_to(ROOT/'vendor/phasecoder/checkpoints/v1')).encode());h.update(f.read_bytes())
    result=dict(status='completed_published_checkpoint_explicit_localization_protocol',
        exact_paper_table_reproduction=False,records=len(costs),frames=sum(x['frames'] for x in costs),
        config_sha256=digest(args.config),upstream_commit='7db2e47c4653041d5a526236f6f61e44debf3efa',
        checkpoint_tree_sha256=h.hexdigest(),loaded_checkpoint_leaves=leaves,
        checkpoint_load_seconds=load_seconds,devices=[str(x) for x in jax.devices()],
        limitation=cfg['paper_comparison_limit'])
    (out/'provenance.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
