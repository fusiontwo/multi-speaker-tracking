"""Actual learned-embedding diagnostic using published NOMINAL NOTSOFAR geometry.

The official geometry function explicitly leaves a TODO. Never call its output
surveyed/calibrated coordinates, and never manufacture source-location labels.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import importlib.util
import json
import subprocess
import sys
import time
import numpy as np
from evaluation.io import read_jsonl,write_jsonl,load_audio,digest
from evaluation.intervals import by_speaker,activity_segments,intersect,duration
from evaluation.spatial import spectrum
from experiments.spatial_probe import norm,descriptors

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/phasecoder'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/phasecoder_probe.json')
    parser.add_argument('--output',default='results/metrics/phasecoder_probe')
    args=parser.parse_args()
    import jax
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    cfgpath=ROOT/args.config;cfg=json.loads(cfgpath.read_text())
    split=cfg.get('split','dev')
    if split not in ('dev','test'):raise ValueError('Evaluation must use dev or test')
    geometry_path=ROOT/'vendor/notsofar_challenge/utils/mic_array_model.py'
    spec=importlib.util.spec_from_file_location('original_notsofar_geometry',geometry_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    xyz=module.multichannel_mic_pos_xyz_cm()/100.
    geom=dict(source='https://github.com/microsoft/NOTSOFAR1-Challenge/blob/main/utils/mic_array_model.py',
        source_sha256=digest(geometry_path),source_commit=subprocess.check_output(['git','-C',str(geometry_path.parents[1]),'rev-parse','HEAD'],text=True).strip(),
        positions_m=xyz.tolist(),status='official_nominal_geometry_with_unresolved_TODO_not_surveyed',
        source_caveat='TODO: finalize these numbers',ordered_by='official function docstring: order matches wav files; devices.json order retained',
        doa_ground_truth=None)
    out=ROOT/args.output
    if (out/'provenance.json').exists():
        raise FileExistsError('Completed result exists; use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2))
    (out/'geometry.json').write_text(json.dumps(geom,indent=2))
    model,leaves=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
    sessions=[s for s in read_jsonl(ROOT/'results/manifests/sessions.jsonl')
              if s['dataset']=='notsofar' and s['split']==split and s['utterances']
              and any(r['channels']==7 for r in s['recordings'])][:cfg['max_sessions']]
    (out/'cohort.json').write_text(json.dumps(dict(split=split,sessions=[s['session'] for s in sessions],
        selection='Every annotated session with a complete seven-channel device, in manifest order, limited only by explicit max_sessions',
        recording_selection='First complete seven-channel device in manifest order',
        manifest_sha256=digest(ROOT/'results/manifests/sessions.jsonl')),indent=2))
    rows=[];costs=[]
    for si,s in enumerate(sessions):
        rec=next(r for r in s['recordings'] if r['channels']==7);half=rec['duration']/2
        active=activity_segments(by_speaker(s['utterances']));samples=[];examples=[];start_time=time.perf_counter()
        for u in sorted(s['utterances'],key=lambda u:u['start']):
            if u.get('annotation_kind')=='nonlexical' or u['end']-u['start']<cfg['min_utterance_seconds']:continue
            start=u['start'];end=min(u['end'],start+cfg['max_audio_seconds'])
            if end>rec['duration']:continue
            ov=sum(duration(intersect([[start,end]],[[a,b]])) for a,b,sp in active if len(sp)>1)/(end-start)
            role='enroll' if u['end']<=half and ov<=1e-9 else ('probe' if u['start']>=half else 'exclude')
            if role=='exclude':continue
            audio,sr=load_audio(rec,start,end)
            if sr!=16000:raise ValueError('No implicit sample-rate conversion')
            # Retain only complete official250ms inputs. Every comparator uses
            # the identical retained samples; the last partial snippet is not padded.
            chunks=len(audio)//4000;audio=audio[:chunks*4000]
            if not chunks:raise ValueError('Too short for model')
            begin=len(samples);samples.extend(audio.reshape(chunks,4000,7))
            raw=descriptors(spectrum(audio,sr,512,128),tuple(range(7)),0)
            examples.append(dict(utterance=u,role=role,overlap_ratio=ov,begin=begin,end=len(samples),
                source_start_sample=round(start*sr),source_samples=len(audio),raw=raw))
        embeddings=[];heads=[[],[],[]];model_seconds=0.;feature_seconds=0.
        for i in range(0,len(samples),cfg['batch_size']):
            batch=np.stack(samples[i:i+cfg['batch_size']]);n=len(batch)
            # Padded batch items are independent and discarded. Audio of real
            # snippets is not padded, resampled, shuffled, shifted or downmixed.
            if n<cfg['batch_size']:batch=np.pad(batch,((0,cfg['batch_size']-n),(0,0),(0,0)))
            t=time.perf_counter();feat=utils.get_mag_phase_features(batch);feat.block_until_ready();feature_seconds+=time.perf_counter()-t
            t=time.perf_counter();output=[np.asarray(x)[:n] for x in checkpoint_utils.eval_step(model,feat,mic)];model_seconds+=time.perf_counter()-t
            embeddings.extend(output[3])
            for k in range(3):heads[k].extend(output[k])
        embeddings=np.asarray(embeddings)
        if not np.isfinite(embeddings).all():raise RuntimeError('Nonfinite learned embeddings')
        prototypes=defaultdict(list);probes=[]
        for ex in examples:
            # This pooling/classifier is a supplemental diagnostic, not the
            # localization head's original task. No supervised model training.
            desc=dict(ex['raw'],PhaseCoder=norm(embeddings[ex['begin']:ex['end']].mean(0)))
            if ex['role']=='enroll':
                for feature,v in desc.items():prototypes[(feature,ex['utterance']['speaker'])].append(v)
            else:probes.append((ex,desc))
        means={k:norm(np.mean(v,0)) for k,v in prototypes.items()}
        for ex,desc in probes:
            u=ex['utterance']
            for feature,v in desc.items():
                candidates={speaker:float(v@mean) for (f,speaker),mean in means.items() if f==feature}
                best=max(candidates,key=candidates.get) if candidates else None
                rows.append(dict(dataset='notsofar',session=s['session'],leakage_group=s['leakage_group'],split=split,
                    recording=rec['recording'],utterance_id=u['utterance_id'],speaker=u['speaker'],feature=feature,
                    predicted_speaker=best,correct=best==u['speaker'],score=candidates.get(best),enrolled=u['speaker'] in candidates,
                    overlap_ratio=ex['overlap_ratio'],oracle_enrollment=True,channels=7,channel_subset=list(range(7)),
                    source_start_sample=ex['source_start_sample'],source_samples=ex['source_samples'],
                    geometry_status=geom['status'],localization_accuracy=None,protocol_sha256=digest(cfgpath)))
        np.savez_compressed(out/f'session_{si:02d}.npz',embeddings=embeddings,
            azimuth=np.asarray(heads[0]),distance=np.asarray(heads[1]),elevation=np.asarray(heads[2]))
        metadata=[dict({k:v for k,v in e.items() if k!='raw'}) for e in examples]
        (out/f'session_{si:02d}.json').write_text(json.dumps(dict(dataset=s['dataset'],session=s['session'],recording=rec,examples=metadata),indent=2))
        costs.append(dict(session=s['session'],snippets=len(samples),probe_utterances=len(probes),
            model_seconds=model_seconds,feature_seconds=feature_seconds,wall_seconds=time.perf_counter()-start_time,
            cost_scope='Includes initial JIT compilation on first shape; not end-to-end task RTF',devices=[str(d) for d in jax.devices()]))
        write_jsonl(out/'predictions.jsonl',rows);write_jsonl(out/'costs.jsonl',costs)
        print(json.dumps(costs[-1]),flush=True)
    (out/'provenance.json').write_text(json.dumps(dict(status='completed_nominal_geometry_cross_task_identity_probe',
        checkpoint_leaves=leaves,checkpoint_tree_sha256=json.loads((ROOT/'results/logs/phasecoder_smoke.json').read_text())['checkpoint_tree_sha256'],
        protocol_sha256=digest(cfgpath),geometry=geom,seed=2026,original_localization_task=False,
        split=split,session_count=len(sessions),prediction_rows=len(rows),
        enrollment='GT first-half solo speech within each evaluation session; diagnostic oracle information, not deployable speaker discovery'),indent=2))


if __name__=='__main__':main()
