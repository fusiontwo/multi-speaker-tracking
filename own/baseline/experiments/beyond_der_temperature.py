"""Actual development inference, development-only fitting and held-out scoring."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from evaluation.existence_calibration import apply_temperature, first_stop, fit_temperature, rank_targets, scores
from evaluation.io import digest, read_jsonl, write_jsonl

CONFIG = Path('configs/beyond_der_temperature.json')
MANIFEST = Path('results/manifests/sessions.jsonl')
ROOT = Path('results/metrics/beyond_der_temperature')


def checkpoint(profile):
    return Path('checkpoints')/('beyond_der_local_'+profile)/'averaged.pt'


def development(args):
    import torch
    from baselines.beyond_der.data import features
    from baselines.beyond_der.run import load_checkpoint
    from baselines.beyond_der.train import select_recording
    from evaluation.io import load_audio

    cfg = json.loads(CONFIG.read_text())
    sessions = [s for s in read_jsonl(MANIFEST) if s['split']=='dev' and s['dataset'] in cfg['development_datasets']]
    assert len(sessions)==cfg['development_recordings']
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    sources = {str(p):digest(p) for p in [CONFIG, MANIFEST, Path(__file__),
        Path('evaluation/existence_calibration.py'), Path('baselines/beyond_der/model.py'),
        Path('baselines/beyond_der/data.py'), *[checkpoint(p) for p in cfg['profiles']]]}
    protocol = dict(config=cfg, source_hashes=sources, split='dev',
        sessions=[dict(dataset=s['dataset'], session=s['session'], leakage_group=s['leakage_group']) for s in sessions],
        test_data_read=False, original_paper_reproduction=False,
        timings='Shared audio/frontend measured once; model calls synchronized separately. No efficiency ranking across original baselines.')
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    torch.set_num_threads(4); torch.manual_seed(cfg['seed'])
    generator = torch.Generator().manual_seed(cfg['seed'])
    loaded = {p:load_checkpoint(str(checkpoint(p)), args.device) for p in cfg['profiles']}
    feature_cfg = loaded[cfg['profiles'][0]][1]
    for model, frontend, ck in loaded.values():
        assert asdict(frontend)==asdict(feature_cfg) and len(ck['averaging'])==10
        assert {s['leakage_group'] for s in sessions}==set(ck['training_provenance']['dev_groups'])
        assert not {s['leakage_group'] for s in sessions}&set(ck['training_provenance']['train_groups'])
        model.eval()
    rows = []
    for index, session in enumerate(sessions):
        recording = select_recording(session)
        start=time.perf_counter()
        waveform, rate=load_audio(recording)
        x=features(waveform,rate,feature_cfg).to(args.device)
        if args.device.startswith('cuda'): torch.cuda.synchronize()
        frontend_seconds=time.perf_counter()-start
        # Reference annotation is used only below to label saved predictions.
        predictions = []
        for profile, (model, _, _) in loaded.items():
            if args.device.startswith('cuda'):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with torch.inference_mode():
                result=model(x[None],generator=generator)
                z=result['existence_logits'][0].float().cpu().numpy()
                probability=result['existence_logits'][0].sigmoid().float().cpu().numpy()
            if args.device.startswith('cuda'): torch.cuda.synchronize()
            predictions.append(dict(profile=profile, logits=z.tolist(), probabilities=probability.tolist(),
                model_seconds=time.perf_counter()-start,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None))
            del result
        count=len({str(u['speaker']) for u in session['utterances']})
        rank_targets([count])
        for prediction in predictions:
            prediction.update(dataset=session['dataset'],session=session['session'],leakage_group=session['leakage_group'],
                recording=recording['recording'],reference_count=count,audio_seconds=len(waveform)/rate,
                shared_frontend_seconds=frontend_seconds,split='dev',ground_truth_supplied_to_model=False)
            rows.append(prediction)
        write_jsonl(out/'predictions.jsonl',rows)
        print(json.dumps(dict(stage='development',completed=index+1,total=len(sessions))),flush=True)
    (out/'completion.json').write_text(json.dumps(dict(status='completed_development_inference',
        recordings=len(sessions),model_recording_predictions=len(rows),
        predictions_sha256=digest(out/'predictions.jsonl'),protocol_sha256=digest(out/'protocol.json')),
        indent=2)+'\n')


def fit(args):
    root=Path(args.output); cfg=json.loads(CONFIG.read_text())
    complete=json.loads((root/'completion.json').read_text())
    assert complete['status']=='completed_development_inference'
    assert digest(root/'predictions.jsonl')==complete['predictions_sha256']
    protocol=json.loads((root/'protocol.json').read_text())
    assert protocol['source_hashes'][str(CONFIG)]==digest(CONFIG)
    rows=read_jsonl(root/'predictions.jsonl')
    assert all(r['split']=='dev' and not r['ground_truth_supplied_to_model'] for r in rows)
    profiles={}
    for profile in cfg['profiles']:
        chosen=[r for r in rows if r['profile']==profile]
        assert len(chosen)==cfg['development_recordings']
        profiles[profile]=fit_temperature([r['probabilities'] for r in chosen],
            [r['reference_count'] for r in chosen],cfg['probability_clip'],tuple(cfg['temperature_bounds']))
    target=root/'calibration.json'
    if target.exists(): raise FileExistsError(target)
    target.write_text(json.dumps(dict(profiles=profiles,fit_split='dev',test_data_read=False,
        source_hashes={str(p):digest(p) for p in [CONFIG,root/'predictions.jsonl',root/'protocol.json',Path('evaluation/existence_calibration.py')]},
        target=cfg['target'],test_policy=cfg['test_policy']),indent=2)+'\n')
    print(json.dumps(profiles,indent=2))


def evaluate(args):
    root=Path(args.output); cfg=json.loads(CONFIG.read_text())
    fitted=json.loads((root/'calibration.json').read_text())
    assert fitted['fit_split']=='dev' and fitted['test_data_read'] is False
    for path,expected in fitted['source_hashes'].items(): assert digest(path)==expected,path
    development_rows=read_jsonl(root/'predictions.jsonl')
    forbidden={r['leakage_group'] for r in development_rows}
    sources={str(root/'calibration.json'):digest(root/'calibration.json')}
    records=[];summaries=[];reliability=[]
    for dataset,expected_count in cfg['evaluation_cohorts'].items():
        for profile in cfg['profiles']:
            folder=Path('results/metrics/beyond_der_local')/profile/dataset
            complete=json.loads((folder/'completion.json').read_text())
            for name in ['predictions','metrics']:
                path=folder/(name+'.jsonl'); assert digest(path)==complete[name+'_sha256']
                sources[str(path)]=digest(path)
            prediction=read_jsonl(folder/'predictions.jsonl'); metrics={r['session']:r for r in read_jsonl(folder/'metrics.jsonl')}
            assert len(prediction)==len(metrics)==expected_count
            assert not forbidden&{r['leakage_group'] for r in metrics.values()}
            p=np.array([r['existence_probabilities'] for r in prediction]); count=np.array([metrics[r['session']]['reference_count'] for r in prediction])
            q=apply_temperature(p,fitted['profiles'][profile]); truth=rank_targets(count)
            assert np.array_equal(first_stop(p),first_stop(q))
            assert first_stop(p).tolist()==[r['estimated_count'] for r in prediction]
            clusters=[metrics[r['session']]['leakage_group'] for r in prediction]; groups=sorted(set(clusters))
            before=scores(p,count); after=scores(q,count)
            per_recording_delta=((q-truth)**2-(p-truth)**2).mean(axis=1)
            sums=np.array([sum(per_recording_delta[i] for i,g in enumerate(clusters) if g==cluster) for cluster in groups])
            sizes=np.array([clusters.count(cluster) for cluster in groups])
            rng=np.random.default_rng(cfg['seed']); draws=rng.integers(0,len(groups),(cfg['cluster_bootstrap_samples'],len(groups)))
            delta=sums[draws].sum(1)/sizes[draws].sum(1)
            for name,result in [('uncalibrated',before),('dev_temperature',after)]:
                for b in result.pop('reliability'): reliability.append(dict(dataset=dataset,profile=profile,calibration=name,**b))
            summaries.append(dict(dataset=dataset,profile=profile,recordings=len(p),independent_parent_clusters=len(groups),
                temperature=fitted['profiles'][profile]['temperature'],before=before,after=after,
                Brier_delta=float(per_recording_delta.mean()),Brier_delta_cluster_CI95=np.quantile(delta,[.025,.975]).tolist(),
                first_stop_counts_changed=0,all_weights_and_activity_predictions_unchanged=True))
            for i,r in enumerate(prediction):
                records.append(dict(dataset=dataset,profile=profile,session=r['session'],leakage_group=clusters[i],
                    split='test',reference_count=int(count[i]),raw_probabilities=p[i].tolist(),calibrated_probabilities=q[i].tolist(),
                    targets=truth[i].astype(int).tolist(),estimated_count=int(first_stop(p[i:i+1])[0]),
                    Brier_delta=float(per_recording_delta[i]),utterance_recovery_confidence=None))
    target=root/'evaluation';target.mkdir(exist_ok=False)
    write_jsonl(target/'per_recording.jsonl',records);write_jsonl(target/'reliability.jsonl',reliability)
    summary=dict(status='completed_development_fitted_existence_calibration',summary=summaries,
        source_hashes=sources,config_sha256=digest(CONFIG),generator_sha256=digest(__file__),
        reference_target=cfg['target'],test_policy=cfg['test_policy'],original_paper_reproduction=False,
        false_recovery_calibration_completed=False,seven_baseline_completion=False,
        uncertainty='Paired whole-parent bootstrap, all nine correlated queries kept together; one trained seed.',
        limitations=['Count-rank targets do not certify speaker identity, recovered speech, ASR or acoustic hallucination.',
            'Local checkpoints lack original pretraining; positive temperature does not change activity/count decisions.',
            'Previous uncalibrated Test results were inspected; policy is exploratory, fitted on Dev only.',
            'All nine ordered ranks include the ninth stop query; finite logits use the predeclared 1e-6 clipping.'])
    (target/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summaries,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['development','fit','evaluate'])
    p.add_argument('--output',default=str(ROOT));p.add_argument('--device',default='cuda')
    args=p.parse_args();globals()[args.stage](args)


if __name__=='__main__': main()
