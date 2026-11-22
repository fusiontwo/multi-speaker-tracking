"""Frozen evaluation for completed 150-epoch local Beyond DER reconstructions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train import select_recording
from evaluation.io import digest, load_audio, read_jsonl, write_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction

PLAN = Path('configs/beyond_der_local_evaluation.json')
ROOT = Path('results/metrics/beyond_der_local')


def freeze():
    plan = dict(scope='Locally trained paper-based architecture/objectives; original 80 kh pretraining absent',
        original_paper_reproduction=False, seed=2026, epochs=150, checkpoint_average=10,
        profiles=['baseline','hybrid_alpha1','hybrid_alpha2'],
        train_datasets=['mcorec','notsofar'], train_sessions=128, validation_sessions=61,
        checkpoint_selection='pooled no-collar overlap-included dev DER with estimated first-stop counts',
        cohorts=[dict(dataset='notsofar',split='test',sessions=129,scope='held-out local dataset split'),
                 dict(dataset='libricss',split='test',sessions=54,scope='cross-dataset transfer; previously inspected by other methods')],
        thresholds=dict(activity=.5,existence=.5,utterance_miss=.05,recovered_activity=.5),
        recording_selection='largest actual channel count, then lexical ID, one device per session',
        frontend='unchanged train frontend; mono arithmetic downmix only for diarization',
        inference='whole original recording, no ground-truth crop, count or speaker ID',
        scoring='session-global maximum-overlap mapping; JER has separate IoU optimum',
        counting='report first-stop estimate separately from number of nonempty hypothesis streams',
        comparison='same architecture, dataset, seed and optimizer; hybrid alpha2 warm-starts alpha1 as prescribed',
        recovery_scope='post-hoc activity coverage, separately GT-matched system identities; not ASR recovery or a deployable selector',
        confidence_intervals='2000 paired cluster resamples: NOTSOFAR meeting; LibriCSS parent session',
        test_threshold_tuning=False, manifest_sha256=digest('results/manifests/sessions.jsonl'),
        evaluation_protocol_sha256=digest('configs/evaluation.json'))
    if PLAN.exists():
        if json.loads(PLAN.read_text()) != plan:
            raise ValueError('Existing evaluation protocol differs')
    else:
        PLAN.write_text(json.dumps(plan, indent=2)+'\n')
    print('Frozen local training evaluation: '+str(PLAN))


def evaluate(args):
    plan_path = Path(getattr(args,'plan',PLAN))
    plan = json.loads(plan_path.read_text())
    if args.profile not in plan['profiles']:
        raise ValueError('Unregistered profile')
    if digest(args.manifest) != plan['manifest_sha256']:
        raise ValueError('Dataset manifest changed after protocol freeze')
    torch.set_num_threads(4)
    torch.manual_seed(plan['seed'])
    model, frontend, ck = load_checkpoint(args.checkpoint, args.device)
    if len(ck.get('averaging', [])) != 10:
        raise ValueError('Require the ten validation-ranked checkpoints, not an arbitrary epoch')
    training = Path(args.training)
    completion = json.loads((training/'completion.json').read_text())
    if completion['epochs'] != 150 or completion['status'] != 'completed_150_epoch_local_training':
        raise ValueError('All 150 epochs must finish before evaluation')
    settings = ck['training_settings']
    expected = {'baseline':('baseline','duration',1.), 'hybrid_alpha1':('hybrid','speaker',1.),
                'hybrid_alpha2':('hybrid','speaker',2.), 'eda_baseline':('baseline','duration',1.),
                'gated_duration':('gated','duration',1.), 'hybrid_duration':('hybrid','duration',1.)}[args.profile]
    if (settings['objective'],settings['reduction'],settings['alpha']) != expected:
        raise ValueError('Checkpoint/profile mismatch')
    if model.config.attractor != ('eda' if args.profile=='eda_baseline' else 'ta'):
        raise ValueError('Incompatible trained attractor')
    sessions = read_jsonl(args.manifest)
    checksum = digest(args.checkpoint)
    generator = torch.Generator().manual_seed(plan['seed'])
    train_groups = set(ck['training_provenance']['train_groups'])
    dev_groups = set(ck['training_provenance']['dev_groups'])
    for cohort in plan['cohorts']:
        subset = [s for s in sessions if s['dataset']==cohort['dataset'] and s['split']==cohort['split']]
        if len(subset) != cohort['sessions'] or any(s['leakage_group'] in train_groups|dev_groups for s in subset):
            raise ValueError('Evaluation cardinality or train/dev leakage violation')
        out = ROOT/args.profile/cohort['dataset']
        out.mkdir(parents=True, exist_ok=True)
        run_protocol = dict(profile=args.profile, checkpoint_sha256=checksum, plan_sha256=digest(plan_path),
            training_completion_sha256=digest(training/'completion.json'), script_sha256=digest(__file__))
        if (out/'completion.json').is_file():
            previous = json.loads((out/'protocol.json').read_text())
            receipt = json.loads((out/'completion.json').read_text())
            if previous['script_sha256'] != run_protocol['script_sha256']:
                known_sources = ['20261121T071158.680218Z', '20261121T175727.390637Z']
                archive = Path('results/logs/source_snapshots')
                if not any(digest(archive/stamp/'experiments/beyond_der_local.py') == previous['script_sha256']
                           for stamp in known_sources):
                    raise ValueError('Unknown historical evaluation worker')
            if previous != dict(run_protocol,script_sha256=previous['script_sha256']):
                raise ValueError('Completed predictions came from a different evaluation')
            if receipt['sessions'] != len(subset) or receipt['status'] != 'completed_local_trained_full_cohort':
                raise ValueError('Incomplete cohort receipt')
            for key in ('predictions','metrics','utterances'):
                if digest(out/(key+'.jsonl')) != receipt[key+'_sha256']:
                    raise ValueError('Completed evaluation output changed: ' + key)
            continue
        if (out/'protocol.json').exists():
            if json.loads((out/'protocol.json').read_text()) != run_protocol:
                raise ValueError('Refuse to mix different inference runs')
        else:
            (out/'protocol.json').write_text(json.dumps(run_protocol, indent=2))
        predictions = read_jsonl(out/'predictions.jsonl') if (out/'predictions.jsonl').exists() else []
        done = {r['session'] for r in predictions}
        if len(done) != len(predictions) or not done <= {s['session'] for s in subset}:
            raise ValueError('Duplicate or unknown resumed predictions')
        for session in subset:
            if session['session'] in done:
                continue
            recording = select_recording(session)
            processes = subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],
                text=True,capture_output=True,check=True).stdout
            other_pids = [int(line.strip()) for line in processes.splitlines() if line.strip().isdigit() and int(line.strip()) != os.getpid()]
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            waveform, rate = load_audio(recording)
            x = features(waveform, rate, frontend).to(args.device)
            with torch.inference_mode():
                if args.profile=='eda_baseline':
                    identity=f"{plan['seed']}|{session['dataset']}|{session['session']}".encode()
                    generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(identity).digest()[:8],'little'))
                result = model(x[None], generator=generator)
                count, segments = decode_segments(result, len(waveform)/rate, frontend.frame_shift/1000,
                    plan['thresholds']['activity'], plan['thresholds']['existence'])
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            elapsed = time.perf_counter()-begin
            prediction = dict(dataset=session['dataset'],session=session['session'],recording=recording['recording'],
                baseline='beyond_der_ta_local_'+args.profile, status='completed',
                run_id=args.profile+'_'+checksum[:12], checkpoint_sha256=checksum,
                experiment_profile='local_supplemental', original_paper_reproduction=False,
                estimated_count=count, existence_probabilities=result['existence_logits'][0].sigmoid().cpu().tolist(),
                segments=segments, runtime_seconds=elapsed, audio_seconds=len(waveform)/rate,
                rtf=elapsed/(len(waveform)/rate), flops=None,
                peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else None,
                other_gpu_compute_pids=other_pids, uncontended_gpu_measurement=not other_pids,
                cost_scope='audio read + frontend + forward + threshold decoding; model load/scoring/output write excluded',
                conditioning='No reference count, activity, identity or DOA',protocol_sha256=digest(out/'protocol.json'))
            predictions.append(prediction)
            temp_predictions = out/'predictions.jsonl.tmp'
            write_jsonl(temp_predictions, predictions)
            temp_predictions.replace(out/'predictions.jsonl')
            print(json.dumps(dict(profile=args.profile,dataset=session['dataset'],session=session['session'],
                                  completed=len(predictions),total=len(subset),estimated_count=count)), flush=True)
        if len(predictions) != len(subset):
            raise ValueError('Incomplete cohort')
        by_session = {s['session']:s for s in subset}
        metrics, utterances = [], []
        for pred in predictions:
            session = by_session[pred['session']]
            metric = diarization(session['utterances'],pred['segments'],session['uem'],0.,False)
            metric.update(dataset=session['dataset'],session=session['session'],leakage_group=session['leakage_group'],
                profile=args.profile, estimated_count=pred['estimated_count'],
                first_stop_count_error=pred['estimated_count']-metric['reference_count'],
                first_stop_count_absolute_error=abs(pred['estimated_count']-metric['reference_count']),
                runtime_seconds=pred['runtime_seconds'],audio_seconds=pred['audio_seconds'],
                peak_gpu_allocated_bytes=pred['peak_gpu_allocated_bytes'],uncontended_gpu_measurement=pred['uncontended_gpu_measurement'])
            metrics.append(metric)
            rows = attach_prediction(session,pred['recording'],pred['baseline'],pred['segments'],metric,
                                     plan['thresholds']['utterance_miss'])
            for row in rows:
                row.update(profile=args.profile, prediction_provenance=run_protocol, runtime=pred['runtime_seconds'],
                    runtime_scope='Whole-recording cost; not additive over utterances',
                    channel_subset=list(range(select_recording(session)['channels'])),
                    channel_handling='arithmetic mean for mono diarizer; no spatial feature claim')
            utterances.extend(rows)
        write_jsonl(out/'metrics.jsonl', metrics)
        write_jsonl(out/'utterances.jsonl', utterances)
        (out/'completion.json').write_text(json.dumps(dict(status='completed_local_trained_full_cohort',
            sessions=len(predictions),utterances=len(utterances),predictions_sha256=digest(out/'predictions.jsonl'),
            metrics_sha256=digest(out/'metrics.jsonl'),utterances_sha256=digest(out/'utterances.jsonl'),
            original_paper_reproduction=False), indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('freeze')
    p = sub.add_parser('evaluate')
    p.add_argument('--plan',default=str(PLAN))
    p.add_argument('--profile',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--training',required=True)
    p.add_argument('--manifest',default='results/manifests/sessions.jsonl')
    p.add_argument('--device',default='cuda')
    args = parser.parse_args()
    if args.command == 'freeze':
        freeze()
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
