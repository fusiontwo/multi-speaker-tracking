"""Run the existing qualified NSD component on every fixed LibriCSS recording.

This is the released SC checkpoint's NSD branch, not the unavailable independent
RTM/MCA model. No reference activity/count/identity is supplied to inference.
"""
from pathlib import Path
import argparse, datetime, json, os, subprocess, time
from evaluation.io import digest, read_jsonl, write_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['dev','test'], required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int, required=True)
    p.add_argument('--output', default='results/metrics/nsd_full_cohort')
    a = p.parse_args()
    initial = Path('results/metrics')/f'espnet_libricss_sc_{a.split}'
    plan = json.loads((initial/'input_plan.json').read_text())
    if not 0 <= a.start < a.stop <= len(plan):
        raise ValueError('Invalid execution batch; whole-cohort plan stays fixed')
    root = Path(a.output)/a.split; root.mkdir(parents=True, exist_ok=True)
    lock_path = root/'protocol_lock.json'
    immutable = dict(split=a.split, cohort=plan, seed=2026,
        initial_plan_sha256=digest(initial/'input_plan.json'),
        frontend_shift_ms=10, channel=0,
        window_frames=800, hop_frames=100, threshold=.5,
        source_hashes={s:digest(s) for s in ['baselines/mca_dcf_ds/session_nsd.py',
            'baselines/mca_dcf_ds/kaldi_features.py','baselines/mca_dcf_ds/run.py',__file__]},
        evaluation_protocol_sha256=digest('configs/evaluation.json'),
        conditioning='Estimated original SC activity and discovered identities only',
        scope='Qualified unchanged author-components adapter; SC checkpoint NSD branch is not verified independent RTM or MCA; four active identity slots/window and real training-bank padding; inherited IDs cannot discover a new speaker',
        selection='All original6dev/54test recordings, execution batches only; no outcome selection',
        untouched_holdout=False,
        prior_inspection='SC/spatial test outputs already inspected. Existing NSD thresholds/adapter frozen before this extension; no new tuning.')
    if lock_path.exists():
        old=json.loads(lock_path.read_text()); old.pop('created_utc')
        if old != immutable:raise ValueError('Frozen source/protocol changed')
    else:
        lock_path.write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**immutable),indent=2))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for i in range(a.start,a.stop):
        item=plan[i];out=root/f'{i:03d}';out.mkdir(exist_ok=False)
        commands=[];begin=time.perf_counter()
        def run(command):
            commands.append(command);(out/'commands.json').write_text(json.dumps(commands,indent=2))
            with (out/f'command_{len(commands):02d}.log').open('w') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        run(['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features',
            '--dataset',item['dataset'],'--session',item['session'],'--recording',item['recording'],
            '--prior',str(initial/f'{i:03d}/prior.json'),'--output',str(out/'frontend'),
            '--fbank-frame-shift-ms','10','--seed','2026'])
        run(['.venv/bin/python','-m','baselines.mca_dcf_ds.session_nsd',
            '--frontend',str(out/'frontend'),'--output',str(out/'nsd'),'--seed','2026'])
        record=dict(index=i,split=a.split,session=item['session'],seconds=time.perf_counter()-begin,
            audio_seconds=item['duration'],status='completed_qualified_component',
            prediction_sha256=digest(out/'nsd/predictions.jsonl'))
        (out/'run.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
    complete=[]
    for i in range(len(plan)):
        path=root/f'{i:03d}/run.json'
        if path.exists():complete.append(json.loads(path.read_text()))
    (root/'progress.json').write_text(json.dumps(dict(expected=len(plan),completed=len(complete),indices=[r['index'] for r in complete]),indent=2))
    if len(complete)==len(plan):
        predictions=[]
        for r in complete:
            path=root/f"{r['index']:03d}/nsd/predictions.jsonl"
            if digest(path)!=r['prediction_sha256']:raise ValueError('Changed completed prediction')
            predictions.extend(read_jsonl(path))
        write_jsonl(root/'predictions.jsonl',predictions)
        with (root/'evaluation.log').open('w') as log:
            subprocess.run(['.venv/bin/python','-m','evaluation.run','--predictions',str(root/'predictions.jsonl'),
                '--output',str(root/'evaluation')],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        (root/'completion.json').write_text(json.dumps(dict(status='completed_all_qualified_component_recordings',
            recordings=len(plan),prediction_sha256=digest(root/'predictions.jsonl'),protocol_sha256=digest(lock_path)),indent=2))


if __name__=='__main__':main()
