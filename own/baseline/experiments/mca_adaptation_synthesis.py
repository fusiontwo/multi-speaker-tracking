"""Execute full four-hour-per-recording Eq14 synthesis without duplicating raw data."""
from pathlib import Path
import argparse
import datetime
import json
import random
import subprocess
import time

import numpy as np
import soundfile as sf

from evaluation.io import digest, write_jsonl
from baselines.mca_dcf_ds.adaptation_data import (
    SCHEDULER, array_hash, candidates, sample_pool, load_scheduler,
    schedule, read_pool, render, label_statistics)


def run_one(entry, prior_folder, output, config, seed, scheduler):
    begin = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    prior = json.loads((prior_folder/'clean_prior.json').read_text())
    summary = json.loads((prior_folder/'summary.json').read_text())
    if prior['conditioning'] != 'estimated' or any(prior[k] != entry[k] for k in ['dataset','session','recording']):
        raise ValueError('Only matching estimated labels are allowed')
    prior_path = prior_folder/'priors.npz'
    if digest(prior_path) != prior['provenance']['source_sha256']:
        raise ValueError('Prior changed')
    with np.load(prior_path) as data:
        rows = candidates(data['boundaries_samples'], data['clean_activity'], summary['speakers'])
        ambiguous = int(np.diff(data['boundaries_samples'])[data['clean_activity'].sum(0)>1].sum())
    pool, shortages = sample_pool(rows, summary['speakers'], config['segments_per_speaker'], random.Random(seed))
    if len(set(r['speaker_id'] for r in pool)) < 2:
        raise ValueError('Insufficient actual speaker candidates for mixing')
    bank = read_pool(entry['audio_path'], pool, config['sample_rate'], config['channels'])
    for r in pool:
        r['source_array_sha256'] = array_hash(bank[r['segment_id']])
    write_jsonl(output/'candidates.jsonl', rows)
    write_jsonl(output/'selected_segments.jsonl', pool)
    target = config['target_seconds_per_recording']*config['sample_rate']
    total = 0; count = 0; peaks = []; hist = {}; total_bytes = 0
    with (output/'recipes.jsonl').open('w') as recipes, (output/'rendered.jsonl').open('w') as measurements:
        while total < target:
            local_seed = seed+count+1
            recipe = schedule(pool, config['sample_rate'], local_seed, config['target_overlap_ratio'],
                config['silence_probability'], config['silence_duration'], scheduler)
            recipe.update(mixture_id=count, seed=local_seed)
            tick = time.perf_counter()
            audio = render(recipe, bank)
            if not np.isfinite(audio).all():
                raise ValueError('Nonfinite generated audio')
            sha = array_hash(audio)
            if count == 0:
                # Independently replay three partial reads to test exact streaming.
                boundaries = np.linspace(0, len(audio), 4, dtype=int)
                replay = np.concatenate([render(recipe, bank, int(a), int(b)) for a,b in zip(boundaries[:-1],boundaries[1:])])
                if not np.array_equal(audio,replay):
                    raise ValueError('Full and interval synthesis disagree')
                sf.write(output/'first_mixture.wav',audio,config['sample_rate'],subtype='FLOAT')
                reread,_ = sf.read(output/'first_mixture.wav',dtype='float32',always_2d=True)
                if not np.array_equal(audio,reread):
                    raise ValueError('Saved FLOAT WAV differs from renderer')
            labels = label_statistics(recipe,bank)
            for key,value in labels.items():hist[key]=hist.get(key,0)+value
            peak = float(np.abs(audio).max());peaks.append(peak)
            measurement = dict(mixture_id=count, samples=len(audio), channels=audio.shape[1],
                waveform_sha256=sha, peak_absolute_sample=peak,
                samples_outside_unit_range=int(np.count_nonzero(np.abs(audio)>1)),
                render_hash_check_seconds=time.perf_counter()-tick, label_concurrency_samples=labels)
            recipes.write(json.dumps(recipe,allow_nan=False)+'\n')
            measurements.write(json.dumps(measurement,allow_nan=False)+'\n')
            total += len(audio);count += 1;total_bytes += audio.nbytes
    result = dict(dataset=entry['dataset'],session=entry['session'],recording=entry['recording'],
        status='completed_actual_waveform_synthesis_component', full_mca_reproduction=False,
        source_audio=entry['audio_path'],source_audio_sha256=digest(entry['audio_path']),
        conditioning='estimated',seed=seed,prior_sha256=digest(prior_path),
        candidate_segments=len(rows),selected_segments=len(pool),estimated_speakers=len(summary['speakers']),
        represented_speakers=len(set(r['speaker_id'] for r in pool)),shortages=shortages,
        excluded_ambiguous_seconds=ambiguous/config['sample_rate'],
        mixtures=count,rendered_samples=total,rendered_seconds=total/config['sample_rate'],
        fully_rendered_float32_bytes=total_bytes,max_absolute_sample=max(peaks),
        label_concurrency_samples=hist,wall_seconds=time.perf_counter()-begin,
        source_hashes={str(p):digest(p) for p in [Path(__file__),Path('baselines/mca_dcf_ds/adaptation_data.py'),SCHEDULER]},
        artifact_hashes={p.name:digest(p) for p in output.iterdir() if p.is_file()},
        original_training_complete=False, qualification=config['scope'])
    (output/'summary.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['dev','test'],required=True)
    parser.add_argument('--config',default='configs/mca_adaptation_synthesis.json')
    parser.add_argument('--output',default='results/metrics/mca_adaptation_synthesis')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    root = Path(args.output)/args.split;root.mkdir(parents=True,exist_ok=False)
    plan_path = Path('results/metrics/nsd_full_cohort')/args.split/'protocol_lock.json'
    plan = json.loads(plan_path.read_text())['cohort']
    lock = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),configuration=config,
        configuration_sha256=digest(args.config),cohort=plan,cohort_source_sha256=digest(plan_path),
        scheduler_commit=subprocess.check_output(['git','-C','vendor/jsalt_original','rev-parse','HEAD'],text=True).strip(),
        scheduler_sha256=digest(SCHEDULER),code_sha256=digest(__file__),
        implementation_sha256=digest('baselines/mca_dcf_ds/adaptation_data.py'),
        timing_parameters='Original scheduler defaults; not established MCA training configuration',
        split_policy='Same-recording transductive pseudo-label simulation. No training or cross-recording mixing. Prior exploratory test analyses already exist; not a pristine confirmatory holdout.')
    (root/'protocol_lock.json').write_text(json.dumps(lock,indent=2))
    scheduler=load_scheduler();results=[]
    for i,entry in enumerate(plan):
        result=run_one(entry,Path('results/metrics/adaptation_full_cohort')/args.split/f'{i:03d}',
            root/f'{i:03d}',config,config['seed']+1000000*(i+(0 if args.split=='dev' else 6)),scheduler)
        results.append(result)
        print(json.dumps(dict(index=i,session=entry['session'],mixtures=result['mixtures'],
                              seconds=result['rendered_seconds'],wall=result['wall_seconds'])),flush=True)
    completion=dict(status='completed_actual_full_duration_synthesis_not_MCA_training',recordings=len(results),
        rendered_seconds=sum(r['rendered_seconds'] for r in results),mixtures=sum(r['mixtures'] for r in results),
        fully_rendered_float32_bytes=sum(r['fully_rendered_float32_bytes'] for r in results),
        wall_seconds=sum(r['wall_seconds'] for r in results),protocol_sha256=digest(root/'protocol_lock.json'))
    (root/'completion.json').write_text(json.dumps(completion,indent=2))


if __name__=='__main__':main()
