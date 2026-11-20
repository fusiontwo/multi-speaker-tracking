"""Pinned Community-1 with regular overlapping diarization and shared ASR."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .common import ROOT, SR, dump, load_audio, load_manifest, safe_id, progress, fingerprint
from .diar_experiment import assign_words, cp_scores
from .metrics import diarization


def segments(annotation):
    return [dict(start=float(turn.start), end=float(turn.end), speaker=str(speaker))
            for turn, _, speaker in annotation.itertracks(yield_label=True)]


def run(args):
    os.environ['PYANNOTE_METRICS_ENABLED'] = '0'
    from pyannote.audio import Pipeline
    from .gpu_cost import GpuCost
    torch.set_num_threads(2)
    torch.manual_seed(20261116)
    np.random.seed(20261116)
    rows = load_manifest('notsofar', args.split)
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.output)
    fid = fingerprint(vars(args))
    pipeline = Pipeline.from_pretrained(str(ROOT / 'models/community1'))
    pipeline.to(torch.device(args.device))
    dump(out / 'protocol.json', dict(
        fingerprint=fid, model='pyannote/speaker-diarization-community-1',
        receipt=json.loads((ROOT / 'models/community1.receipt.json').read_text()),
        n_recordings=len(rows), split=args.split, device=args.device,
        count_conditions=['unknown', 'known'], known_count_is_oracle=True,
        input='Same first microphone as the ECAPA and SortFormer baselines, 16 kHz',
        annotation='Regular overlapping diarization; exclusive output retained as supplementary evidence',
        scoring='Exact interval DER, zero collar, overlap included; same baseline Whisper words for cp/tcpWER',
        parameters='Released Community-1 pipeline defaults frozen; no development or test tuning',
        local_inference=True, telemetry_enabled=False))
    for row in rows:
        dest = out / safe_id(row['id'])
        result = dest / 'result.json'
        if result.exists():
            if json.loads(result.read_text()).get('fingerprint') != fid:
                raise RuntimeError('Stale Community-1 result fingerprint')
            continue
        x = load_audio(row, mono=True)[:, 0]
        if args.seconds:
            x = x[:round(args.seconds * SR)]
            row = dict(row, segments=[dict(s, end=min(s['end'], len(x) / SR))
                       for s in row['segments'] if s['start'] < len(x) / SR])
        duration = len(x) / SR
        baseline = Path(args.baseline) / safe_id(row['id']) / 'hypotheses.json'
        transcript = json.loads(baseline.read_text())['asr']
        words = [w for w in transcript['words'] if w['start'] < duration and w['end'] <= duration]
        predictions, exclusive, attributed, scores, costs = {}, {}, {}, {}, {}
        count = len({s['speaker'] for s in row['segments']})
        for condition, kwargs in [('unknown', {}), ('known', {'num_speakers': count})]:
            progress('Community-1', session=row['id'], condition=condition, event='start')
            cost = GpuCost() if args.device == 'cuda' else None
            started = time.perf_counter()
            with torch.inference_mode():
                response = pipeline({'waveform': torch.from_numpy(x.copy())[None], 'sample_rate': SR}, **kwargs)
            measured = cost.finish() if cost else {}
            elapsed = time.perf_counter() - started
            predictions[condition] = segments(response.speaker_diarization)
            exclusive[condition] = segments(response.exclusive_speaker_diarization)
            attributed[condition] = assign_words(words, predictions[condition])
            scores[condition] = diarization(row['segments'], predictions[condition], duration)
            scores[condition].update(cp_scores(row, attributed[condition]))
            costs[condition] = dict(seconds=elapsed, rtf=elapsed / duration, **measured)
        dump(dest / 'hypotheses.json', dict(diarization=predictions,
             exclusive_diarization=exclusive, words=attributed))
        dump(result, dict(fingerprint=fid, session=row['id'], cluster=row['metadata']['meeting_id'],
             split=args.split, metrics=scores, costs=costs, audio_seconds=duration))
        progress('Community-1', session=row['id'], event='done', der=scores['unknown']['der'])
    completed = sum((out / safe_id(r['id']) / 'result.json').exists() for r in rows)
    if completed != len(rows):
        raise RuntimeError('Incomplete Community-1 result set')
    dump(out / 'completion.json', dict(status='completed', expected=len(rows), completed=completed))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--baseline', required=True)
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--limit', type=int)
    p.add_argument('--seconds', type=float)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    run(p.parse_args())
