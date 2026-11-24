"""Paired acoustic and lexical scores for the first registered LibriReplay geometry dialogue."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from pystoi import stoi

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.replay_phase_calibration import ROOT as EMPIRICAL, assets, audio
from experiments.replay_patse_scoring import count, minimum_errors

ROOT = Path('results/metrics/patse_replay_geometric/first_dialogue')
SR = 16000
OFFSETS = (-80, 0, 80)


def read(path):
    return json.loads(path.read_text())


def output(name, value):
    path = ROOT/name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def separator_weights():
    protocol = EMPIRICAL/'protocol.json'
    if read(EMPIRICAL/'inference_protocol.json')['cohort'] != digest(protocol):
        raise ValueError('Empirical extraction protocol no longer matches its source checkpoint receipt')
    return dict(geometry=read(ROOT/'protocol.json')['checkpoint_sha256'],
                empirical=read(protocol)['checkpoint_sha256'])


def receipts():
    complete = read(ROOT/'inference_complete.json')
    records = sorted(ROOT.glob('*/complete.json'))
    if len(records) != complete['recordings'] or len(records) != 4 or complete['target_streams'] != 12:
        raise ValueError('Requires every physical recording from the first frozen dialogue')
    for p in records:
        r = read(p)
        original = read(EMPIRICAL/'recordings'/(p.parent.name+'.json'))
        if (r['protocol_sha256'] != digest(ROOT/'protocol.json') or
                original['protocol_sha256'] != digest(EMPIRICAL/'inference_protocol.json') or
                (original['recorded_path'], original['input_sha256']) != (r['source_path'], r['input_sha256'])):
            raise ValueError('Unmatched physical replay or inference receipt')
        yield p.parent, r, original


def paired_scores(reference, waves, delay):
    # A positive delay puts clean sample t at microphone sample t + delay.
    start = max(0, -delay - min(OFFSETS))
    stop = min(len(reference), min(map(len, waves.values())) - delay - max(OFFSETS))
    if stop-start < SR:
        raise ValueError('Insufficient shared acoustic support')
    window = reference[start:stop]
    return {key: {str(offset): float(stoi(window, w[start+delay+offset:stop+delay+offset], SR, extended=True))
                  for offset in OFFSETS} for key, w in waves.items()}


def acoustics():
    from scipy.signal import correlate, correlation_lags
    existing = {}
    index = assets()
    rows = []
    for folder, r, prior in receipts():
        mixture = audio(r['source_path'], index)
        if r['input_sha256'] != index[r['source_path']] or mixture.shape[1] != 4:
            raise ValueError('Unexpected source recording')
        raw = mixture[:, 0].astype(np.float64)
        centered = raw - raw.mean()
        for target in r['targets']:
            key = target['clean_path']
            if key not in existing:
                x = audio(key, index)
                if x.shape[1] != 1:
                    raise ValueError('Unexpected reference layout')
                existing[key] = x[:, 0].astype(np.float64)
            ref = existing[key]
            clean = ref - ref.mean()
            cc = correlate(centered, clean, method='fft')
            peak = int(np.argmax(abs(cc)))
            lag = int(correlation_lags(len(raw), len(ref))[peak])
            strength = abs(float(cc[peak])) / (np.linalg.norm(clean)*np.linalg.norm(centered))
            slot = target['slot']
            wav = folder/(slot+'.wav')
            if digest(wav) != target['sha256']:
                raise ValueError('Geometric inference output changed')
            y, sr = sf.read(wav)
            if y.shape != raw.shape or sr != SR:
                raise ValueError('Geometric audio clock mismatch')
            waves = {'raw': raw, 'geometry': y}
            empirical = EMPIRICAL/'examples'/r['location']/(slot+'.wav')
            if empirical.exists() and digest(empirical) == prior['targets'][slot]['sha256']:
                e, sr = sf.read(empirical)
                if e.shape != raw.shape or sr != SR:
                    raise ValueError('Empirical audio clock mismatch')
                waves['empirical'] = e
            rows.append(dict(recording=r['source_path'], source=key, slot=slot, clean_sha256=index[key],
                             input_sha256=r['input_sha256'], geometric_sha256=target['sha256'],
                             empirical_sha256=prior['targets'][slot]['sha256'] if 'empirical' in waves else None,
                             lag_samples=lag, normalized_correlation=strength, scores=paired_scores(ref, waves, lag)))
    write_jsonl(ROOT/'acoustic_targets.jsonl', rows)
    metrics = {}
    for action in ['raw', 'geometry', 'empirical']:
        measures = [row['scores'][action] for row in rows if action in row['scores']]
        if measures:
            metrics[action] = dict(targets=len(measures), mean_eSTOI={str(i):float(np.mean([m[str(i)] for m in measures])) for i in OFFSETS})
    output('acoustic_summary.json', dict(recordings=4, distinct_dialogues=1, distinct_targets=len(existing),
        separator_sha256={**separator_weights(), 'raw': None},
        target_recording_pairs=len(rows), actions=metrics, lag_samples=[min(r['lag_samples'] for r in rows),max(r['lag_samples'] for r in rows)],
        score='Dry playback reference at integer maximum absolute full-recording cross-correlation with raw mic 0. Apply the same registration and support to all actions. Offset sensitivity in samples at 16 kHz. No population CI for one dialogue.',
        inputs=digest(ROOT/'protocol.json'), table_sha256=digest(ROOT/'acoustic_targets.jsonl'), code_sha256=digest(__file__)))
    print(json.dumps(metrics),flush=True)


def lexical():
    from baselines.patse.transcribe import TargetTranscriber
    clean = {r['path']:r for r in read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl')}
    model = TargetTranscriber(os.environ.get('PATSE_WHISPER_DIR','/run/user/1000/multispeaker_full_whisper_control'))
    rows = []
    details = []
    for folder, r, prior in receipts():
        refs = []
        hyps = {'empirical': [], 'geometry': [], 'raw_single': [prior['asr']['raw']['hypothesis']]}
        for target in r['targets']:
            slot = target['slot']
            wav = folder/(slot+'.wav')
            if digest(wav) != target['sha256']:
                raise ValueError('Geometric extraction waveform changed')
            attr = clean[target['clean_path']]
            ref = attr['reference']
            if attr['session'] != r['session']:
                raise ValueError('Dialogue transcription mismatch')
            path = folder/(slot+'_silero_whisper.json')
            if not path.exists():
                record = model.recognize(wav)
                record.update(checkpoint_sha256=model.weight_sha256,config_sha256=digest('configs/patse_asr.json'))
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(path)
            decoded = read(path)
            if (decoded['input_sha256'] != target['sha256'] or decoded['checkpoint_sha256'] != model.weight_sha256
                    or decoded['config_sha256'] != digest('configs/patse_asr.json')):
                raise ValueError('Conflicting transcription')
            refs.append(ref)
            for action, hyp in [('empirical', prior['asr'][slot]['hypothesis']), ('geometry', decoded['hypothesis'])]:
                hyps[action].append(hyp)
                details.append(dict(recording=r['source_path'],source=target['clean_path'],action=action,
                                    reference=ref,hypothesis=hyp,**count(ref,hyp)))
        for action, h in hyps.items():
            rows.append(dict(recording=r['source_path'],action=action,words=sum(map(len,refs)),cp_errors=minimum_errors(refs,h)))
    write_jsonl(ROOT/'lexical_targets.jsonl', details)
    write_jsonl(ROOT/'lexical_recordings.jsonl', rows)
    scores = {}
    for action in ['raw_single','geometry','empirical']:
        batch=[r for r in rows if r['action']==action]
        n=sum(r['words'] for r in batch)
        errors=sum(r['cp_errors'] for r in batch)
        attr=sum(r['errors'] for r in details if r['action']==action)
        scores[action]=dict(words=n,cp_errors=errors,cpWER=errors/n,attributed_errors=attr if action!='raw_single' else None)
    output('lexical_summary.json',dict(actions=scores,recordings=4,distinct_dialogues=1,
        separator_sha256={**separator_weights(), 'raw_single': None},asr_checkpoint_sha256=model.weight_sha256,
        scope='Four placements repeat the same three targets. The raw single-output baseline pools comparisons against three references. No population interval.',
        checkpoint_sha256=model.weight_sha256,runner_sha256=digest(__file__),config_sha256=digest('configs/patse_asr.json'),
        target_table_sha256=digest(ROOT/'lexical_targets.jsonl'),recordings_sha256=digest(ROOT/'lexical_recordings.jsonl')))
    print(json.dumps(scores),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['acoustic','lexical'])
    parser.add_argument('--results', type=Path, default=ROOT, help='Four-placement extraction directory')
    args=parser.parse_args()
    ROOT=args.results
    if args.mode=='acoustic':acoustics()
    else:lexical()
