"""Evaluate a new TA loss on the original MCoRec development and test inputs."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.intervals import by_speaker
from evaluation.io import digest, load_audio, read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.beyond_der_loss_comparison import OUT, PLAN, read
from experiments.mcorec_development_inference import ROOT as ORIGINAL_DEV
from experiments.mcorec_roster import OUT as ORIGINAL_ROSTER
from scripts.serial_experiments import save


def run_recording(session, model, frontend):
    recording = session['recordings'][0]
    start = perf_counter()
    wave, rate = load_audio(recording)
    if wave.shape != (recording['frames'], 1) or rate != 16000:
        raise ValueError('Expected the native mono central recording')
    x = features(wave, rate, frontend)
    with torch.inference_mode():
        output = model(x[None])
        count, segments = decode_segments(output, len(wave)/rate, frontend.frame_shift/1000, .5, .5)
    return dict(first_stop=count, segments=segments, elapsed_s=perf_counter()-start, audio_s=len(wave)/rate,
                recording=recording['recording'], audio_sha256=digest(recording['audio_paths'][0]))


def score_development(session, pred, profile, folder):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        ref, uem = work/'ref.rttm', work/'score.uem'
        speakers = by_speaker(session['utterances'], session['uem'])
        ref.write_text(''.join(f'SPEAKER input 1 {a:.9f} {b-a:.9f} <NA> <NA> {spk} <NA> <NA>\n'
                               for spk, spans in speakers.items() for a,b in spans))
        uem.write_text(''.join(f'input 1 {a:.9f} {b:.9f}\n' for a,b in session['uem']))
        independent = nist_score('input', pred, ref, uem, work)
    scored = diarization(session['utterances'], pred['segments'], session['uem'])
    if max(abs(scored[k]-v) for k,v in independent.items()) > .005001:
        raise ValueError('Disagreement with NIST md-eval')
    turns = attach_prediction(session, pred['recording'], profile, pred['segments'], scored)
    path = folder/'turns.jsonl.gz'
    temp = path.with_suffix('.part')
    with gzip.open(temp, 'wt') as f:
        for row in turns:
            row.update(runtime=pred['elapsed_s'], runtime_scope='whole recording', channel_subset=[0])
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(path)
    return dict(reference_count=scored['reference_count'], JER=scored['JER'], DER=scored['DER'],
                turns=len(turns), turns_sha256=digest(path), **independent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['baseline','gated_duration','hybrid_duration'])
    args = parser.parse_args()
    profile = args.profile
    parity = profile == 'baseline'
    out = OUT/profile/'mcorec'
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path('checkpoints')/('beyond_der_local_'+profile)/'averaged.pt'
    manifest = Path('results/manifests/sessions.jsonl')
    roster_file = ORIGINAL_ROSTER/'target_rosters.jsonl'
    if digest(manifest) != read(PLAN)['manifest_sha256'] or digest(roster_file)!=read(ORIGINAL_ROSTER/'protocol.json')['roster_sha256']:
        raise ValueError('MCoRec manifest or roster differs from original comparison')
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    torch.backends.mha.set_fastpath_enabled(False)
    model, frontend, ck = load_checkpoint(checkpoint, 'cpu')
    objective = 'baseline' if parity else profile.split('_')[0]
    if model.config.attractor!='ta' or len(ck['averaging'])!=10 or any(ck['training_settings'][k]!=v for k,v in
            {'objective':objective, 'alpha':1., 'reduction':'duration'}.items()):
        raise ValueError('Checkpoint does not implement the specified TA loss')
    sessions = [s for s in read_jsonl(manifest) if s['dataset']=='mcorec' and s['split'] in ('test','dev')]
    rosters = {r['session']:r for r in read_jsonl(roster_file) if r['split']=='test'}
    dev = sorted((s for s in sessions if s['split']=='dev'), key=lambda s:s['session'])
    test = sorted((s for s in sessions if s['split']=='test'), key=lambda s:s['session'])
    train_groups = set(ck['training_provenance']['train_groups'])
    dev_groups = set(ck['training_provenance']['dev_groups'])
    if len(dev)!=25 or len(test)!=67 or {s['session'] for s in test}!=rosters.keys() or any(
        s['leakage_group'] in train_groups or (s['leakage_group'] in dev_groups)!=(s['split']=='dev') for s in sessions):
        raise ValueError('Unexpected selection membership or split coverage')
    config = dict(profile=profile, seed=2026, weights=digest(checkpoint), manifest=digest(manifest),
                  roster=digest(roster_file), plan=digest(PLAN), worker=digest(__file__), device='cpu',
                  threads=2, torch=str(torch.__version__), scorer=digest('vendor/dscore/scorelib/md-eval-22.pl'),
                  activity_threshold=.5, existence_threshold=.5, control_parity=parity)
    rule = out/'protocol.json'
    if rule.is_file() and read(rule)!=config:
        raise ValueError('MCoRec protocol changed')
    save(rule,config)
    table = []
    for s in (dev[:1]+test[:1] if parity else dev+test):
        session, split = s['session'], s['split']
        folder = out/split/session
        folder.mkdir(parents=True, exist_ok=True)
        receipt = folder/'complete.json'
        control = ORIGINAL_DEV/session/'complete.json' if split=='dev' else ORIGINAL_ROSTER/'predictions'/(session+'.json')
        if not receipt.is_file():
            pred = run_recording(s, model, frontend)
            original = read(control)
            if pred['audio_sha256']!=original['audio_sha256']:
                raise ValueError('Different native PCM from control')
            if parity:
                reference = read(control.parent/'predictions.json') if split=='dev' else original['profiles']
                if any(pred[k] != reference['baseline'][k] for k in ('first_stop','segments')):
                    raise ValueError('Control inference did not reproduce the archived segmentation')
            if split=='dev':
                scored = score_development(s, pred, profile, folder)
            else:
                if s['utterances']:
                    raise ValueError('Unexpected timed test reference')
                roster = rosters[session]
                meta = Path(s['recordings'][0]['audio_paths'][0]).parent/'metadata.json'
                if digest(meta)!=roster['metadata_sha256'] or len(read(meta))!=roster['target_participants']:
                    raise ValueError('Publisher roster changed')
                scored = dict(target_participants=roster['target_participants'])
            save(folder/'prediction.json',pred)
            save(receipt,dict(protocol=digest(rule), original=digest(control), prediction=digest(folder/'prediction.json'), scores=scored))
        proof = read(receipt)
        if (proof['protocol']!=digest(rule) or proof['original']!=digest(control) or
                proof['prediction']!=digest(folder/'prediction.json') or
                (split=='dev' and proof['scores']['turns_sha256']!=digest(folder/'turns.jsonl.gz'))):
            raise ValueError('MCoRec recording evidence changed')
        pred = read(folder/'prediction.json')
        table.append(dict(session=session,split=split,first_stop=pred['first_stop'],audio_s=pred['audio_s'],
                          elapsed_s=pred['elapsed_s'],receipt_sha256=digest(receipt),**proof['scores']))
        print(split,session,len(table),flush=True)
    frame = pd.DataFrame(table)
    path = out/'sessions.csv'
    frame.to_csv(path,index=False)
    development = frame[frame.split=='dev']; heldout = frame[frame.split=='test']
    components = ['miss_seconds','false_alarm_seconds','confusion_seconds']
    count_error = heldout.first_stop-heldout.target_participants
    targets = np.column_stack([count_error.eq(0), count_error.abs()]).astype(float)
    rng = np.random.default_rng(2026)
    resamples = targets[rng.integers(len(targets),size=(2000,len(targets)))].mean(axis=1)
    save(out/'summary.json',dict(profile=profile,control_parity=parity,protocol_sha256=digest(rule),table_sha256=digest(path),
        development=dict(recordings=len(development),turns=int(development.turns.sum()),
            DER=development[components].sum().sum()/development.reference_speaker_seconds.sum(), recording_mean_JER=development.JER.mean(),
            first_stop_MAE=(development.first_stop-development.reference_count).abs().mean(),RTF=development.elapsed_s.sum()/development.audio_s.sum()),
        test=dict(recordings=len(heldout),roster_matches=int(count_error.eq(0).sum()),roster_MAE=count_error.abs().mean(),
            RTF=heldout.elapsed_s.sum()/heldout.audio_s.sum(), exact_and_MAE_CI95=np.quantile(resamples,[.025,.975],axis=0).tolist() if not parity else None),
        scope='MCoRec dev informed checkpoint selection. Test target rosters can include silent participants. '
              'Test speaker-time ground truth is unavailable. Control parity covers one recording per split.'))


if __name__=='__main__':
    main()
